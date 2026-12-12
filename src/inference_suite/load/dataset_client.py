# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The fixed load's client over ``/v1/chat/completions``, run as ``python <file>`` in place of InferenceX's: for a
dataset of real prompts, and for the random prompts of a server that takes no ``/v1/completions``.

Each prompt is one user message sent to the server's ``/v1/chat/completions``, so the server renders it with the
model's own chat template, streamed at temperature 0 with ``max_tokens`` the workload's OSL and EOS honoured: a real
prompt's answer ends where the model ends it. A pass sends ``--num-prompts`` requests from the file's lines, shuffled
by ``--seed`` and cycled, so two arms on one seed send identical requests. With ``--random-input-len`` in place of
``--dataset``, the prompts are random token sequences built as InferenceX's ``sample_random_requests`` builds them,
from ``--seed`` and the model's tokenizer.

A request's time to first token ends at the first chunk that carries generated text: a server may open the stream
with an empty assistant-role chunk before its prefill (loom-serve does), which InferenceX's chat backend times instead.

Token counts are the server's ``usage``: a request the server reports none for fails. A prompt the server answers 4xx
fails the pass whatever the failed share: the metrics would describe the rest of the dataset. The saved result carries
the keys the fixed load reads from InferenceX's result, computed as InferenceX's ``benchmark_serving`` computes them.

It imports nothing outside the standard library, and ``transformers``'s tokenizer only for random prompts: it runs
under whatever interpreter runs InferenceX's client.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import random
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

ENDPOINT = "/v1/chat/completions"
#: InferenceX's request-failure gate: a pass with more failed requests than this share exits non-zero.
MAX_FAILURE_RATE = 0.05
#: How long one read of a response may block; InferenceX bounds a whole request by six hours.
READ_TIMEOUT_SEC = 6 * 3600
PERCENTILE_METRICS = ("ttft", "tpot", "e2el")
#: The delta fields a streamed chunk carries generated text in: the answer, and the reasoning a server splits off it.
_TEXT_FIELDS = ("content", "reasoning_content", "reasoning")
_ENCODING = "utf-8"


class DatasetError(ValueError):
    """The dataset file holds no prompt this client can send."""


@dataclass(frozen=True)
class Prompt:
    """One prompt of the dataset and the line of the file it is on."""

    text: str
    line: int


def read_prompts(path: Path) -> list[Prompt]:
    """The prompts of the JSONL file at ``path``: each line's ``prompt`` string, else the first of its ``turns``."""
    prompts: list[Prompt] = []
    for number, line in enumerate(path.read_text(encoding=_ENCODING).split("\n"), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = row.get("prompt") if isinstance(row, dict) else None
        turns = row.get("turns") if isinstance(row, dict) else None
        if prompt is None and isinstance(turns, list) and turns:
            prompt = turns[0]
        if not isinstance(prompt, str) or not prompt.strip():
            raise DatasetError(f"{path}:{number} holds no 'prompt' string and no 'turns' list of strings")
        prompts.append(Prompt(prompt, number))
    if not prompts:
        raise DatasetError(f"{path} holds no prompt")
    return prompts


#: How many times a random prompt is decoded and encoded again to reach its length, as InferenceX retries.
_RANDOM_PROMPT_RETRIES = 10


def random_prompts(tokenizer, input_len: int, range_ratio: float, count: int, seed: int) -> list[Prompt]:
    """``count`` random prompts as InferenceX's serial ``sample_random_requests`` builds them, drawn from ``seed``:
    each a length from ``int(input_len * range_ratio)`` to ``input_len``, the vocabulary walked from a random offset,
    decoded, then encoded and decoded again, padded with random tokens or cut, until it encodes to that length.

    ``tokenizer`` is anything with ``vocab_size``, ``encode(text, add_special_tokens=False)`` and ``decode(ids)``.
    """
    rng = random.Random(seed)
    vocab = tokenizer.vocab_size
    prompts: list[Prompt] = []
    for index in range(count):
        length = rng.randint(int(input_len * range_ratio), input_len)
        offset = rng.randrange(vocab)
        text = tokenizer.decode([(offset + index + j) % vocab for j in range(length)])
        for _ in range(_RANDOM_PROMPT_RETRIES):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == length:
                break
            ids = ids[:length] + [rng.randrange(vocab) for _ in range(length - len(ids))]
            text = tokenizer.decode(ids)
        prompts.append(Prompt(text, index + 1))
    return prompts


def _load_tokenizer(path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path)


def request_order(pool: list[Prompt], num_prompts: int, seed: int) -> list[Prompt]:
    """``num_prompts`` prompts of ``pool``: each cycle through it shuffled by one generator seeded with ``seed``."""
    rng = random.Random(seed)
    order: list[Prompt] = []
    while len(order) < num_prompts:
        cycle = list(pool)
        rng.shuffle(cycle)
        order += cycle
    return order[:num_prompts]


@dataclass
class RequestOutput:
    """One request as InferenceX's ``RequestFuncOutput`` records it, and the HTTP ``status`` the server answered
    (0 when it answered none)."""

    success: bool = False
    status: int = 0
    latency: float = 0.0
    ttft: float = 0.0
    prompt_len: int = 0
    output_tokens: int = 0
    generated_text: str = ""
    error: str = ""


@dataclass(frozen=True)
class Target:
    """Where requests go and what they ask for."""

    host: str
    port: int
    served_model_name: str
    max_tokens: int


def _chunk_text(chunk: dict) -> str:
    choices = chunk.get("choices") or []
    delta = (choices[0].get("delta") or {}) if choices else {}
    return "".join(value for name in _TEXT_FIELDS if isinstance(value := delta.get(name), str))


def _read_stream(response: http.client.HTTPResponse, output: RequestOutput, start: float) -> None:
    last = start
    usage: dict = {}
    for raw in response:
        line = raw.decode(_ENCODING).strip()
        if not line.startswith("data:"):
            continue
        payload = line.removeprefix("data:").strip()
        if payload == "[DONE]":
            break
        chunk = json.loads(payload)
        if chunk.get("error"):
            output.error = json.dumps(chunk["error"])
            return
        if text := _chunk_text(chunk):
            last = time.perf_counter()
            if not output.generated_text:
                output.ttft = last - start
            output.generated_text += text
        usage = chunk.get("usage") or usage
    output.latency = last - start
    if not output.generated_text:
        output.error = "the server streamed no generated text"
    elif not isinstance(usage.get("completion_tokens"), int) or not isinstance(usage.get("prompt_tokens"), int):
        output.error = f"the server reported no token usage: {usage!r}"
    else:
        output.output_tokens, output.prompt_len = usage["completion_tokens"], usage["prompt_tokens"]
        output.success = True


def send(target: Target, prompt: str) -> RequestOutput:
    """Stream one chat request for ``prompt`` and time it as InferenceX times a request."""
    body = {
        "model": target.served_model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": target.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    output = RequestOutput()
    connection = http.client.HTTPConnection(target.host, target.port, timeout=READ_TIMEOUT_SEC)
    start = time.perf_counter()
    try:
        connection.request("POST", ENDPOINT, json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        output.status = response.status
        if response.status != 200:
            output.error = f"HTTP {response.status}: {response.read().decode(_ENCODING, 'replace')[:500]}"
        else:
            _read_stream(response, output, start)
    except (OSError, http.client.HTTPException, ValueError) as exc:  # one request's failure, recorded in its output
        output.error = f"{type(exc).__name__}: {exc}"
    finally:
        connection.close()
    return output


@dataclass(frozen=True)
class Pass:
    """What one pass sent: each request's output in prompt order, its duration and its start and end as Unix times."""

    outputs: list[RequestOutput]
    duration: float
    start_unix: float
    end_unix: float


def run_requests(target: Target, prompts: list[Prompt], concurrency: int) -> Pass:
    """Send ``prompts`` in order, at most ``concurrency`` at once."""
    outputs = [RequestOutput() for _ in prompts]
    lock = threading.Lock()
    pending = iter(range(len(prompts)))

    def worker() -> None:
        while True:
            with lock:
                index = next(pending, None)
            if index is None:
                return
            outputs[index] = send(target, prompts[index].text)
            state = "ok" if outputs[index].success else f"failed: {outputs[index].error}"
            print(f"request {index + 1}/{len(prompts)} {state}", flush=True)

    workers = [threading.Thread(target=worker) for _ in range(min(concurrency, len(prompts)))]
    start, start_unix = time.perf_counter(), time.time()
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()
    return Pass(outputs, time.perf_counter() - start, start_unix, time.time())


def percentile(values: list[float], p: float) -> float:
    """``numpy.percentile`` with its default linear interpolation."""
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _stats(name: str, seconds: list[float], percentiles: list[float]) -> dict[str, float]:
    values = [value * 1000 for value in seconds] or [0.0]
    mean = sum(values) / len(values)
    stats = {
        f"mean_{name}_ms": mean,
        f"median_{name}_ms": percentile(values, 50),
    }
    for p in percentiles:
        stats[f"p{int(p) if int(p) == p else p}_{name}_ms"] = percentile(values, p)
    return stats


def refusals(prompts: list[Prompt], outputs: list[RequestOutput]) -> list[str]:
    """The prompts the server answered 4xx, each as ``line <n>: HTTP <status>``, in the file's order."""
    refused = {prompt.line: out.status for prompt, out in zip(prompts, outputs) if 400 <= out.status < 500}
    return [f"line {line}: HTTP {status}" for line, status in sorted(refused.items())]


def outcome(requested: int, completed: int, refused: list[str]) -> dict[str, object]:
    """InferenceX's request-count verdict, failed as well when the server refused a prompt (``refused``): such a
    prompt is a defect of the dataset for this server, as a line without a prompt is."""
    failed = requested - completed
    return {
        "status": "failed" if refused or failed / requested > MAX_FAILURE_RATE else "passed",
        "requested": requested,
        "completed": completed,
        "failed": failed,
        "max_failure_rate": MAX_FAILURE_RATE,
        "refused": refused,
    }


def summarize(outputs: list[RequestOutput], duration: float, percentiles: list[float]) -> dict[str, object]:
    """The metrics of InferenceX's ``calculate_metrics`` a fixed round reads, keyed as its result saves them."""
    done = [out for out in outputs if out.success]
    total_input, total_output = sum(out.prompt_len for out in done), sum(out.output_tokens for out in done)
    tpots = [(out.latency - out.ttft) / (out.output_tokens - 1) for out in done if out.output_tokens > 1]
    result: dict[str, object] = {
        "completed": len(done),
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "request_throughput": len(done) / duration,
        "output_throughput": total_output / duration,
        "total_token_throughput": (total_input + total_output) / duration,
    }
    latencies = {
        "ttft": [out.ttft for out in done],
        "tpot": tpots,
        "e2el": [out.latency for out in done],
    }
    for name in PERCENTILE_METRICS:
        result.update(_stats(name, latencies[name], percentiles))
    return result


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--served-model-name", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path)
    source.add_argument("--random-input-len", type=int)
    parser.add_argument("--random-range-ratio", type=float, default=1.0)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--num-prompts", type=int, required=True)
    parser.add_argument("--max-concurrency", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--metric-percentiles", required=True)
    parser.add_argument("--result", type=Path, default=None)
    return parser.parse_args(argv)


def _target(args: argparse.Namespace) -> Target:
    url = urllib.parse.urlsplit(args.base_url)
    if url.scheme != "http" or not url.hostname:
        raise SystemExit(f"--base-url must be http://<host>[:<port>], got {args.base_url!r}")
    return Target(url.hostname, url.port or 80, args.served_model_name, args.max_tokens)


def _result(args: argparse.Namespace, sent: Pass, metrics: dict[str, object], verdict: dict[str, object]) -> dict:
    return {
        "num_prompts": args.num_prompts,
        "duration": sent.duration,
        "benchmark_start_time_unix": sent.start_unix,
        "benchmark_end_time_unix": sent.end_unix,
        **metrics,
        "benchmark_outcome": verdict,
    }


def _prompts(args: argparse.Namespace) -> list[Prompt]:
    if args.dataset is not None:
        return request_order(read_prompts(args.dataset), args.num_prompts, args.seed)
    if args.tokenizer is None:
        raise SystemExit("--random-input-len needs --tokenizer, the model directory whose tokenizer builds the prompts")
    tokenizer = _load_tokenizer(args.tokenizer)
    return random_prompts(tokenizer, args.random_input_len, args.random_range_ratio, args.num_prompts, args.seed)


def main(argv: list[str]) -> int:
    args = _parse(argv)
    target = _target(args)
    prompts = _prompts(args)
    # A pass that saves no result is the warmup, which sends fewer requests than a high concurrency by design.
    if args.result is not None and args.max_concurrency > len(prompts):
        print(
            f"WARNING: this pass sends {len(prompts)} prompts at concurrency {args.max_concurrency}: no more than "
            f"{len(prompts)} requests are ever in flight, so it does not measure that concurrency",
            file=sys.stderr,
            flush=True,
        )
    sent = run_requests(target, prompts, args.max_concurrency)
    metrics = summarize(sent.outputs, sent.duration, [float(p) for p in args.metric_percentiles.split(",")])
    refused = refusals(prompts, sent.outputs)
    verdict = outcome(args.num_prompts, int(metrics["completed"]), refused)
    if args.result is not None:
        args.result.write_text(json.dumps(_result(args, sent, metrics, verdict)), encoding=_ENCODING)
    if verdict["status"] == "failed":
        source = args.dataset or "the random prompts"
        why = f"; the server refused prompts of {source}: {', '.join(refused)}" if refused else ""
        print(f"FAIL: {verdict['failed']} of {verdict['requested']} requests failed{why}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
