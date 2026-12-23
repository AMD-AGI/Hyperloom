# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of the fixed load's prompt-dataset client: the requests it sends, the result it saves, and a fixed
round driving it through warmup and measured passes."""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from inference_suite.contracts import PromptDataset, WorkloadKind
from inference_suite.load import dataset_client, fixed
from inference_suite.load.fixed import (
    ClientPass,
    ClientTarget,
    ClientTool,
    FixedRound,
    client_argv,
    run_fixed,
    warmup_pass,
)
from inference_suite.runtime.phases import Phase, PhaseClock
from inference_suite.runtime.server import Server
from inference_suite.runtime.watch import RoundGate
from inference_suite.tests.test_config_contract import _FIXED
from inference_suite.tests.test_load import _DEADLINES, _round_config

_TOKENS = ("Hel", "lo", " there", "!")


@dataclass
class FakeServer:
    """An OpenAI-compatible server streaming :data:`_TOKENS` per chat request, the last two as reasoning text;
    ``usage=False`` drops usage, and the prompt ``refused`` is answered 400 as one longer than the context is."""

    usage: bool = True
    refused: str = ""
    prefill_sec: float = 0.0
    bodies: list[dict] = field(default_factory=list)

    def handler(self) -> type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.bodies.append(body | {"path": self.path})
                if body["messages"][0]["content"] == fake.refused:
                    self.send_error(400, "the prompt is longer than the context")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in fake.chunks():
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.002)
                self.wfile.write(b"data: [DONE]\n\n")

        return Handler

    def chunks(self) -> Iterator[dict]:
        yield {"choices": [{"delta": {"role": "assistant", "content": None}}]}
        time.sleep(self.prefill_sec)
        for index, token in enumerate(_TOKENS):
            yield {"choices": [{"delta": {"reasoning_content" if index >= 2 else "content": token}}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        if self.usage:
            yield {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": len(_TOKENS)}}


@pytest.fixture
def server() -> Iterator[tuple[FakeServer, str]]:
    fake = FakeServer()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield fake, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    path = tmp_path / "prompts.jsonl"
    rows = [{"prompt": "alpha"}, {"turns": ["beta", "second turn"]}, {"prompt": "gamma"}]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _workload(dataset: Path, **changes: object):
    shape = {"concurrency": 2, "osl": 64, "num_prompts": 6, "num_warmups": 2, **changes}
    return replace(_FIXED, **shape, dataset=PromptDataset(str(dataset)))


def _run_client(base_url: str, dataset: Path, result: Path, prompts: int = 6) -> int:
    target = ClientTarget(base_url, "/models/m", "m")
    measured = ClientPass(0, prompts, result)
    argv = client_argv(ClientTool(sys.executable, "/unused"), target, _workload(dataset), measured)
    return dataset_client.main(list(argv[2:]))


def test_a_dataset_pass_runs_at_the_workload_s_concurrency_on_its_own_seed(dataset: Path):
    target = ClientTarget("http://h:1", "/models/m", "m")
    argv = client_argv(ClientTool("/py", "/ix"), target, _workload(dataset), ClientPass(7, 5, Path("/r/result.json")))
    assert (argv[argv.index("--max-concurrency") + 1], argv[argv.index("--seed") + 1]) == ("2", "7")


def test_the_client_streams_chat_requests_and_saves_the_result_a_fixed_round_reads(tmp_path, server, dataset):
    fake, base_url = server
    result = tmp_path / "result.json"
    assert _run_client(base_url, dataset, result) == 0

    sent = [(body["path"], body["messages"][0]["content"]) for body in fake.bodies]
    assert sorted(sent) == sorted(("/v1/chat/completions", p) for p in ("alpha", "beta", "gamma") * 2)
    body = fake.bodies[0]
    assert (body["temperature"], body["max_tokens"], body["stream"], body["model"]) == (0.0, 64, True, "m")
    assert "ignore_eos" not in body and body["stream_options"] == {"include_usage": True}

    saved = json.loads(result.read_text())
    assert (saved["completed"], saved["total_input_tokens"], saved["total_output_tokens"]) == (6, 42, 24)
    assert saved["benchmark_outcome"]["status"] == "passed"
    assert 0 < saved["mean_ttft_ms"] < saved["mean_e2el_ms"] and saved["mean_tpot_ms"] > 0


def test_time_to_first_token_ends_at_the_first_generated_text_not_at_an_empty_role_chunk(tmp_path, server, dataset):
    fake, base_url = server
    fake.prefill_sec = 0.2
    result = tmp_path / "result.json"

    assert _run_client(base_url, dataset, result) == 0
    assert json.loads(result.read_text())["median_ttft_ms"] >= 200


class _CharTokenizer:
    """One token per character of a 64-letter alphabet; a letter outside it encodes as two tokens."""

    vocab_size = 64
    _ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ."

    def decode(self, ids: list[int]) -> str:
        return "".join(self._ALPHABET[i] for i in ids)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [self._ALPHABET.index(c) for c in text]


def test_random_prompts_encode_to_lengths_between_the_ratio_and_the_input_length():
    prompts = dataset_client.random_prompts(_CharTokenizer(), 512, 0.5, 40, seed=3)
    lengths = [len(_CharTokenizer().encode(prompt.text)) for prompt in prompts]

    assert len(prompts) == 40 and all(256 <= length <= 512 for length in lengths) and len(set(lengths)) > 1
    assert [prompt.line for prompt in prompts] == list(range(1, 41))


def test_random_prompts_at_ratio_one_are_exactly_the_input_length_and_one_seed_gives_one_set():
    first = dataset_client.random_prompts(_CharTokenizer(), 128, 1.0, 10, seed=0)

    assert {len(prompt.text) for prompt in first} == {128}
    assert first == dataset_client.random_prompts(_CharTokenizer(), 128, 1.0, 10, seed=0)
    assert first != dataset_client.random_prompts(_CharTokenizer(), 128, 1.0, 10, seed=1)


def test_a_random_prompt_pass_sends_its_count_with_the_model_s_tokenizer(tmp_path, server, monkeypatch):
    fake, base_url = server
    monkeypatch.setattr(dataset_client, "_load_tokenizer", lambda path: _CharTokenizer())
    result = tmp_path / "result.json"
    argv = [
        *("--base-url", base_url, "--served-model-name", "m", "--random-input-len", "32", "--tokenizer", "/m"),
        *("--num-prompts", "5", "--max-concurrency", "2", "--max-tokens", "8", "--seed", "0"),
        *("--metric-percentiles", "90,99", "--result", str(result)),
    ]

    assert dataset_client.main(argv) == 0
    assert json.loads(result.read_text())["completed"] == 5
    assert [len(body["messages"][0]["content"]) for body in fake.bodies] == [32] * 5


def test_a_random_prompt_pass_without_a_tokenizer_is_a_usage_error(server):
    _fake, base_url = server
    argv = [
        *("--base-url", base_url, "--served-model-name", "m", "--random-input-len", "32"),
        *("--num-prompts", "1", "--max-concurrency", "1", "--max-tokens", "8", "--seed", "0"),
        *("--metric-percentiles", "90"),
    ]

    with pytest.raises(SystemExit, match="needs --tokenizer"):
        dataset_client.main(argv)


def test_a_measured_pass_with_fewer_prompts_than_its_concurrency_says_the_level_is_not_filled(
    tmp_path, server, dataset, capsys
):
    _, base_url = server

    assert _run_client(base_url, dataset, tmp_path / "result.json", prompts=1) == 0
    assert _run_client(base_url, dataset, tmp_path / "result.json", prompts=2) == 0

    (warning,) = [line for line in capsys.readouterr().err.splitlines() if line.startswith("WARNING")]
    assert "sends 1 prompts at concurrency 2" in warning


def test_a_warmup_pass_sends_random_prompts_so_it_primes_none_of_the_dataset_the_measured_pass_sends(dataset: Path):
    tool, target, workload = ClientTool("/py", "/ix"), ClientTarget("http://h:1", "/models/m", "m"), _workload(dataset)
    without = replace(workload, dataset=None)
    random = client_argv(tool, target, without, warmup_pass(without))

    warmup = client_argv(tool, target, workload, warmup_pass(workload))
    measured = client_argv(tool, target, workload, ClientPass(0, 6, Path("/r/result.json")))

    assert warmup == random and "--dataset" not in warmup
    assert measured[1] == str(fixed.DATASET_CLIENT) and measured[measured.index("--dataset") + 1] == str(dataset)


def test_one_seed_sends_one_order_and_another_seed_another():
    pool = [dataset_client.Prompt(f"p{index}", index + 1) for index in range(10)]
    order = dataset_client.request_order(pool, 25, seed=0)
    assert order == dataset_client.request_order(pool, 25, seed=0)
    assert order != dataset_client.request_order(pool, 25, seed=1)
    assert set(order[:10]) == set(pool) == set(order[10:20])


def test_a_request_answered_without_usage_fails(tmp_path, server, dataset, capsys):
    fake, base_url = server
    fake.usage = False
    result = tmp_path / "result.json"

    assert _run_client(base_url, dataset, result) == 1
    assert "6 of 6 requests failed" in capsys.readouterr().err
    saved = json.loads(result.read_text())
    assert (saved["completed"], saved["benchmark_outcome"]["failed"]) == (0, 6)


def test_one_prompt_the_server_refuses_fails_the_pass_naming_its_line_and_the_status(tmp_path, server, capsys):
    fake, base_url = server
    fake.refused = "p7"
    forty = tmp_path / "forty.jsonl"
    forty.write_text("".join(json.dumps({"prompt": f"p{line}"}) + "\n" for line in range(1, 41)), encoding="utf-8")
    result = tmp_path / "result.json"

    assert _run_client(base_url, forty, result, prompts=40) == 1
    assert "line 7: HTTP 400" in capsys.readouterr().err
    verdict = json.loads(result.read_text())["benchmark_outcome"]
    assert (verdict["status"], verdict["failed"], verdict["refused"]) == ("failed", 1, ["line 7: HTTP 400"])


@pytest.mark.parametrize("line", ['{"prompt": ""}', '{"turns": []}', "[1]"])
def test_a_line_without_a_prompt_is_refused(tmp_path: Path, line: str):
    path = tmp_path / "bad.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(dataset_client.DatasetError, match="bad.jsonl:1"):
        dataset_client.read_prompts(path)


def test_a_prompt_holding_a_unicode_line_separator_is_one_line_of_the_file(tmp_path: Path):
    path = tmp_path / "prompts.jsonl"
    prompts = ["one\u2028prompt", "another\x85one"]
    lines = [json.dumps({"prompt": prompt}, ensure_ascii=False) for prompt in prompts]
    path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8", newline="")
    assert [prompt.text for prompt in dataset_client.read_prompts(path)] == prompts


def test_a_dataset_the_client_can_send_is_not_refused(dataset: Path):
    assert fixed.dataset_refusal(_workload(dataset)) is None


def test_percentiles_interpolate_as_numpy_does():
    values = [4.0, 1.0, 3.0, 2.0, 10.0]
    assert [dataset_client.percentile(values, p) for p in (50, 90, 99)] == pytest.approx([3.0, 7.6, 9.76])


def test_a_fixed_round_drives_the_dataset_client_through_its_measured_pass(tmp_path, server, dataset):
    fake, base_url = server
    config = _round_config(tmp_path, WorkloadKind.FIXED, fixed=_workload(dataset, num_warmups=0))
    (tmp_path / "run" / "client").mkdir(parents=True)
    clock = PhaseClock()
    fake_server = Server(base_url, True, None, lambda: True)
    gate = RoundGate(_DEADLINES, lambda: "", time.monotonic())
    outcome = run_fixed(FixedRound(config, ClientTool(sys.executable, "/unused"), fake_server, gate, clock))

    assert outcome.stop is None, outcome.stop
    assert [mark.phase for mark in clock.marks] == [Phase.MEASURED, Phase.FINISHED]
    assert len(fake.bodies) == 6
    metrics = outcome.metrics.to_document()
    assert (metrics["requested_requests"], metrics["completed_requests"], metrics["failed_requests"]) == (6, 6, 0)
    assert metrics["total_output_tokens"] == 24 and outcome.timed is not None
    assert not [key for key in fixed._RESULT_KEYS if metrics[key] is None]
