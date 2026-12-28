# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The fixed-shape load: InferenceX's ``infx.bench_serving`` client against the round's server, or for the measured
pass of a workload that names a prompt dataset, and every pass of a server that takes chat completions only
(``LoadApi.CHAT``), :mod:`inference_suite.load.dataset_client`, which writes the result keys this module reads. A
warmup pass sends random prompts even for a dataset workload: a server that keeps what it saw across requests (a
prefix cache, a draft's n-gram table) would otherwise meet the measured prompts already answered.

Every knob the client has a default for is passed, so two arms send the same requests whatever the client's defaults
become or whichever host runs it; a switch the load leaves off (``--use-chat-template``) is absent. The warmup is its own invocation on its own seed, with its result discarded; the measured invocation runs no
warmup of its own, so the measured window is the measured invocation and nothing else. A profile round's measured
pass sends the profile's prompt count, which keeps the load running past the server's capture window, and runs inside
the round's :class:`MeasuredWindow`.

A workload with a ``client`` command runs that command as its measured pass instead, with the ``SUITE_*`` names of
:func:`command_env` and no ``PYTHONPATH`` of the round's; it runs its own warmups, sends its own requests whatever
route the server takes them on, and writes InferenceX's result schema to the same file, which the round reads as it
reads InferenceX's. Asked to evaluate (``SUITE_RUN_EVAL=1``), it writes its accuracy score beside that file
(:func:`read_client_accuracy`). Its failure ends in the last line it wrote to stderr.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom_common.power_energy import TimedRun
from inference_suite.contracts.config import ClientCommand, FixedWorkload, ServerConfig, SuiteConfig
from inference_suite.contracts.launch import ClientInvocation
from inference_suite.contracts.layout import RunLayout
from inference_suite.contracts.report import ClientAccuracy, FailedStep, FixedMetrics, ReportError
from inference_suite.frameworks import LoadApi
from inference_suite.load import dataset_client, exit_stop, read_result
from inference_suite.runtime.phases import Phase, PhaseClock
from inference_suite.runtime.process import spawn
from inference_suite.runtime.server import Server, inherited_env
from inference_suite.runtime.watch import RoundGate, Stop, wait_child
from inference_suite.staging import CLIENT_MODULE
from inference_suite.telemetry.kv_poll import json_number

#: The OpenAI-compatible request format InferenceX sends; a server without it takes the fixed load from
#: :data:`DATASET_CLIENT`'s random prompts.
CLIENT_BACKEND = "vllm"
CLIENT_ENDPOINT = "/v1/completions"
CLIENT_RANDOM_PREFIX_LEN = 0
#: Each prompt-generation worker draws its chunk's padding seed in turn, so the count shapes the prompts; the client's
#: own default (``min(cpu_count, 8)``) would make them depend on the client host.
CLIENT_RANDOM_NUM_WORKERS = 8
#: The client a workload with a prompt dataset runs, and the fixed load of a server that takes chat completions only,
#: as a file: it imports nothing from this package.
DATASET_CLIENT = Path(__file__).with_name("dataset_client.py")
#: ``median_*`` gives the p50; these name the other percentiles the result's ``p<N>_*`` keys carry.
METRIC_PERCENTILES = (90, 99)
PERCENTILE_METRICS = ("ttft", "tpot", "itl", "e2el")
_WHAT = "the fixed client"
#: How much of a failed client command's stderr is read back for its last line.
_STDERR_TAIL_BYTES = 4096

#: Each :data:`FIXED_METRIC_KEYS` entry the client's result fills, by the result key that fills it.
_RESULT_KEYS: Mapping[str, str] = {
    "output_throughput": "output_throughput",
    "request_throughput": "request_throughput",
    "total_token_throughput": "total_token_throughput",
    "completed_requests": "completed",
    "requested_requests": "num_prompts",
    "duration_seconds": "duration",
    "total_input_tokens": "total_input_tokens",
    "total_output_tokens": "total_output_tokens",
    "e2el_mean_ms": "mean_e2el_ms",
    "e2el_p99_ms": "p99_e2el_ms",
    **{
        f"{metric}_{stat}_ms": f"{raw}_{metric}_ms"
        for metric in ("ttft", "tpot")
        for stat, raw in (("mean", "mean"), ("p50", "median"), ("p90", "p90"), ("p99", "p99"))
    },
}
#: The client's own request-count verdict, saved beside its metrics.
_OUTCOME_KEY = "benchmark_outcome"
#: The client stamps its timed run after loading its tokenizer and building its prompts, and before computing its
#: metrics and writing its result; InferenceX bounds the run's energy by these.
_TIMED_RUN_KEYS = ("benchmark_start_time_unix", "benchmark_end_time_unix", "duration")


@dataclass(frozen=True)
class ClientTool:
    """The staged client: the interpreter it runs under, the directory holding the pinned ``infx`` package, and the
    route the server takes its prompts on."""

    python: str
    package_root: str
    api: LoadApi = LoadApi.COMPLETIONS


@dataclass(frozen=True)
class ClientPass:
    """One invocation of the client: its prompt seed and count, and where it saves its result (``None``: nowhere)."""

    seed: int
    num_prompts: int
    result: Path | None


@dataclass(frozen=True)
class ClientTarget:
    """The server a pass measures: its URL, the model path the client reads the tokenizer from, and the name the
    server answers to."""

    base_url: str
    model_path: str
    served_model_name: str


def warmup_pass(workload: FixedWorkload) -> ClientPass | None:
    """The discarded pass before the measured one, on its own seed; ``None`` when the workload runs no warmup."""
    return ClientPass(workload.warmup_seed, workload.num_warmups, None) if workload.num_warmups else None


def fixed_client_env(tool: ClientTool) -> dict[str, str]:
    """The env the client gets beyond what the round inherits; ``launch.json`` records it."""
    return {"PYTHONPATH": tool.package_root}


def dataset_refusal(workload: FixedWorkload) -> Stop | None:
    """Why the client cannot send ``workload``'s prompt dataset, if it cannot; the round asks before its server
    starts."""
    dataset = workload.dataset
    if dataset is None:
        return None
    try:
        dataset_client.read_prompts(Path(dataset.path))
    except (OSError, ValueError) as exc:
        return Stop(FailedStep.CONFIG_INVALID, f"{_WHAT} cannot send the prompt dataset {dataset.path}: {exc}")
    return None


def client_argv(
    tool: ClientTool, target: ClientTarget, workload: FixedWorkload, client_pass: ClientPass
) -> tuple[str, ...]:
    """The client argv for one pass: every load knob explicit. Only a pass that saves its result sends the workload's
    prompt dataset; a warmup pass, which saves none, sends random prompts: InferenceX's, or :data:`DATASET_CLIENT`'s
    for a server that takes chat completions only."""
    if workload.dataset is not None and client_pass.result is not None:
        return _dataset_argv(tool, target, workload, ("--dataset", workload.dataset.path), client_pass)
    if tool.api is LoadApi.CHAT:
        source = (
            *("--random-input-len", str(workload.isl), "--random-range-ratio", str(workload.random_range_ratio)),
            *("--tokenizer", target.model_path),
        )
        return _dataset_argv(tool, target, workload, source, client_pass)
    return _inferencex_argv(tool, target, workload, client_pass)


def _dataset_argv(
    tool: ClientTool, target: ClientTarget, workload: FixedWorkload, source: tuple[str, ...], client_pass: ClientPass
) -> tuple[str, ...]:
    """:data:`DATASET_CLIENT`'s argv: ``source`` names its prompts, a dataset file or random prompts."""
    argv = [
        tool.python,
        str(DATASET_CLIENT),
        "--base-url",
        target.base_url,
        "--served-model-name",
        target.served_model_name,
        *source,
        "--num-prompts",
        str(client_pass.num_prompts),
        "--max-concurrency",
        str(workload.concurrency),
        "--max-tokens",
        str(workload.osl),
        "--seed",
        str(client_pass.seed),
        "--metric-percentiles",
        ",".join(str(percentile) for percentile in METRIC_PERCENTILES),
    ]
    if client_pass.result is not None:
        argv += ["--result", str(client_pass.result)]
    return tuple(argv)


def _inferencex_argv(
    tool: ClientTool, target: ClientTarget, workload: FixedWorkload, client_pass: ClientPass
) -> tuple[str, ...]:
    """InferenceX's argv, its tokenizer read from the served model's path."""
    argv = [
        tool.python,
        "-m",
        CLIENT_MODULE,
        "--backend",
        CLIENT_BACKEND,
        "--base-url",
        target.base_url,
        "--endpoint",
        CLIENT_ENDPOINT,
        "--model",
        target.model_path,
        "--served-model-name",
        target.served_model_name,
        "--tokenizer-mode",
        workload.tokenizer_mode,
        "--dataset-name",
        "random",
        "--random-input-len",
        str(workload.isl),
        "--random-output-len",
        str(workload.osl),
        "--random-range-ratio",
        str(workload.random_range_ratio),
        "--random-prefix-len",
        str(CLIENT_RANDOM_PREFIX_LEN),
        "--random-num-workers",
        str(CLIENT_RANDOM_NUM_WORKERS),
        "--num-prompts",
        str(client_pass.num_prompts),
        "--max-concurrency",
        str(workload.concurrency),
        "--request-rate",
        "inf",
        "--ignore-eos",
        "--num-warmups",
        "0",
        "--seed",
        str(client_pass.seed),
        "--percentile-metrics",
        ",".join(PERCENTILE_METRICS),
        "--metric-percentiles",
        ",".join(str(percentile) for percentile in METRIC_PERCENTILES),
    ]
    if workload.trust_remote_code:
        argv.append("--trust-remote-code")
    if client_pass.result is not None:
        argv += ["--save-result", "--result-dir", str(client_pass.result.parent)]
        argv += ["--result-filename", client_pass.result.name]
    return tuple(argv)


def fixed_metrics(result: Mapping[str, object]) -> FixedMetrics:
    """The report's fixed metrics from the client's saved result; what the result does not carry stays ``None``.

    Raises:
        ReportError: A value the result carries is not the type its metric takes.
    """
    measured: dict[str, Any] = {key: result.get(raw) for key, raw in _RESULT_KEYS.items()}
    outcome = result.get(_OUTCOME_KEY)
    if isinstance(outcome, Mapping):
        measured["failed_requests"] = outcome.get("failed")
    return FixedMetrics.of(measured)


def result_key(metric: str) -> str:
    """The key of the client's saved result the fixed metric ``metric`` is read from."""
    return _RESULT_KEYS[metric]


def timed_run(result: Mapping[str, object]) -> TimedRun | None:
    """The client's timed run from its saved result; ``None`` when the result does not stamp it."""
    start, end, duration = (json_number(result.get(key)) for key in _TIMED_RUN_KEYS)
    if start is None or end is None or duration is None:
        return None
    return TimedRun(start, end, duration)


@dataclass(frozen=True)
class FixedOutcome:
    """What the fixed load did: the client as it ran, its last exit code, its metrics, its timed run (the round's
    measured window), and why it failed, if it did.

    A client that exits non-zero after saving its result (its own request-failure gate) leaves both metrics and a stop.
    """

    invocation: ClientInvocation
    returncode: int | None
    metrics: FixedMetrics | None
    stop: Stop | None
    timed: TimedRun | None = None


class OutputActivity:
    """Counts a child's output as the server's activity, so a quiet server log while the child works is not a stall."""

    def __init__(self, server: Server, stdout: Path) -> None:
        self._server = server
        self._stdout = stdout
        self._size = -1

    def check(self, now: float) -> Stop | None:
        size = self._stdout.stat().st_size if self._stdout.exists() else 0
        if size != self._size:
            self._size = size
            self._server.note_output(now)
        return self._server.check(now)


@dataclass(frozen=True)
class MeasuredWindow:
    """What runs around the measured pass alone: ``open`` once the warmup is over, ``close`` once the measured pass
    has ended, however it ended. ``open`` returns why the round has to end before the measured pass, if it has to."""

    open: Callable[[], Stop | None]
    close: Callable[[], None]


@dataclass(frozen=True)
class FixedRound:
    """What the fixed load runs in: the round's config, the staged client, its server, gates, phase clock and the
    window around its measured pass (``None``: none)."""

    config: SuiteConfig
    tool: ClientTool
    server: Server
    gate: RoundGate
    clock: PhaseClock
    window: MeasuredWindow | None = None


def _run_pass(
    fixed_round: FixedRound, argv: tuple[str, ...], own_env: Mapping[str, str], phase: Phase
) -> tuple[int | None, Stop | None]:
    config = fixed_round.config
    layout = RunLayout(Path(config.paths.run_dir))
    env = {**inherited_env(config.server), **own_env}
    fixed_round.clock.mark(phase)
    try:
        child = spawn(argv, env, layout.client_stdout, layout.client_stderr)
    except OSError as exc:
        return None, Stop(FailedStep.CLIENT_FAILED, f"{_WHAT} could not be started: {exc}")
    ended = wait_child(child, fixed_round.gate, OutputActivity(fixed_round.server, layout.client_stdout).check)
    returncode = None if isinstance(ended, Stop) else ended.returncode
    return returncode, exit_stop(ended, _WHAT, layout.client_stderr)


def _workload(config: SuiteConfig) -> FixedWorkload:
    if config.fixed is None:
        raise ValueError(f"the fixed load needs a fixed workload, got {config.workload.value}")
    return config.fixed


def _target(server: ServerConfig, base_url: str) -> ClientTarget:
    return ClientTarget(base_url, server.model_path, server.served_model_name)


def client_refusal(workload: FixedWorkload) -> Stop | None:
    """Why ``workload``'s client command cannot run, if it cannot; the round asks before its server starts."""
    if workload.client is None:
        return None
    program = workload.client.program
    if not os.path.isfile(program) or not os.access(program, os.X_OK):
        return Stop(FailedStep.CONFIG_INVALID, f"the client command {program} is not an executable file")
    return None


def _command_stop(workload: FixedWorkload, stop: Stop | None, stderr: Path) -> Stop | None:
    """``stop``, ending in the last non-empty line a failed client command wrote to ``stderr``: the program's reason,
    where a reader that keeps only the end of the detail sees it."""
    if stop is None or workload.client is None or stop.step is not FailedStep.CLIENT_FAILED:
        return stop
    with stderr.open("rb") as handle:
        handle.seek(max(0, stderr.stat().st_size - _STDERR_TAIL_BYTES))
        lines = handle.read().decode(errors="replace").splitlines()
    last = next((line.strip() for line in reversed(lines) if line.strip()), "")
    return Stop(stop.step, f"{stop.detail}: {last}") if last else stop


def scored_by_client(config: SuiteConfig) -> bool:
    """Whether the fixed round's client command evaluates it, in place of lm-eval."""
    client = _workload(config).client
    return client is not None and client.evaluate


def command_env(config: SuiteConfig, client: ClientCommand, base_url: str, measured: ClientPass) -> dict[str, str]:
    """``client``'s env beyond what the round inherits: the round's server, the measured pass's knobs and the scratch
    it may write for the round alone. The Hugging Face caches are the ones the round inherits, as for the round's own
    eval, so what the program prepared there before the session is not fetched again each round."""
    workload, server = _workload(config), config.server
    return {
        "SUITE_BASE_URL": base_url,
        "SUITE_SERVED_MODEL_NAME": server.served_model_name,
        "SUITE_MODEL_PATH": server.model_path,
        "SUITE_TRUST_REMOTE_CODE": "1" if workload.trust_remote_code else "0",
        "SUITE_RESULT_FILE": str(measured.result),
        "SUITE_SEED": str(measured.seed),
        "SUITE_NUM_PROMPTS": str(measured.num_prompts),
        "SUITE_CONCURRENCY": str(workload.concurrency),
        "SUITE_ISL": str(workload.isl),
        "SUITE_OSL": str(workload.osl),
        "SUITE_RUN_EVAL": "1" if client.evaluate else "0",
        "SUITE_SCRATCH_DIR": str(RunLayout(Path(config.paths.run_dir)).client_scratch),
    }


def read_client_accuracy(path: Path) -> ClientAccuracy | Stop:
    """The score a client command asked to evaluate wrote to ``path``; a missing or unreadable file fails the round's
    accuracy, never its load."""
    try:
        return ClientAccuracy.from_written(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return Stop(FailedStep.EVAL_FAILED, f"the client command was asked to evaluate and wrote no {path}")
    except (OSError, ValueError) as exc:
        return Stop(FailedStep.EVAL_FAILED, f"the client command's accuracy {path} is unreadable: {exc}")


def measured_invocation(config: SuiteConfig, tool: ClientTool, base_url: str) -> ClientInvocation:
    """The measured pass as ``launch.json`` records it, before the round's server is up."""
    workload = _workload(config)
    profiled = config.profile.num_prompts if config.profile.enabled else None
    prompts = workload.num_prompts if profiled is None else profiled
    measured = ClientPass(workload.seed, prompts, RunLayout(Path(config.paths.run_dir)).inferencex_result)
    if workload.client is not None:
        argv, env = workload.client.argv, command_env(config, workload.client, base_url, measured)
    else:
        argv, env = client_argv(tool, _target(config.server, base_url), workload, measured), fixed_client_env(tool)
    return ClientInvocation(argv=argv, env=env, seed=workload.seed, warmup_seed=workload.warmup_seed)


def run_fixed(fixed_round: FixedRound) -> FixedOutcome:
    """Run the warmup pass (when the workload asks for one), then the measured pass, and read the measured result."""
    config = fixed_round.config
    workload = _workload(config)
    layout = RunLayout(Path(config.paths.run_dir))
    invocation = measured_invocation(config, fixed_round.tool, fixed_round.server.base_url)
    warmup = warmup_pass(workload)
    if warmup is not None:
        target = _target(config.server, fixed_round.server.base_url)
        argv = client_argv(fixed_round.tool, target, workload, warmup)
        returncode, stop = _run_pass(fixed_round, argv, fixed_client_env(fixed_round.tool), Phase.WARMUP)
        if stop is not None:
            return FixedOutcome(invocation, returncode, None, stop)
    if workload.client is not None:
        layout.client_scratch.mkdir(parents=True, exist_ok=True)
    window = fixed_round.window
    refused = None if window is None else window.open()
    if refused is not None:
        return FixedOutcome(invocation, None, None, refused)
    returncode, stop = _run_pass(fixed_round, invocation.argv, invocation.env, Phase.MEASURED)
    stop = _command_stop(workload, stop, layout.client_stderr)
    fixed_round.clock.mark(Phase.FINISHED)
    if window is not None:
        window.close()
    if stop is not None and stop.step is not FailedStep.CLIENT_FAILED:
        return FixedOutcome(invocation, returncode, None, stop)
    result = read_result(layout.inferencex_result, _WHAT)
    if isinstance(result, Stop):
        return FixedOutcome(invocation, returncode, None, stop or result)
    try:
        metrics = fixed_metrics(result)
    except ReportError as exc:
        return FixedOutcome(invocation, returncode, None, stop or Stop(FailedStep.CLIENT_OUTPUT_MISSING, str(exc)))
    return FixedOutcome(invocation, returncode, metrics, stop, timed_run(result))


__all__ = [
    "CLIENT_RANDOM_NUM_WORKERS",
    "CLIENT_RANDOM_PREFIX_LEN",
    "ClientPass",
    "ClientTarget",
    "ClientTool",
    "DATASET_CLIENT",
    "FixedOutcome",
    "FixedRound",
    "MeasuredWindow",
    "OutputActivity",
    "client_argv",
    "client_refusal",
    "command_env",
    "dataset_refusal",
    "fixed_client_env",
    "fixed_metrics",
    "measured_invocation",
    "read_client_accuracy",
    "result_key",
    "run_fixed",
    "scored_by_client",
    "timed_run",
    "warmup_pass",
]
