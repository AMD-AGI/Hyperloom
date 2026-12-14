# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The AgentX workload: what ``--benchmark-config`` asks, and how a campaign on it is measured and graded.

A synthetic workload is said by flags (``--conc``, ``--isl``, ``--osl``). AgentX is said by a file, as in Hyperloom
1.x: one ``benchmark:`` mapping that names the framework, the model, the precision, the sizes and the concurrency. A
campaign on it replays recorded agent traces against the server, and is graded on how interactive the server stays
for each user, not on throughput alone.

What is AgentX's own is here: reading and holding the file, the round's ``agentx`` section, how long a round may
take, what a round's report must show to count, the objective the engine grades by, and the rule the engine's agent
is given. The rest is the front door's as for any workload.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused

FIXED, AGENTX = "fixed", "agentx"
#: The frameworks 2.0 serves an AgentX workload on. 1.x also takes atom.
FRAMEWORKS = ("sglang", "vllm")
#: The trace window, in seconds, when the file names none.
DEFAULT_DURATION_SEC = 3600
WARMUP_REQUESTS_PER_LANE = 11
#: The share of requests that may fail before a round is no measurement.
FAILED_REQUEST_THRESHOLD = 0.10
CORPUS_ENV = "WEKA_LOADER_OVERRIDE"
_ON = ("true", "enabled", "enable", "yes", "1")
#: Keys of the file that tune Hyperloom 1.x's own loop or its launch, which 2.0 gives another way.
_NOT_TAKEN = {
    "speculative_draft_limits": "2.0 holds speculative decoding's settings to the workload's, and does not search them",
    "profiler": "2.0's campaign profiles by itself",
}
_ENV_REFUSED_PREFIXES = ("AIPERF_", "AGENTX_", "AGENTIC_")
_ENV_REFUSED = ("ISL", "OSL", "RANDOM_RANGE_RATIO", "MAX_MODEL_LEN", "EP_SIZE")

#: How the engine grades an AgentX campaign, as 1.x does: the p50 of normalized interactivity must rise 2 %, with
#: its p90, the total token throughput and the decode speed each within 5 %, and at most 10 % of requests failing.
OBJECTIVE: dict[str, Any] = {
    "metric": "e2e_norm_intvty_p50",
    "bar_pct": 2,
    "guards": [
        {"metric": "e2e_norm_intvty_p90", "band_pct": 5},
        {"metric": "total_token_throughput", "band_pct": 5},
        {"metric": "decode_speed_p50", "direction": "max", "band_pct": 5},
        {"metric": "request_error_rate", "max_pct": 10},
    ],
}
GRADED_ON = OBJECTIVE["metric"]
#: What the engine reads of a round: the graded figure, its guards, and the output throughput for each GPU.
READ_KEYS = (
    "e2e_norm_intvty_p50",
    "e2e_norm_intvty_p90",
    "total_token_throughput",
    "decode_speed_p50",
    "request_error_rate",
    "output_throughput",
)
#: The rules the engine's agent is given beside the pack's own.
DIRECTIVES = (
    "The workload is the AgentX trace replay at this concurrency: it is fixed. Do not change the client, the corpus, "
    "the trace window or the concurrency.",
    "Speculative decoding's depth and its acceptance settings are the workload's, not a lever: do not change the "
    "speculative flags or the simulated-acceptance variables of the launch.",
    "A change is kept on the p50 of normalized interactivity, measured by the host's bench. Throughput alone does "
    "not keep a change.",
)


#: Hyperloom 1.x's switch for an AgentX campaign whose workload is given by the ordinary flags, with no file.
ENV_SWITCH = "HYPERLOOM_AGENTX"
#: The precision a session records when no ``--precision`` names one, as in 1.x.
DEFAULT_PRECISION = "bf16"


def asked(environ: Mapping[str, str]) -> bool:
    """Whether the environment asks for an AgentX campaign from the command line's own flags."""
    return str(environ.get(ENV_SWITCH, "")).strip().lower() in _ON


def from_flags(
    *, framework: str, model: str, model_path: str, precision: str, tp: int, ep: int, conc: int,
    duration_sec: int | None = None, docker_image: str = "",
) -> dict[str, Any]:  # fmt: skip
    """The ``benchmark:`` mapping of a campaign whose workload the flags gave, in the form Hyperloom 1.x writes
    into a session: the file the session keeps, which ``--benchmark-config`` takes again."""
    benchmark: dict[str, Any] = {
        "framework": framework,
        "model": model,
        "precision": precision,
        "run_mode": "local",
        "agentx": {"enabled": True, "mode": "canonical", "launch_overrides": {"version": 1}},
        "envs": {"TP": tp, "EP_SIZE": ep, "CONC": conc},
        "profiler": {"torch_profiler": {"enabled": False}},
    }
    if model_path:
        benchmark["envs"]["MODEL_PATH"] = model_path
    if duration_sec is not None:
        benchmark["envs"]["DURATION"] = duration_sec
    if docker_image:
        benchmark["docker_image"] = docker_image
    return benchmark


def text(benchmark: Mapping[str, Any]) -> str:
    """``benchmark`` as the text of a benchmark config: YAML, or JSON (which YAML reads) where PyYAML is not
    installed."""
    document = {"benchmark": dict(benchmark)}
    try:
        import yaml
    except ImportError:
        import json

        return json.dumps(document, indent=2) + "\n"
    return str(yaml.safe_dump(document, sort_keys=False))


#: What simulates speculative acceptance in a launch, whatever the framework: an AgentX launch may carry it, and a
#: GSM8K round must not, since a simulated acceptance says nothing of the answers.
_SIMULATED_ENV_PREFIXES = ("SGLANG_SIMULATE_ACC_", "LLAMA_ARG_SPEC_SYNTH_")
_SIMULATED_FLAG_PREFIXES = ("spec-decode-acceptance", "spec-synth")
_SPEC_CONFIG = "speculative-config"
_SAMPLER, _LENGTH, _SYNTHETIC = "rejection_sample_method", "synthetic_acceptance_length", "synthetic"


def _simulates(key: str, value: object) -> bool:
    """Whether the ``--speculative-config`` key ``key`` with ``value`` simulates acceptance: the forced length
    always, the sampler only when it is the synthetic one."""
    key = key.replace("-", "_")
    return key == _LENGTH or (key == _SAMPLER and str(value).strip().lower() == _SYNTHETIC)


def real_acceptance(
    words: Sequence[str], env: Mapping[str, str], framework: str = ""
) -> tuple[list[str], dict[str, str]]:
    """The launch ``words`` and ``env`` with every simulation of speculative acceptance taken out, and nothing else
    changed: the draft, its length and its method stay. For a round that judges answers (GSM8K) on a launch whose
    campaign replays a trace with a simulated acceptance.

    Taken out, as Hyperloom 1.x's accuracy round does for every framework (``framework`` is taken for the record and
    changes nothing): the variables that start ``SGLANG_SIMULATE_ACC_`` or ``LLAMA_ARG_SPEC_SYNTH_``; a flag that
    starts ``--spec-decode-acceptance`` or ``--spec-synth``, with its values; vLLM's
    ``--speculative-config.rejection_sample_method`` when its value is ``synthetic`` and
    ``--speculative-config.synthetic_acceptance_length`` always (also written with hyphens); and those two keys of a
    ``--speculative-config`` given as a JSON object, which is restated without them."""
    import json

    from hyperloom.frontdoor import launch  # here, not above: the launch module reads this one

    kept: list[str] = []
    for flag, group in launch.groups(list(words)):
        name = flag.lstrip("-")
        head, eq, joined = group[0].partition("=")
        values = [joined, *group[1:]] if eq else group[1:]
        if not flag:
            kept += group
        elif name.startswith(_SIMULATED_FLAG_PREFIXES):
            continue
        elif name.startswith(_SPEC_CONFIG + "."):
            if not _simulates(name[len(_SPEC_CONFIG) + 1 :], values[0] if values else ""):
                kept += group
        elif name == _SPEC_CONFIG and len(values) == 1:
            try:
                held = json.loads(values[0])
            except ValueError:
                held = None
            if not isinstance(held, dict):
                kept += group
                continue
            left = json.dumps({key: value for key, value in held.items() if not _simulates(str(key), value)})
            kept += [f"{head}={left}"] if eq else [head, left]
        else:
            kept += group
    return kept, {name: value for name, value in env.items() if not name.startswith(_SIMULATED_ENV_PREFIXES)}


def _on(value: object) -> bool:
    if isinstance(value, Mapping):
        return value.get("enabled") is not False
    return value is True or str(value).strip().lower() in _ON


def read(path: str | Path) -> dict[str, Any]:
    """The ``benchmark:`` mapping of the file at ``path``. Refuses a file that is missing or is no such file."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise Refused(f"--benchmark-config {path} is not a file")
    try:
        import yaml
    except ImportError:
        raise Refused("--benchmark-config needs PyYAML to be read: install it (pip install PyYAML)") from None
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as error:
        raise Refused(f"--benchmark-config {path} is not YAML: {error}") from None
    benchmark = document.get("benchmark") if isinstance(document, Mapping) else None
    if not isinstance(benchmark, Mapping):
        raise Refused(f"--benchmark-config {path} has no `benchmark:` mapping")
    return dict(benchmark)


def _positive(envs: Mapping[str, Any], name: str, lines: list[str], *, required: bool = False) -> int | None:
    value = envs.get(name)
    if value is None:
        if required:
            lines.append(f"the benchmark config's envs.{name} is required")
        return None
    try:
        number = int(str(value))
    except ValueError:
        number = 0
    if number < 1:
        lines.append(f"the benchmark config's envs.{name} is {value!r}, not a whole number of 1 or more")
        return None
    return number


def bound(benchmark: Mapping[str, Any]) -> dict[str, Any]:
    """What the file gives a campaign: ``framework``, ``model``, ``precision``, ``tp``, ``conc``, and when it names
    them ``ep``, ``duration_sec``, ``dataset`` and ``docker_image``. Refuses, with every reason at once, a file 2.0
    cannot run as it says."""
    lines: list[str] = []
    for key in ("framework", "model", "precision"):
        if not str(benchmark.get(key) or "").strip():
            lines.append(f"the benchmark config's `{key}` is required")
    framework = str(benchmark.get("framework") or "").strip().lower()
    if framework and framework not in FRAMEWORKS:
        lines.append(
            f"the benchmark config's framework is {framework}: 2.0 serves AgentX on {' and '.join(FRAMEWORKS)}"
        )
    section = benchmark.get("agentx")
    if not _on(section):
        lines.append("the benchmark config does not turn `agentx` on: 2.0 takes --benchmark-config for AgentX only")
    envs = benchmark.get("envs") if isinstance(benchmark.get("envs"), Mapping) else {}
    tp = _positive(envs, "TP", lines, required=True)
    conc = _positive(envs, "CONC", lines, required=True)
    ep = _positive(envs, "EP_SIZE" if "EP_SIZE" in envs else "EP", lines)
    duration = _positive(envs, "DURATION", lines)
    for name in envs:
        if str(name).startswith(_ENV_REFUSED_PREFIXES):
            lines.append(f"the benchmark config's envs.{name} is refused: the client's settings are the workload's")
    if isinstance(section, Mapping):
        if str(section.get("mode") or "canonical") != "canonical":
            lines.append(f"the benchmark config's agentx.mode is {section.get('mode')!r}: only `canonical` is measured")
        if section.get("concurrency") not in (None, conc):
            lines.append(
                f"the benchmark config's agentx.concurrency ({section.get('concurrency')}) differs from envs.CONC"
            )
        if section.get("failed_request_threshold") not in (None, FAILED_REQUEST_THRESHOLD):
            lines.append(f"the benchmark config's agentx.failed_request_threshold is not {FAILED_REQUEST_THRESHOLD}")
        overrides = section.get("launch_overrides")
        # 1.x writes an empty set of overrides, with its version alone, into every session's file.
        if overrides and not (isinstance(overrides, Mapping) and set(overrides) <= {"version"}):
            lines.append(
                "the benchmark config's agentx.launch_overrides is refused: give the launch with --reference-script, "
                "--server-args and --extra-env"
            )
    for key, why in _NOT_TAKEN.items():
        held = benchmark.get(key)
        enabled = isinstance(held, Mapping) and any(
            isinstance(part, Mapping) and part.get("enabled") is True for part in held.values()
        )
        if held and (key != "profiler" or enabled):
            lines.append(f"the benchmark config's `{key}` is refused: {why}")
    if lines:
        raise Refused(*lines)
    out: dict[str, Any] = {
        "framework": framework,
        "model": str(envs.get("MODEL_PATH") or benchmark["model"]).strip(),
        "model_id": str(benchmark["model"]).strip(),
        "precision": str(benchmark["precision"]).strip(),
        "tp": tp,
        "conc": conc,
    }
    for name, value in (
        ("ep", ep),
        ("duration_sec", duration),
        ("dataset", str(envs.get(CORPUS_ENV) or "").strip()),
        ("docker_image", str(benchmark.get("docker_image") or "").strip()),
    ):
        if value:
            out[name] = value
    return out


def conflicts(
    bound_values: Mapping[str, Any],
    given: Mapping[str, Any],
    extra_env: Mapping[str, str],
    how: str = "--benchmark-config",
) -> list[str]:
    """One line for each thing the command line says against the file, and for each flag an AgentX workload has no
    use for. ``given`` holds the flags the command line gave, by name; ``how`` is what made the campaign an AgentX
    one, for the lines."""
    lines = []
    for flag, key in (("--framework", "framework"), ("--tp", "tp"), ("--conc", "conc")):
        value = given.get(key)
        if value is not None and value != bound_values.get(key):
            lines.append(f"{flag} {value} differs from the benchmark config's ({bound_values.get(key)})")
    if given.get("model") is not None and str(given["model"]) not in (bound_values["model"], bound_values["model_id"]):
        lines.append(f"--model {given['model']} differs from the benchmark config's ({bound_values['model']})")
    for flag, key in (("--isl", "isl"), ("--osl", "osl"), ("--max-model-len", "max_model_len")):
        if given.get(key) is not None:
            lines.append(f"{flag} is refused with {how}: an AgentX replay has no sequence shape to set")
    for name in extra_env:
        if name in _ENV_REFUSED or name.startswith(_ENV_REFUSED_PREFIXES):
            lines.append(f"--extra-env {name} is refused with {how}: it is the workload's to set")
    return lines


def recorded(bound_values: Mapping[str, Any]) -> dict[str, Any]:
    """What the file says that a session records and does not act on, under the manifest's keys."""
    return {key: bound_values[key] for key in ("precision", "ep", "docker_image") if key in bound_values}


# -- the round ---------------------------------------------------------------------------------------------------------


def round_seconds(conc: int, duration_sec: int) -> int:
    """The longest one AgentX round may take, as 1.x bounds it: the server's wait, the warmup's requests, the window
    and its finishing, and never less than 7,800 s for the full window."""
    bound_ = 1800 + (WARMUP_REQUESTS_PER_LANE * conc + 1) * 20 + duration_sec + 40 + 300
    return max(bound_, 7800) if duration_sec >= DEFAULT_DURATION_SEC else bound_


def corpus(dataset: str, base_launch: Mapping[str, Any]) -> str:
    """The corpus a round replays: the file's, else the one the base launch's client names. Refuses when neither
    names one."""
    client = base_launch.get("client") if isinstance(base_launch.get("client"), Mapping) else {}
    env = client.get("env") if isinstance(client.get("env"), Mapping) else {}
    name = dataset or str(env.get(CORPUS_ENV) or "").strip()
    if not name:
        raise Refused(
            f"no corpus is named for the AgentX replay: the base launch's client names none, and the benchmark "
            f"config has no envs.{CORPUS_ENV}"
        )
    return name


def section(conc: int, duration_sec: int, dataset: str, base_launch: Mapping[str, Any]) -> dict[str, Any]:
    """The round config's ``agentx`` section."""
    client = base_launch.get("client") if isinstance(base_launch.get("client"), Mapping) else {}
    env = client.get("env") if isinstance(client.get("env"), Mapping) else {}
    client_env = {str(k): str(v) for k, v in env.items() if str(k).startswith("AIPERF_")}
    client_env["AIPERF_EXPERIMENTAL_FAST"] = "0"
    return {
        "concurrency": conc,
        "dataset": corpus(dataset, base_launch),
        "duration_sec": duration_sec,
        "warmup_requests_per_lane": WARMUP_REQUESTS_PER_LANE,
        "seed": 0,
        "warmup_seed": 0,
        "failed_request_threshold": FAILED_REQUEST_THRESHOLD,
        "client_env": client_env,
    }


def _number(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def result(report: Mapping[str, Any] | None, exit_code: int, cards: int) -> dict[str, Any]:
    """What an AgentX round measured, under the names the engine grades by. ``status`` is ``ok`` only for a round
    1.x would call a measurement: completed, not cut by the failed-request threshold, not the fast mode, no request
    over the context, some answered, at most 10 % failed. Any other word says why, and then no figure is given."""
    report = report or {}
    held = report.get("agentx") if isinstance(report.get("agentx"), Mapping) else {}
    counts = held.get("counts") if isinstance(held.get("counts"), Mapping) else {}
    throughput = held.get("throughput") if isinstance(held.get("throughput"), Mapping) else {}
    latency = held.get("latency_seconds") if isinstance(held.get("latency_seconds"), Mapping) else {}
    intvty = held.get("e2e_norm_intvty") if isinstance(held.get("e2e_norm_intvty"), Mapping) else {}
    successful = _number(counts.get("successful")) or 0.0
    errors = max((_number(counts.get("dropped_total")) or 0.0) - (_number(counts.get("warmup_dropped")) or 0.0), 0.0)
    error_rate = 100.0 * errors / (successful + errors) if successful + errors else None
    p50, p90 = _number(intvty.get("p50")), _number(intvty.get("p90"))
    total, output = (
        _number(throughput.get("total_tokens_per_second")),
        _number(throughput.get("output_tokens_per_second")),
    )
    tpot_p50 = _number(latency.get("tpot_p50"))
    why = None
    if not report:
        why = f"the round left no report (inference_suite exited {exit_code})"
    elif exit_code != 0 or report.get("run_status") != "completed":
        detail = ": ".join(str(report[key]) for key in ("failed_step", "failure_detail") if report.get(key))
        why = f"the round ended {report.get('run_status')!r} (exit {exit_code})" + (f": {detail}" if detail else "")
    elif held.get("stopped_by_threshold"):
        why = "the replay was cut: too many requests failed"
    elif held.get("fast_mode"):
        why = "the replay ran in the client's fast mode, which is no measurement"
    elif _number(counts.get("context_overflow")):
        why = f"{int(counts['context_overflow'])} requests were longer than the server's context"
    elif not successful:
        why = "no request was answered"
    elif error_rate is not None and error_rate > 100.0 * FAILED_REQUEST_THRESHOLD:
        why = f"{error_rate:.1f} % of the requests failed, over {100.0 * FAILED_REQUEST_THRESHOLD:.0f} %"
    elif not (p50 and p90 and total and output and tpot_p50 and (_number(throughput.get("duration_seconds")) or 0) > 0):
        why = "the report lacks a graded figure (interactivity, throughput or the time for each token)"
    if why is not None:
        return {"status": f"failed: {why}", "source": "inference_suite", "workload": AGENTX}
    seconds = {f"{name}_ms": 1000.0 * value for name, value in latency.items() if _number(value) is not None}
    return {
        "status": "ok",
        "source": "inference_suite",
        "workload": AGENTX,
        "e2e_norm_intvty_p50": p50,
        "e2e_norm_intvty_p90": p90,
        "total_token_throughput": total,
        "decode_speed_p50": 1.0 / tpot_p50,
        "request_error_rate": error_rate or 0.0,
        "output_throughput": output / cards,
        "output_throughput_total": output,
        "num_gpus": cards,
        **seconds,
        **{key: throughput[key] for key in ("request_throughput", "input_tokens_per_second", "duration_seconds")
           if _number(throughput.get(key)) is not None},
        "completed_requests": int(successful),
        "failed_requests": int(errors),
    }  # fmt: skip


def bench_minutes(conc: int, duration_sec: int) -> int:
    """How long the engine must let one bench take, in minutes."""
    return math.ceil(round_seconds(conc, duration_sec) / 60)


__all__ = [
    "AGENTX",
    "DEFAULT_DURATION_SEC",
    "DIRECTIVES",
    "FIXED",
    "FRAMEWORKS",
    "GRADED_ON",
    "real_acceptance",
    "OBJECTIVE",
    "READ_KEYS",
    "bench_minutes",
    "bound",
    "conflicts",
    "corpus",
    "read",
    "recorded",
    "result",
    "round_seconds",
    "section",
]
