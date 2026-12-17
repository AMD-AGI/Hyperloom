# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The bench of record: every measurement of a campaign is one round of ``inference_suite``, as in Hyperloom 1.x.

Two halves. At a session's start the front door writes the round's config (``suite_round.yaml``) from the campaign
and the session's base launch, and gives the engine a bench command and the file to read its result from. During
the campaign the engine runs that command for each measurement, against the server it has started::

    python <this file> --config <session>/suite_round.yaml --port <port> --out <dir>

The command runs ``python -m inference_suite run`` with the server as an external one, so the round starts and
stops nothing, and then writes ``<dir>/bench.json`` under the names the engine's pack reads: the output throughput
for each GPU, with the whole server's and the latencies beside it. The round records the power of the server's
cards over its measured window, where this host can be sampled, and ``bench.json`` carries the watts too
(``hyperloom.power.watts``).

A round needs the suite's tools staged once (``python -m inference_suite stage --tool-cache <dir>``). Without them
a run is refused before anything is made. ``HYPERLOOM_BENCH=engine`` keeps the engine pack's own bench instead, for
a machine with nothing staged; the session's manifest says which bench made its numbers.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __name__ == "__main__":  # run by its path, from any working directory and any environment
    # The command the front door wrote names the folders the packages are in, after --import-path. A command
    # that names none has them all two folders above this file.
    _named = [word for flag, word in zip(sys.argv, sys.argv[1:]) if flag == "--import-path"]
    sys.path[:0] = _named[-1].split(os.pathsep) if _named else [str(Path(__file__).resolve().parents[2])]

from hyperloom.frontdoor import Refused, agentx, packages, pathenv
from hyperloom.frontdoor.flags import Campaign, is_secret
from hyperloom.frontdoor.launch import GPU_MASKS, Launch, split_words
from hyperloom.power import watts

ENV_BENCH = "HYPERLOOM_BENCH"
SUITE, ENGINE = "suite", "engine"
ENV_TOOL_CACHE = "HYPERLOOM_TOOL_CACHE"
ROUND_CONFIG = "suite_round.yaml"
MANIFEST_FILE = "staging_manifest.json"
BENCH_FILE = "bench.json"
ROUND_DIR = "round"
#: The longest a measured round may take, in seconds.
ROUND_SECONDS = 3600
#: The figures of a round's report that are copied as they are.
_COPIED = (
    "total_token_throughput", "request_throughput", "ttft_mean_ms", "ttft_p50_ms", "ttft_p90_ms", "ttft_p99_ms",
    "tpot_mean_ms", "tpot_p50_ms", "tpot_p90_ms", "tpot_p99_ms", "e2el_mean_ms", "e2el_p99_ms", "completed_requests",
    "requested_requests", "failed_requests", "duration_seconds",
)  # fmt: skip
#: What the engine takes from ``bench.json``: its pack's metric and second metric, and the whole server's figure.
READ_KEYS = ("output_throughput", "p90_interactivity", "output_throughput_total")
#: The hub's token goes to an AgentX round's client, by name: the replay loads its corpus from the hub.
_HUB_TOKENS = frozenset({"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"})


# -- at a session's start ----------------------------------------------------------------------------------------------


def which(environ: Mapping[str, str]) -> str:
    """Which bench measures the campaign: the suite's unless ``HYPERLOOM_BENCH=engine``."""
    asked = environ.get(ENV_BENCH, "").strip().lower() or SUITE
    if asked not in (SUITE, ENGINE):
        raise Refused(f"${ENV_BENCH}={asked} is refused: it is `{SUITE}` (the bench of record) or `{ENGINE}`")
    return asked


def prompts(conc: int, isl: int, osl: int) -> int:
    """Requests a measured round sends, as in Hyperloom 1.x: fewer waves the longer each sequence runs."""
    length = isl + osl
    waves = 10 if length <= 1024 else 5 if length <= 4096 else 3 if length <= 16384 else 2
    return conc * waves


def tool_cache(workspace_root: Path, environ: Mapping[str, str]) -> tuple[Path, str]:
    """The staged tool cache and the sha256 of its manifest. Refuses when nothing is staged there."""
    given = environ.get(ENV_TOOL_CACHE, "").strip()
    cache = Path(given).expanduser() if given else workspace_root / "runtime" / "tool-cache"
    try:
        digest = hashlib.sha256((cache / MANIFEST_FILE).read_bytes()).hexdigest()
    except OSError:
        raise Refused(
            f"a campaign is measured with inference_suite's tools, and none are staged in {cache}",
            f"stage them once: python -m inference_suite stage --tool-cache {cache}"
            f" (or name where they are with ${ENV_TOOL_CACHE})",
            f"to measure with the engine's own bench instead, set ${ENV_BENCH}={ENGINE}",
        ) from None
    return cache.resolve(), digest


def base_digest(document: Mapping[str, Any]) -> str:
    """The digest a round holds the session's base launch to. Refuses a base launch a round would not take."""
    try:
        from inference_suite.contracts import BaseLaunch  # the suite's public contract
    except ImportError as error:
        raise Refused(f"inference_suite cannot be imported here ({error}): install its needs, PyYAML and packaging")
    try:
        return BaseLaunch.from_document(dict(document)).digest()
    except ValueError as error:
        raise Refused(f"the base launch is not one a measured round takes: {error}") from None


def round_config(
    campaign: Campaign, launch: Launch, *, session_dir: Path, cache: Path, manifest_sha256: str, digest: str, port: int
) -> dict[str, Any]:
    """The config of one round against the campaign's server, as an external one (``inference-suite-config/1``): a
    fixed round, or for an AgentX campaign a replay of its corpus. The port and the inherited environment are the
    command's to fill at each measurement."""
    if campaign.workload == agentx.AGENTX:
        return {
            "schema": "inference-suite-config/1",
            "server": {
                "base": {"path": str(session_dir / "base_launch.json"), "digest": digest},
                "model_path": campaign.model,
                "served_model_name": campaign.model_name,
                "host": "127.0.0.1",
                "port": port,
                "gpus": list(range(launch.tp)),
                "framework_python": sys.executable,
                "env": {"inherit": []},
            },
            "workload": {"kind": "agentx"},
            "agentx": agentx.section(campaign.conc, campaign.duration_sec, campaign.dataset, launch.document),
            "profile": {"enabled": False},
            "eval": {
                "enabled": False,
                "num_fewshot": 5,
                "concurrency": campaign.conc,
                "probe": {"enabled": False, "min_samples": 128, "length_ratio": 0.75},
            },
            "telemetry": {"gpu": {"enabled": True, "interval_sec": 1.0}, "kv": {"enabled": False}},
            "lifecycle": {"mode": "external", "pid_dir": None},
            "deadlines": {
                "boot_sec": 600,
                "round_sec": agentx.round_seconds(campaign.conc, campaign.duration_sec),
                "eval_sec": 600,
                "silence_sec": 600,
            },
            "paths": {
                "run_dir": str(session_dir / "suite_runs"),
                "tool_cache": str(cache),
                "tool_manifest_sha256": manifest_sha256,
            },
        }
    return {
        "schema": "inference-suite-config/1",
        "server": {
            "base": {"path": str(session_dir / "base_launch.json"), "digest": digest},
            "model_path": campaign.model,
            "served_model_name": campaign.model_name,
            "host": "127.0.0.1",
            "port": port,
            "gpus": list(range(launch.tp)),
            "framework_python": sys.executable,
            "env": {"inherit": []},
        },
        "workload": {"kind": "fixed"},
        "fixed": {
            "concurrency": campaign.conc,
            "isl": campaign.isl,
            "osl": campaign.osl,
            "random_range_ratio": 1.0,
            "num_prompts": prompts(campaign.conc, campaign.isl, campaign.osl),
            "num_warmups": min(campaign.conc, 8),
            "seed": 0,
            "warmup_seed": 1,
            "tokenizer_mode": "auto",
            "trust_remote_code": "--trust-remote-code" in split_words(launch.flags),
        },
        "profile": {"enabled": False},
        "eval": {
            "enabled": False,
            "num_fewshot": 5,
            "concurrency": campaign.conc,
            "probe": {"enabled": False, "min_samples": 128, "length_ratio": 0.75},
        },
        "telemetry": {"gpu": {"enabled": True, "interval_sec": 1.0}, "kv": {"enabled": False}},
        "lifecycle": {"mode": "external", "pid_dir": None},
        "deadlines": {"boot_sec": 600, "round_sec": ROUND_SECONDS, "eval_sec": 600, "silence_sec": 600},
        "paths": {
            "run_dir": str(session_dir / "suite_runs"),
            "tool_cache": str(cache),
            "tool_manifest_sha256": manifest_sha256,
        },
    }


def write_round_config(config: Mapping[str, Any], session_dir: Path) -> Path:
    """Write the round's config into the session. It is JSON, which is YAML."""
    path = session_dir / ROUND_CONFIG
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return path


#: Carries the folders this tree's packages are imported from to a run of this file by its path.
IMPORT_PATH = "--import-path"


def component(
    round_config_path: Path, campaign: Campaign | None = None, *, power_keys: Sequence[str] = ()
) -> dict[str, Any]:
    """What the engine's config says of the bench: the command it runs for every measurement, with the engine's
    ``{port}`` and ``{out}`` to fill, and the file and keys it reads the result from. For an AgentX campaign the keys
    are the graded ones, and the engine is told how long a bench may take: a replay is far longer than its default.
    ``power_keys``: the figures of the cards' power the engine also reads, for a campaign with a power budget
    (``hyperloom.power.budget``); a round that does not report one of them is then no measurement."""
    of_agentx = campaign is not None and campaign.workload == agentx.AGENTX
    command = " ".join(
        [shlex.quote(sys.executable), shlex.quote(str(Path(__file__).resolve())),
         IMPORT_PATH, shlex.quote(packages.joined()), "--config",
         shlex.quote(str(round_config_path)), "--port", "{port}", "--out", "{out}"]
    )  # fmt: skip
    keys = (*(agentx.READ_KEYS if of_agentx else READ_KEYS), *power_keys)
    given: dict[str, Any] = {
        "bench_command": command,
        "bench_read": {"file": BENCH_FILE, "keys": {key: key for key in keys}, "require": {"status": "ok"}},
    }
    if of_agentx:
        assert campaign is not None
        given["phase_minutes"] = {"bench": agentx.bench_minutes(campaign.conc, campaign.duration_sec)}
    return given


# -- at each measurement -----------------------------------------------------------------------------------------------


def inherited(environ: Mapping[str, str], *, hub_token: bool = False) -> list[str]:
    """The variables the round's client may see: this process's, without the GPU masks and what names a secret
    (``flags.is_secret``: a gateway's headers and address among them, since a header may repeat the key).
    With ``hub_token`` the hub's token is one of them, for a round that reads from the hub (``from_the_hub``)."""
    passed = _HUB_TOKENS if hub_token else frozenset()
    return sorted(name for name in environ if name not in GPU_MASKS and (name in passed or not is_secret(name)))


def from_the_hub(config: Mapping[str, Any]) -> bool:
    """Whether a round of ``config`` reads from the hub, and so is given the hub's token by name: an AgentX replay
    reads its corpus there, and a model named by its hub id is read there by the client, for its tokenizer, and
    by a server the round starts. An id is a name that is no path: not absolute, not begun with a dot or a
    tilde, and no directory on this machine."""
    server = config.get("server") if isinstance(config.get("server"), Mapping) else {}
    model = str(server.get("model_path") or "")
    an_id = (
        bool(model) and not model.startswith((".", "~")) and not Path(model).is_absolute() and not Path(model).is_dir()
    )
    return (config.get("workload") or {}).get("kind") == agentx.AGENTX or an_id


def run_round(config: Path, run_dir: Path, log: Path, environ: Mapping[str, str]) -> int:
    """Run ``python -m inference_suite run`` from this tree, its output in ``log``; returns its exit code. A round
    that starts its own server finds the server's command beside this Python (``pathenv``)."""
    env = dict(environ)
    env["PYTHONPATH"] = packages.module_path(environ)
    env["PATH"] = pathenv.with_this_python(environ.get("PATH", ""))
    argv = [sys.executable, "-m", "inference_suite", "run", "--config", str(config), "--run-dir", str(run_dir)]
    with log.open("wb") as record:
        return subprocess.run(argv, env=env, stdout=record, stderr=subprocess.STDOUT, check=False).returncode


def _positive(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def result(report: Mapping[str, Any] | None, exit_code: int, cards: int) -> dict[str, Any]:
    """What a round measured, under the names the engine's pack reads. ``status`` is ``ok`` only for a completed
    round that answered every request; any other word says why not, and then no figure is given."""
    report = report or {}
    fixed = report.get("fixed") if isinstance(report.get("fixed"), dict) else {}
    total, tpot_p90 = _positive(fixed.get("output_throughput")), _positive(fixed.get("tpot_p90_ms"))
    why = None
    if not report:
        why = f"the round left no report (inference_suite exited {exit_code})"
    elif exit_code != 0 or report.get("run_status") != "completed":
        detail = ": ".join(str(report[key]) for key in ("failed_step", "failure_detail") if report.get(key))
        why = f"the round ended {report.get('run_status')!r} (exit {exit_code})" + (f": {detail}" if detail else "")
    elif fixed.get("completed_requests") != fixed.get("requested_requests"):
        why = f"{fixed.get('completed_requests')} of {fixed.get('requested_requests')} requests were answered"
    elif total is None or tpot_p90 is None:
        why = "the report has no output throughput, or no 90th-percentile time for each token"
    if why is not None:
        return {"status": f"failed: {why}", "source": "inference_suite"}
    tpot_p50 = _positive(fixed.get("tpot_p50_ms"))
    return {
        "status": "ok",
        "source": "inference_suite",
        "output_throughput": total / cards,
        "output_throughput_total": total,
        "p90_interactivity": 1000.0 / tpot_p90,
        **({"p50_interactivity": 1000.0 / tpot_p50} if tpot_p50 else {}),
        "num_gpus": cards,
        **{key: fixed[key] for key in _COPIED if fixed.get(key) is not None},
    }


def measure(config_path: Path, port: int, out: Path, environ: Mapping[str, str]) -> dict[str, Any]:
    """One measurement: the session's round config with this port and this environment, run into ``out``, and its
    result written to ``out/bench.json``. The round records its cards' power where this host can be sampled
    (``watts.unavailable``: it is asked here, at each measurement, since a session may be carried to another
    host), and a measured round's ``bench.json`` holds the watts, or why it has none."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["server"]["port"] = port
    of_agentx = config.get("workload", {}).get("kind") == agentx.AGENTX
    config["server"]["env"] = {"inherit": inherited(environ, hub_token=from_the_hub(config))}
    unsampled = watts.unavailable()
    config["telemetry"] = watts.telemetry(config.get("telemetry"), unsampled)
    out.mkdir(parents=True, exist_ok=True)
    this_round = out / "round_config.yaml"
    this_round.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    exit_code = run_round(this_round, out / ROUND_DIR, out / "suite.log", environ)
    try:
        report = json.loads((out / ROUND_DIR / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = None
    measure_ = agentx.result if of_agentx else result
    measured = measure_(report if isinstance(report, dict) else None, exit_code, len(config["server"]["gpus"]))
    if measured.get("status") == "ok":
        # A round whose power could not be measured is still a measurement: it says so, and has no watts.
        measured.update(watts.figures(report if isinstance(report, dict) else None, unsampled))
    (out / BENCH_FILE).write_text(json.dumps(measured, indent=2) + "\n", encoding="utf-8")
    return measured


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="hyperloom-bench", description="Measure one round of inference_suite against a running server."
    )
    parser.add_argument("--config", required=True, type=Path, help="The session's round config")
    parser.add_argument("--port", required=True, type=int, help="The port the server listens on")
    parser.add_argument(
        "--out", required=True, type=Path, help="Where this measurement goes; bench.json is written there"
    )
    parser.add_argument(
        IMPORT_PATH, help="The folders this tree's packages are imported from, for a run of this file by its path"
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    measured = measure(args.config, args.port, args.out, os.environ)
    print(f"[hyperloom bench] {json.dumps(measured)}", flush=True)
    return 0 if measured["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
