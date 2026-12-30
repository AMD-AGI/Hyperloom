# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Accuracy-changing knobs are gated on accuracy.

A throughput gate cannot see accuracy: an FP8 MoE combine was merged on its
throughput and then failed GSM8K far below its golden score, and a decode-only
MTP setting cut GSM8K sharply with no error and no slowdown. The packs'
per-iteration correctness check is a floor for a broken model (for one pack,
400 questions, pass at 0.92), not a comparison with the baseline.

So, when the pack turns ``policy.accuracy_gate`` on and the iteration's change
moves a knob that changes numerics (knobs.json) or the agent writes
``NUMERICS: yes`` for a code change, the harness runs the pack's correctness
script again on the full GSM8K set and the gate compares its score with the
baseline's full-set score (the config's ``baseline_record``,
``correctness_full.score``, as the campaign's baseline launcher stores
it) minus ``policy.accuracy_tolerance``. Without a golden score it compares
with the pack's ``GSM8K_MIN`` and says so.

Under a host there is no baseline record, and the host's own eval of the root
reads on another scale (MB's eval and a pack's read one small model at clearly
different scores), so it cannot stand in. So in component mode, before iteration 1,
the driver serves the root as initialized and runs the full set once
(``measure_root``), into ``<session>/baseline_accuracy.json``; the gate then
holds a numerics change to that score less the tolerance, on the same eval.
When the root could not be measured, ``GSM8K_MIN`` stays the floor.

In component mode every KEEP is held to the full set, not only a numerics one:
a host imports what Arbor keeps, and a change the agent did not call numerics
can still break the served model (under MB, a kept decode GEMM, its switch
turned on, scored nothing on GSM8K). The gate decides first without the
eval, and only an arm it would keep pays for the set. Turning on a switch that
an earlier KEEP landed off (arbor/measure/switches.py) calls for it in every
mode.

All of it applies to a GSM8K workload only (``gsm8k_workload``): the pack's
accuracy gate is on, which the packs whose correctness script runs GSM8K set
(the config's ``policy`` may turn it off), and the launch serves the model's
own text. An AgentX launch simulates speculative acceptance
(``SGLANG_SIMULATE_ACC_*``, vLLM's ``rejection_sample_method: synthetic``), so
the text it returns is not the model's and GSM8K would score the simulation;
its accuracy is the host's request error rate and the pack's acceptance check.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from arbor.measure import knobs

FULL_GSM8K = 1319
# The pack's eval settings: its size, its floor, how many prompts go in one request (for a
# server that refuses a list), and the interpreter that has lm_eval. Passed to every correctness run from the
# campaign config (arbor/execute/bench.py), and no part of the server's launch (arbor/base_launch.py).
EVAL_KEYS = ("GSM8K_LIMIT", "GSM8K_MIN", "GSM8K_BATCH", "LM_EVAL_PYTHON")
# The root's full set, as this session measured it (measure_root), and the sources golden() names.
ROOT_FILE = "baseline_accuracy.json"
_MINUTE_S = 60
BASELINE_SOURCE = "the baseline's full GSM8K (baseline_record)"
ROOT_SOURCE = "the root's full GSM8K, measured by this session"
FLOOR_SOURCE = "GSM8K_MIN: no golden score on record"
#: A session whose root was never measured (it began where no KEEP is held to the full set, and was taken over
#: where every KEEP is): the tree it keeps, measured once at that start. It already holds what the session kept.
KEPT_SOURCE = "the kept tree's full GSM8K, measured when the session was taken over (its root never was)"
# What measuring the root needs before the deadline: one server boot and the full set (a small
# model on one GPU takes minutes for each). A run with less left keeps the floor.
ROOT_NEED_S = 30 * _MINUTE_S
# The full set's result beside its output (measure), which a KEEP's snapshot carries.
ACCURACY_FILE = "accuracy.json"
# The phase a host is told while the set runs, and the verdict when it gave no score to compare.
_PHASE, NOT_RUN = "correctness", "not_run"
# What the gate names when component mode holds a KEEP to the full set, whatever it changed.
EVERY_KEEP = "a KEEP in component mode"
# A launch whose speculative acceptance is simulated: SGLang's variables, vLLM's speculative config.
SIMULATED_ACCEPTANCE_ENV = "SGLANG_SIMULATE_ACC_"
SYNTHETIC_REJECTION = re.compile(r"""rejection_sample_method["']?\s*[:=]\s*["']?synthetic""")


def declares_numerics(output: str) -> bool:
    """A ``NUMERICS: yes`` line, decorated or not."""
    return any(
        re.match(r"[*_`>#\-\s]*NUMERICS\s*[*_]*\s*:[\s*_`]*yes\b", line, re.IGNORECASE)
        for line in (output or "").splitlines()
    )


def trigger(changes: dict, output: str, switched_on: list[str] | tuple = ()) -> list[str]:
    """What calls for the gate: the numerics knobs the change moved, ``NUMERICS``, and the
    switches an earlier KEEP landed off that the change turns on (``switches.turned_on``)."""
    numerics = knobs.numerics()
    by = sorted(name for name in changes if name in numerics)
    by += [f"switch {name} on" for name in sorted(switched_on) if name not in by]
    return by + (["NUMERICS"] if declares_numerics(output) else [])


def simulated_acceptance(env: dict | None, flags: str | None) -> str:
    """The setting that makes the launch's speculative acceptance synthetic; "" when none does."""
    for name, value in (env or {}).items():
        if str(name).startswith(SIMULATED_ACCEPTANCE_ENV) and str(value).strip():
            return str(name)
    if SYNTHETIC_REJECTION.search(flags or ""):
        return "rejection_sample_method: synthetic"
    return ""


def gsm8k_workload(config: dict, policy) -> tuple[bool, str]:
    """Is the campaign's workload one GSM8K judges; why not when it is not. Read from the launch
    the campaign was given (the config's ``server_env`` and ``server_flags``), never from what an
    arm changed: an arm cannot take its change out of the gate."""
    if not getattr(policy, "accuracy_gate", False):
        return False, "the accuracy gate is off: the pack's correctness check is not GSM8K"
    simulated = simulated_acceptance(config.get("server_env"), str(config.get("server_flags") or ""))
    if simulated:
        return False, (
            f"the launch simulates speculative acceptance ({simulated}), so GSM8K would "
            f"score the simulation, not the model (an AgentX recipe)"
        )
    return True, ""


def every_keep(config: dict, policy) -> bool:
    """Is every KEEP held to the full set: under a host, on a GSM8K workload, unless the config's ``keep_checks``
    turns it off (``component.keep_checks``)."""
    from arbor import component

    return component.keep_checks(config)["accuracy"] and gsm8k_workload(config, policy)[0]


def _number(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def root_record(config: dict) -> dict | None:
    """``<session>/baseline_accuracy.json``, the root's full set as this session measured it; None without one."""
    root = config.get("session_root")
    if not root:
        return None
    try:
        rec = json.loads((Path(root) / ROOT_FILE).read_text())
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def golden(config: dict) -> tuple[float | None, str]:
    """The score to hold the arm to, and where it came from: the baseline record's full set,
    else the root's as this session measured it, else the pack's ``GSM8K_MIN``."""
    rec = config.get("baseline_record")
    if isinstance(rec, str) and rec:
        try:
            rec = json.loads(Path(rec).read_text())
        except (OSError, ValueError):
            rec = None
    full = rec.get("correctness_full") if isinstance(rec, dict) else None
    score = _number(full.get("score") if isinstance(full, dict) else None)
    if score is not None:
        return score, BASELINE_SOURCE
    measured = root_record(config) or {}
    root = _number(measured.get("score"))
    if root is not None:
        return root, KEPT_SOURCE if measured.get("source") == KEPT_SOURCE else ROOT_SOURCE
    try:
        return float((config.get("server_env") or {})["GSM8K_MIN"]), FLOOR_SOURCE
    except (KeyError, TypeError, ValueError):
        return None, "no golden score and no GSM8K_MIN"


def root_skip(config: dict, policy, iteration: int, left: float | None, kept: bool = False) -> str:
    """Why the root's full set is not measured now; "" when it is to be: the workload is a GSM8K
    one (``gsm8k_workload``), this is not a dossier pass, nothing measured it already, no iteration has moved the workspace off the
    root, and the deadline leaves ``ROOT_NEED_S``. ``left``: the seconds to the deadline, None when there is none.
    ``kept``: what would be measured is the tree the session keeps, not its root (``takes_kept_reference``), so
    iterations having run is no reason against it."""
    from arbor import component

    gsm8k, why = gsm8k_workload(config, policy)
    if not gsm8k:
        return why
    if component.stops_at_map(config):
        return "a dossier pass measures nothing"
    if root_record(config) is not None:
        return f"measured already ({ROOT_FILE})"
    if golden(config)[1] == BASELINE_SOURCE:
        return "the baseline record holds the full set's score"
    if iteration > 0 and not kept:
        return "an iteration has run, so the workspace is no longer the root"
    if left is not None and left < ROOT_NEED_S + component.DEADLINE_MARGIN_S:
        return (
            f"{max(0.0, left) / _MINUTE_S:.0f} min left before the deadline, under the "
            f"{ROOT_NEED_S // _MINUTE_S} min it needs"
        )
    return ""


def takes_kept_reference(config: dict, policy, iteration: int) -> bool:
    """Whether this session gets its reference from the tree it keeps: every KEEP is held to the full set here
    (``every_keep``), the campaign owns its KEEPs, iterations have run, and there is no golden score of any kind,
    measured or tried. That is a session begun standalone, where no KEEP is held to the full set and no root is
    measured, and continued under a host that only drives it. Without a reference its KEEPs are held to the pack's
    ``GSM8K_MIN`` alone, which catches a kept change that scores nothing and not a slow slide above the floor.
    A host that gates every KEEP measures the root at its first start, and is left as it was."""
    from arbor import component

    return (
        iteration > 0
        and every_keep(config, policy)
        and not component.host_gates(config)
        and root_record(config) is None
        and golden(config)[1] not in (BASELINE_SOURCE, ROOT_SOURCE, KEPT_SOURCE)
    )


@dataclass(frozen=True)
class Server:
    """How a check's own server is started, waited for and stopped: the harness's own server helpers
    (arbor/policy/claude_loop/). In component mode they start and stop only the server Arbor launched, by its
    PID file, and set no GPU masks."""

    start: Callable[[dict], int]
    healthy: Callable[[dict, int], bool]
    stop: Callable[[dict], None]


def measure_root(
    config: dict,
    server: Server,
    *,
    run: Callable | None = None,
    clock: Callable[[], float] = time.time,
    kept: dict | None = None,
) -> dict:
    """Serve the workspace as initialized (the root), run the pack's correctness script on the
    full set, stop the server, and record ``<session>/baseline_accuracy.json``: ``{score, n,
    commit, ts, seconds, source}``, or a null score and ``error`` when it could not be measured,
    so a resumed session does not try again and the gate keeps ``GSM8K_MIN``. With ``kept`` the workspace is
    the tree the session keeps, and the record says so (``KEPT_SOURCE``, the kept commit, the iteration).

    ``server`` is how the harness starts, waits for and stops it (:class:`Server`). Each phase keeps its cap and
    the deadline."""
    from arbor import component
    from arbor.execute.bench import run_correctness

    session = Path(config["session_root"])
    began = clock()
    record = {"score": None, "n": FULL_GSM8K, "commit": component.block(config).get("root", ""), "source": ROOT_SOURCE}
    if kept is not None:
        # The tree the session keeps, not its root (``takes_kept_reference``): ``{commit, iteration}``.
        record.update(commit=str(kept.get("commit") or ""), source=KEPT_SOURCE, iteration=kept.get("iteration"))
    try:
        error = _serve_and_measure(config, session / "root_accuracy", server, run or run_correctness, record)
    finally:
        server.stop(config)
    record.update(ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), seconds=round(clock() - began, 1))
    if error:
        record["error"] = error
    tmp = session / f".{ROOT_FILE}.tmp"
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.replace(session / ROOT_FILE)
    return record


def _serve_and_measure(config: dict, out_dir: Path, server: Server, run, record: dict) -> str | None:
    """Fill ``record["score"]``; the reason it could not, else None."""
    from arbor import component
    from arbor.execute.bench import correctness_seconds

    boot = component.phase_seconds(config, "server")
    if boot is not None and boot <= 0:
        return "no time is left to start a server"
    wait = int(boot if boot is not None else component.server_boot_s(config))
    component.phase("server", wait)
    if not server.start(config):
        return "the server did not start"
    if not server.healthy(config, wait):
        return "the server did not become healthy"
    cap = component.phase_seconds(config, _PHASE)
    if cap is not None and cap <= 0:
        return "no time is left for the full set"
    component.phase(_PHASE, correctness_seconds(config, cap))
    result = run(config, out_dir, extra_env={"GSM8K_LIMIT": str(FULL_GSM8K)}, cap=cap)
    if result.get("capped"):
        return f"the full set timed out after {result['capped']} s (its cap or the deadline)"
    try:
        raw = json.loads((out_dir / "correctness_output.json").read_text())
    except (OSError, ValueError):
        raw = {}
    score = _number(raw.get("score") if isinstance(raw, dict) else None)
    if score is None or (result.get("error") and not score):
        return result.get("error") or "the correctness script wrote no score"
    record["score"] = score
    return None


@dataclass(frozen=True)
class How:
    """How the full set is run for a check: where it writes (``out_dir``; ``iter_dir/accuracy/`` when None), what
    runs it (``run``) and its time (``cap``). ``run`` and ``cap`` are ``measure_root``'s."""

    out_dir: Path | str | None = None
    run: Callable | None = None
    cap: float | None = None


#: The full set as an iteration's own check runs it: into its own folder, by the pack's script, with no cap.
DEFAULT_HOW = How()


def measure(config: dict, iter_dir, by: list[str], tolerance: float, how: How = DEFAULT_HOW) -> dict:
    """Run the full set against the live server, as ``how`` says, and return the gate's input, which is also
    written beside its output as ``ACCURACY_FILE`` for the KEEP's snapshot (arbor/component.py)."""
    from arbor import component
    from arbor.execute.bench import correctness_seconds, run_correctness

    out_dir, run, cap = how.out_dir, how.run, how.cap
    out_dir = Path(out_dir) if out_dir is not None else Path(iter_dir) / "accuracy"
    component.phase(_PHASE, correctness_seconds(config, cap))  # the heartbeat's: the full set's own bound
    result = (run or run_correctness)(
        config, out_dir, extra_env={"GSM8K_LIMIT": str(FULL_GSM8K)}, **({"cap": cap} if cap is not None else {})
    )
    if result.get("capped"):
        result = {**result, "error": f"the full set timed out after {result['capped']} s"}
    try:
        raw = json.loads((out_dir / "correctness_output.json").read_text())
    except (OSError, ValueError):
        raw = {}
    gold, source = golden(config)
    acc = {
        "triggered": True,
        "by": by,
        "score": raw.get("score") if isinstance(raw, dict) else None,
        "measurable": isinstance(raw, dict) and "score" in raw,
        "error": result.get("error"),
        "golden": gold,
        "source": source,
        # The tolerance is a margin under a measured score, the baseline's or the root's; a pack
        # floor is one already.
        "tolerance": 0.0 if source == FLOOR_SOURCE else tolerance,
    }
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / ACCURACY_FILE).write_text(json.dumps(acc, indent=1, default=str) + "\n")
    except OSError:
        pass  # the record is bookkeeping; the gate reads the return value
    return acc


def reading(acc: dict) -> tuple[str, str]:
    """``measure``'s result as the gate reads it: ("pass" | "fail" | "not_run", why). A score
    under the golden one less the tolerance fails; an eval with no score, or nothing to compare
    it with, measured nothing."""
    score, gold = acc.get("score"), acc.get("golden")
    if acc.get("error") and not score:
        return NOT_RUN, f"the eval did not run ({acc['error']})"
    if not acc.get("measurable", True) or _number(score) is None:
        return NOT_RUN, "the correctness output has no score"
    if gold is None:
        return NOT_RUN, f"{acc.get('source', 'no golden score')} to compare {score} with"
    tol = float(acc.get("tolerance") or 0.0)
    if score < gold - tol:
        return "fail", f"{score} < {gold} − {tol} ({acc.get('source', '')})"
    return "pass", f"{score} against {gold} − {tol} ({acc.get('source', '')})"


def brief(acc: dict | None) -> dict | None:
    """The row's record."""
    if not acc:
        return None
    return {k: acc.get(k) for k in ("by", "score", "golden", "tolerance", "source")}
