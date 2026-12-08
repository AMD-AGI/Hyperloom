# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""InferaSim's calibration of the session's served stack, from the roofline profile PRELUDE already takes.

Off unless ``HYPERLOOM_INFERASIM_CALIBRATE=1``. Once the baseline's roofline profile lands, this runs Infera's
``python -m infera.projection.calibration hyperloom`` on that round's trace, server log and launch against the
unprofiled baseline round's measurement (CPU only, about a minute). The calibration fits each area of the decode step
to its measured time, the step gaps, and a prefill scale to the measured TTFT, then checks the simulated throughput
against the measured one. Only a calibration that passes that check (``trusted``) is used:

* the explore projection runs in simulate mode with it (``--kernel-calibration``) instead of a single-point anchor, and
  counts as calibrated for the projection's margin;
* its ranked techniques and the room left in each area become research hints, which reach every specialist's prompt.

Its files are under ``<session>/inferasim_calibration/``: ``preflight.md`` (the page), ``preflight.json`` (the
report), ``calibration.json`` (the fitted calibration) and ``calibrate.log``.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .inferasim_bridge import ENV_ROOT, inferasim_deps, resolve_preset

log = logging.getLogger(__name__)

ENV_CALIBRATE = "HYPERLOOM_INFERASIM_CALIBRATE"
#: The model's key in Infera's calibration registry (``infera/projection/calibration/registry.yaml``). Unset, the
#: calibration generates the model's entry from its InferaSim preset and the launch's framework.
ENV_CALIBRATION_MODEL = "HYPERLOOM_INFERASIM_CALIBRATION_MODEL"
#: The interpreter with Infera's projection dependencies; Hyperloom's own when unset.
ENV_CALIBRATION_PYTHON = "HYPERLOOM_INFERASIM_CALIBRATION_PYTHON"
ENV_CALIBRATION_TIMEOUT = "HYPERLOOM_INFERASIM_CALIBRATION_TIMEOUT_SEC"
DEFAULT_TIMEOUT_SEC = 1800
DIRNAME = "inferasim_calibration"
#: A technique expected to give less than this is not worth a hint.
MIN_HINT_GAIN_PCT = 1.0
MAX_HINTS = 6
HINT_SOURCE = "inferasim-calibration (inferasim_calibration/preflight.json)"


def enabled() -> bool:
    return str(os.environ.get(ENV_CALIBRATE) or "").strip().lower() in {"1", "true", "yes", "on"}


def calibration_dir(session_dir: Path) -> Path:
    return Path(session_dir) / DIRNAME


def trusted_calibration(session_dir: Path | None = None) -> str | None:
    """The fitted calibration of the session's stack, or ``None`` when there is none that passed its check."""
    if session_dir is None:
        from hyperloom.inference_optimizer.session.session_binding import bound_session_or_none

        session_dir = bound_session_or_none()
    if session_dir is None:
        return None
    d = calibration_dir(session_dir)
    try:
        report = json.loads((d / "preflight.json").read_text())
    except (OSError, ValueError):
        return None
    path = d / "calibration.json"
    return str(path) if report.get("trusted") and path.is_file() else None


def _baseline_report(session_dir: Path) -> Path | None:
    reports = sorted(
        Path(session_dir).glob("runs/baseline/*/measure_round/suite_run_0/report.json"), key=lambda p: p.stat().st_mtime
    )
    return reports[-1] if reports else None


def _trace(workspace: Path) -> Path | None:
    traces = sorted((workspace / "profile" / "torch_trace").glob("*.trace.json.gz"))
    rank0 = [t for t in traces if "TP-0" in t.name]
    return (rank0 or traces or [None])[0]


def _inputs(session_dir: Path, workspace: Path) -> dict[str, Path] | str:
    found = {
        "baseline_report": _baseline_report(session_dir),
        "launch": workspace / "launch.json",
        "trace": _trace(workspace),
        "server_log": workspace / "server.log",
    }
    missing = [k for k, v in found.items() if v is None or not Path(v).is_file()]
    return f"missing {', '.join(missing)}" if missing else found  # type: ignore[return-value]


def _model_args(launch: Path) -> list[str] | str:
    """How the calibration names the model: the registry key when one is set, else the preset and the engine."""
    model = os.environ.get(ENV_CALIBRATION_MODEL)
    if model:
        return ["--model", model]
    try:
        base = json.loads(launch.read_text()).get("base") or {}
    except (OSError, ValueError) as exc:
        return f"launch.json unreadable: {exc}"
    named = base.get("model") or {}
    preset = resolve_preset(str(named.get("path") or named.get("id") or ""))
    engine = str(base.get("framework") or "")
    if not preset or not engine:
        where = engine or "an unknown framework"
        return f"no InferaSim preset for {named.get('id')!r} on {where}; set {ENV_CALIBRATION_MODEL}"
    return ["--preset", preset, "--engine", engine]


def _hints(report: dict[str, Any]) -> list[dict[str, Any]]:
    """The calibration's findings as research hints: the room by area, then the best techniques."""
    hints: list[dict[str, Any]] = []
    areas = sorted((report.get("room") or {}).get("areas") or [], key=lambda a: -(a.get("room_ms") or 0))
    if areas:
        parts = [
            f"{a['label']} {a['measured_ms']:.2f} ms (floor {a.get('floor_ms') or 0:.2f})" for a in areas[:4]
        ]
        hints.append(
            {
                "what": "Where the decode step's time goes, measured against its physical floor: " + "; ".join(parts),
                "expected_impact": f"ceiling {((report.get('ceiling') or {}).get('tput_per_gpu') or 0):,.0f} tok/s/GPU",
                "accuracy_risk": "none (a measurement)",
                "source": HINT_SOURCE,
                "domain_tags": ["roofline", "inferasim"],
            }
        )
    for t in report.get("techniques") or []:
        if len(hints) >= MAX_HINTS:
            break
        if (t.get("expected_gain_pct") or 0) < MIN_HINT_GAIN_PCT:
            continue
        ceiling = f", ceiling +{t['ceiling_gain_pct']:.1f}%" if t.get("ceiling_gain_pct") is not None else ""
        hints.append(
            {
                "what": f"{t.get('title') or t['id']} (check: {t.get('check') or 'n/a'})",
                "expected_impact": f"+{t['expected_gain_pct']:.1f}% expected ({t.get('simulated_gain_pct', 0):+.1f}% "
                f"simulated x reach {t.get('reach', 0):.2f}{ceiling})",
                "accuracy_risk": "unknown",
                "source": HINT_SOURCE,
                "domain_tags": [str(t.get("area") or "technique"), "inferasim"],
            }
        )
    return hints


def run_after_roofline(session_dir: Path, workspace: Path | None, precision: str) -> dict[str, Any] | None:
    """Calibrate InferaSim to the profile just taken; ``None`` when calibration is off."""
    if not enabled():
        return None
    root = os.environ.get(ENV_ROOT)
    if not root or workspace is None:
        why = f"needs {ENV_ROOT} and a profile workspace"
        log.warning("inferasim calibration: skipped, %s", why)
        return {"status": "skipped", "why": why}
    inputs = _inputs(session_dir, Path(workspace))
    if isinstance(inputs, str):
        log.warning("inferasim calibration: skipped, %s", inputs)
        return {"status": "skipped", "why": inputs}
    model = _model_args(inputs["launch"])
    if isinstance(model, str):
        log.warning("inferasim calibration: skipped, %s", model)
        return {"status": "skipped", "why": model}
    out = calibration_dir(session_dir)
    out.mkdir(parents=True, exist_ok=True)
    python = os.environ.get(ENV_CALIBRATION_PYTHON) or sys.executable
    cmd = [python, "-m", "infera.projection.calibration", "hyperloom",
           "--baseline-report", str(inputs["baseline_report"]), "--launch", str(inputs["launch"]),
           "--trace", str(inputs["trace"]), "--server-log", str(inputs["server_log"]),
           *model, "--out", str(out)]
    if precision:
        cmd += ["--precision", precision]
    path = (root, inferasim_deps(root), os.environ.get("PYTHONPATH"))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in path if p)}
    timeout = int(os.environ.get(ENV_CALIBRATION_TIMEOUT) or DEFAULT_TIMEOUT_SEC)
    try:
        with open(out / "calibrate.log", "wb") as fh:
            done = subprocess.run(cmd, cwd=root, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout,
                                  check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("inferasim calibration: did not finish (%s)", exc)
        return {"status": "failed", "why": str(exc)}
    try:
        report = json.loads((out / "preflight.json").read_text())
    except (OSError, ValueError):
        log.warning("inferasim calibration: exited %s with no report; see %s", done.returncode, out / "calibrate.log")
        return {"status": "failed", "why": f"exit {done.returncode}, no preflight.json"}
    check = next((c for c in report.get("checks") or [] if str(c.get("check", "")).startswith("simulated vs measured")),
                 {})
    summary = {"status": "trusted" if report.get("trusted") else "untrusted", "dir": str(out),
               "error_pct": check.get("error_pct"), "simulated": check.get("simulated"),
               "measured": check.get("measured")}
    log.info("inferasim calibration: %s (simulated %s against measured %s, %s%%)", summary["status"],
             summary["simulated"], summary["measured"], summary["error_pct"])
    if report.get("trusted"):
        from hyperloom.inference_optimizer.baseline_comparison import research_hints

        added, _ = research_hints.append_hints(Path(session_dir), _hints(report))
        summary["hints_added"] = added
    return summary
