# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Real ``profile`` ActionRunner — a benchmark round with the torch profiler on."""

from __future__ import annotations

import gzip
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hyperloom.trace_analysis import is_capture_fragment
from hyperloom_common.io import atomic_write_json, safe_size
from hyperloom.common.profile_args import sanitize_profile_server_args as _sanitize_profile_server_args
from hyperloom_common.timeutil import now_iso
from hyperloom.rounds.shipped_configs import shipped_config
from hyperloom.frameworks.framework_registry import session_framework
from hyperloom.rounds.benchmark_result import round_succeeded
from hyperloom.rounds.profile_setup import profile_writes_graph_captures
from inference_suite.contracts import RunLayout
from inference_suite.contracts.layout import CAPTURE_TRACE_DIRS
from .baseline import BenchmarkRunExecutor


log = logging.getLogger(__name__)

# Leading bytes of a trace to sample for sentinel substrings.
_TRACE_INSPECT_BYTES = 2_000_000

# Cap for the confirmation streaming scan used when the leading-window sample finds zero of a sentinel.
_TRACE_CONFIRM_BYTES = 64_000_000

# Min fraction of ``cpu_op`` events carrying ``Input Dims`` for a healthy ``capture_traces/`` file (Deval ref 99.97%;
# gated low to avoid false-positives).
_INPUT_DIMS_FRACTION_FLOOR = 0.90

# Kineto puts the annotation category in ``cat`` and the label the framework wrote in ``name``, so a marker keyed on
# ``"name": "user_annotation"`` looks for a label no producer emits.
_USER_ANNOTATION_MARKER = '"user_annotation"'


def _trace_contains(path: Path, substring: str) -> bool:
    """Stream-decompress ``path`` for ``substring``, reading at most :data:`_TRACE_CONFIRM_BYTES`."""
    read = 0
    carry = ""
    chunk_size = 4_000_000
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            while read < _TRACE_CONFIRM_BYTES:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                read += len(chunk)
                if substring in (carry + chunk):
                    return True
                # Carry tail to catch a sentinel split across the chunk boundary.
                carry = chunk[-(len(substring)) :]
    except (OSError, EOFError, UnicodeDecodeError) as e:
        log.debug("_trace_contains: cannot stream %s: %s", path, e)
        return False
    return False


def _sample_trace_text(path: Path) -> str | None:
    """Read up to ``_TRACE_INSPECT_BYTES`` of decompressed text from a gzipped trace."""
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read(_TRACE_INSPECT_BYTES)
    except (OSError, EOFError, UnicodeDecodeError) as e:
        # Best-effort: a malformed sample must not fail the profile path.
        log.debug(
            "_validate_trace_structure: cannot sample %s: %s",
            path,
            e,
        )
        return None


# Structured verdict ids for the post-profile trace validation.
CHECK_CAPTURE_TRACES_PRESENT = "capture_traces_present"
CHECK_CAPTURE_INPUT_DIMS = "capture_input_dims"
CHECK_STEP_ANNOTATIONS = "step_annotations"
CHECK_TRACE_HAS_OPS = "trace_has_ops"
CHECK_GRAPH_LAUNCH_COVERAGE = "graph_launch_coverage"
CHECK_RANK_SHAPE = "rank_shape"


def _check_row(
    check_id: str,
    *,
    status: str,
    skip_reason: str | None = None,
    **detail: Any,
) -> dict[str, Any]:
    """Build one structured check row."""
    return {"check_id": check_id, "status": status, "skip_reason": skip_reason, "detail": detail}


def _probe_check_rows(certificate: dict[str, Any]) -> list[dict[str, Any]]:
    """Express the probe's measurements in the shared check vocabulary."""
    inventory = certificate.get("trace_dir_level") or {}
    thresholds = (certificate.get("verdict") or {}).get("thresholds_effective") or {}
    ranks = [row for row in (certificate.get("rank_level") or []) if isinstance(row, dict)]
    rows: list[dict[str, Any]] = []

    for rank in ranks:
        density = rank.get("density") or {}
        measured = {
            "rank": rank.get("rank"),
            "graph_mode": density.get("graph_mode"),
            "graph_launch_count": density.get("graph_launch_count"),
            "graph_launches_with_kernels": density.get("graph_launches_with_kernels"),
            "graph_launch_coverage": density.get("graph_launch_coverage"),
            "coverage_max": thresholds.get("graph_launch_coverage_max"),
        }
        under_recorded = density.get("graph_under_recorded")
        if under_recorded is None:
            # Nothing was measured, which is not the same as measured and fine.
            rows.append(
                _check_row(
                    CHECK_GRAPH_LAUNCH_COVERAGE,
                    status="skipped",
                    skip_reason="the probe reached no coverage measurement for this rank",
                    **measured,
                )
            )
        elif not density.get("graph_mode"):
            # An eager capture has no graph launches, so the coverage denominator is zero.
            rows.append(
                _check_row(
                    CHECK_GRAPH_LAUNCH_COVERAGE,
                    status="skipped",
                    skip_reason="capture recorded no CUDA graph launches",
                    **measured,
                )
            )
        else:
            rows.append(
                _check_row(
                    CHECK_GRAPH_LAUNCH_COVERAGE,
                    status="failed" if under_recorded else "passed",
                    **measured,
                )
            )

    rank_count = inventory.get("rank_count")
    certified = [rank.get("rank") for rank in ranks]
    shape = {
        "rank_count": rank_count,
        "certified_rank_count": len(ranks),
        "certified_ranks": certified,
    }
    if isinstance(rank_count, int) and rank_count > len(ranks):
        # The probe certifies the file the analysis reads, so on a tensor-parallel capture the other ranks
        # are unmeasured rather than measured and equal.
        rows.append(
            _check_row(
                CHECK_RANK_SHAPE,
                status="skipped",
                skip_reason="only the resolved rank was certified; the remaining ranks are unmeasured",
                **shape,
            )
        )
    else:
        rows.append(_check_row(CHECK_RANK_SHAPE, status="passed", **shape))
    return rows


@dataclass(frozen=True)
class _TraceProbe:
    """One self-certification probe over a trace dir: where it ran, and its certificate or why it produced none."""

    trace_dir: Path
    framework: str
    certificate: dict[str, Any] | None = None
    error: str = ""


def _build_trace_validate(
    health: dict[str, Any],
    probe: _TraceProbe,
) -> dict[str, Any]:
    """Assemble the profile-stage trace validation block."""
    checks = [row for row in (health.get("checks") or []) if isinstance(row, dict)]
    certificate = probe.certificate or {}
    if certificate:
        checks = checks + _probe_check_rows(certificate)
        probe_status = "ok"
    else:
        probe_status = "failed" if probe.error else "skipped"
    return {
        "schema_version": certificate.get("schema_version"),
        "probe_version": certificate.get("probe_version"),
        "probe_status": probe_status,
        "probe_error": str(probe.error or ""),
        "checked_at": now_iso(timespec="seconds"),
        "trace_dir": str(probe.trace_dir),
        "framework": str(probe.framework or ""),
        "verdict": certificate.get("verdict") or {},
        "trace_dir_level": certificate.get("trace_dir_level") or {},
        "rank_level": certificate.get("rank_level") or [],
        "checks": checks,
    }


def _write_trace_certificate(trace_dir: Path, validate: dict[str, Any]) -> str:
    """Write the full certificate beside the trace it describes, returning the path (empty when unwritable).

    Deliberately written *outside* ``trace_dir``: trace discovery rglobs that directory for anything ending in a trace
    extension, including a bare ``.json``, so a certificate stored among the traces becomes a candidate itself and can
    outrank a small real trace in the size fallback; a subdirectory would not help, the scan is recursive. The name
    carries ``trace_dir``'s so the ``torch_trace`` and ``capture_traces`` certificates of one workspace do not collide.
    """
    target = trace_dir.parent / f"{trace_dir.name}.selfcert.json"
    try:
        atomic_write_json(target, validate)
    except OSError as exc:
        log.warning("profile_executor: cannot write trace certificate to %s: %s", target, exc)
        return ""
    return str(target)


def _certify_trace_dir(trace_dir: Path, trace_input: Path, framework: str) -> dict[str, Any]:
    """Run the capture-time self-certification probe over the trace the analysis will read."""
    from hyperloom.trace_analysis import trace_selfcert

    return trace_selfcert.certify_trace_dir(
        trace_dir, trace_input, framework=framework or trace_selfcert.read_framework(trace_dir)
    )


# A run_dir keeps the capture sidecars beside its ``torch_trace``.
def _capture_trace_files(trace_dir: Path) -> tuple[Path | None, list[Path]]:
    """The graph-capture folder under ``trace_dir`` (or its parent) and its files.

    The first folder that holds a file wins, so an empty ``capture_traces/`` beside a populated ``graph_capture_profile/``
    does not hide the files; when every folder is empty the first one is returned with no files.
    """
    bases = (trace_dir, trace_dir.parent)
    capture_dirs = [base / name for base in bases for name in CAPTURE_TRACE_DIRS]
    existing = [path for path in capture_dirs if path.is_dir()]
    if not existing:
        return None, []
    for capture in existing:
        files = sorted(p for p in capture.iterdir() if p.is_file())
        if files:
            return capture, files
    return existing[0], []


def _main_trace_and_text(trace_dir: Path) -> tuple[Path | None, str | None]:
    main_traces = sorted(
        (p for p in trace_dir.glob("*.trace.json.gz") if p.is_file()),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if not main_traces:
        return None, None
    return main_traces[0], _sample_trace_text(main_traces[0])


def _check_capture_traces(capture: Path | None, capture_files: list[Path]) -> tuple[dict, str]:
    if capture is None:
        return _check_row(CHECK_CAPTURE_TRACES_PRESENT, status="failed", capture_dir_present=False, file_count=0), (
            "[1] graph-capture subdirectory missing — graph capture "
            "didn't fire. Verify the profiled server ran with SGLang "
            "--enable-profile-cuda-graph."
        )
    row = _check_row(
        CHECK_CAPTURE_TRACES_PRESENT,
        status="passed" if capture_files else "failed",
        capture_dir_present=True,
        capture_dir=str(capture),
        file_count=len(capture_files),
    )
    if capture_files:
        return row, ""
    return row, f"[1] {capture.name}/ exists but is empty — graph capture path fired but produced no files."


def _check_capture_input_dims(capture_files: list[Path]) -> tuple[dict, str]:
    # Sample the heaviest capture file; gate the cpu_op-with-Input-Dims fraction at _INPUT_DIMS_FRACTION_FLOOR.
    if not capture_files:
        return _check_row(CHECK_CAPTURE_INPUT_DIMS, status="skipped", skip_reason="no capture file to sample"), ""
    target = max(capture_files, key=lambda p: p.stat().st_size)
    text = _sample_trace_text(target)
    if text is None:
        return _check_row(
            CHECK_CAPTURE_INPUT_DIMS,
            status="skipped",
            skip_reason="capture file could not be sampled",
            sampled_file=target.name,
        ), ""
    # ``cpu_op`` is the event's category; its ``name`` is the operator (``aten::mm``). Matching on the
    # name key found nothing in any real trace, so this check reported "no cpu_op events" on captures
    # that were fully instrumented, and the advisory below rationalised the miss as an SGLang naming
    # quirk. Verified against a real sglang capture: 0 hits for the name form, 2915 for this one.
    cpu_op_count = text.count('"cat": "cpu_op"')
    input_dims_count = text.count('"Input Dims"')
    if not cpu_op_count:
        # Zero cpu_op leaves no fraction to judge, and on ROCm/SGLang it is an event-naming difference rather
        # than a capture failure -- which is what the advisory says.
        return _check_row(
            CHECK_CAPTURE_INPUT_DIMS,
            status="skipped",
            skip_reason="no literal cpu_op events to measure the Input Dims fraction against",
            sampled_file=target.name,
            cpu_op_count=cpu_op_count,
            input_dims_count=input_dims_count,
            input_dims_fraction=None,
            floor=_INPUT_DIMS_FRACTION_FLOOR,
        ), (
            f"[2] capture file {target.name} has no literal "
            f"'cpu_op' events in the first "
            f"{_TRACE_INSPECT_BYTES // 1_000_000} MB — on ROCm/SGLang "
            "this is often just an event-naming difference; cross-check "
            "the server log before treating it as a capture regression."
        )
    fraction = input_dims_count / cpu_op_count
    row = _check_row(
        CHECK_CAPTURE_INPUT_DIMS,
        status="passed" if fraction >= _INPUT_DIMS_FRACTION_FLOOR else "failed",
        sampled_file=target.name,
        cpu_op_count=cpu_op_count,
        input_dims_count=input_dims_count,
        input_dims_fraction=fraction,
        floor=_INPUT_DIMS_FRACTION_FLOOR,
    )
    if fraction >= _INPUT_DIMS_FRACTION_FLOOR:
        return row, ""
    return row, (
        f"[2] capture file {target.name}: only {100.0 * fraction:.1f}% of "
        f"cpu_op events carry 'Input Dims' (expected ≥ "
        f"{int(_INPUT_DIMS_FRACTION_FLOOR * 100)}%). Shape-"
        "recording may not be on for the capture — verify the "
        "profiler's record_shapes setting reached the server."
    )


def _check_step_annotations(main_trace: Path | None, main_text: str | None, scriptable: bool) -> tuple[dict, str]:
    # ``execute_*`` annotations are InferenceX per-step writes when detailed_annotations is honoured (distinct
    # from check 5).
    if main_trace is None:
        return _check_row(
            CHECK_STEP_ANNOTATIONS, status="skipped", skip_reason="no *.trace.json.gz in the trace dir"
        ), ""
    if main_text is None:
        return _check_row(
            CHECK_STEP_ANNOTATIONS,
            status="skipped",
            skip_reason="main trace could not be sampled",
            sampled_file=main_trace.name,
        ), ""
    user_ann_count = main_text.count(_USER_ANNOTATION_MARKER)
    execute_count = main_text.count('"execute_')
    # ``execute_*`` labels are the real health signal; ``user_annotation`` presence is profiler-version-dependent.
    confirmed_absent = (
        not scriptable
        and execute_count == 0
        and user_ann_count == 0
        and not (_trace_contains(main_trace, '"execute_') or _trace_contains(main_trace, _USER_ANNOTATION_MARKER))
    )
    row = _check_row(
        CHECK_STEP_ANNOTATIONS,
        status="failed" if confirmed_absent else "passed",
        sampled_file=main_trace.name,
        execute_annotation_count=execute_count,
        user_annotation_count=user_ann_count,
        confirmed_absent=confirmed_absent,
    )
    if not confirmed_absent:
        return row, ""
    return row, (
        f"[3] main trace {main_trace.name} has no "
        "execute_* / user_annotation events — InferenceX "
        "per-step annotations didn't fire. Verify "
        "detailed_annotations reached the framework "
        "(PROFILE_EXTRA_BODY consumed; see #210)."
    )


def _check_trace_has_ops(main_trace: Path | None) -> tuple[dict, str]:
    # A metadata-only trace (no ``cpu_op`` / ``kernel`` events) means the profiler active window never recorded
    # real execution; flag it so roofline re-profiles rather than caching an empty snapshot.
    if main_trace is None:
        return _check_row(CHECK_TRACE_HAS_OPS, status="skipped", skip_reason="no *.trace.json.gz in the trace dir"), ""
    has_ops = _trace_contains(main_trace, '"cat": "cpu_op"') or _trace_contains(main_trace, '"cat": "kernel"')
    row = _check_row(
        CHECK_TRACE_HAS_OPS,
        status="passed" if has_ops else "failed",
        sampled_file=main_trace.name,
        has_ops=has_ops,
    )
    if has_ops:
        return row, ""
    return row, (
        f"[4] main trace {main_trace.name} has NO cpu_op / kernel "
        "events — the torch-profiler active window recorded nothing "
        "(metadata-only trace). On xDiT/diffusion this is the "
        "torch.profiler.schedule repeat=0 discard (the active window is "
        "dropped when the schedule restarts after the last active "
        "step). The trace is unusable for roofline; re-profile needed."
    )


def _validate_trace_structure(
    trace_dir: Path,
    framework: str,
) -> dict[str, Any]:
    """Post-profile sanity check on the produced trace structure."""
    # A roofline-composite ctx carries no framework, and an empty name resolves to the serving default — which fires
    # every serving-only check below against a scriptable trace.
    framework = str(framework or session_framework())
    # Scriptable image frameworks (xDiT diffusion) produce a plain torch-profiler trace, so checks 1-3
    # (LLM/serving-specific) would emit spurious warnings; only check 4 (zero_ops) is meaningful and always runs.
    from hyperloom.frameworks import framework_registry as _fw_reg

    scriptable = _fw_reg.is_scriptable(framework)
    capture_files: list[Path] = []
    if scriptable or not profile_writes_graph_captures(framework):
        skip = (
            "scriptable framework writes a plain torch-profiler trace"
            if scriptable
            else f"a {framework} profile writes no graph-capture trace"
        )
        capture_result = (_check_row(CHECK_CAPTURE_TRACES_PRESENT, status="skipped", skip_reason=skip), "")
    else:
        capture, capture_files = _capture_trace_files(trace_dir)
        capture_result = _check_capture_traces(capture, capture_files)
    main_trace, main_text = _main_trace_and_text(trace_dir)

    results = [
        capture_result,
        _check_capture_input_dims(capture_files),
        _check_step_annotations(main_trace, main_text, scriptable),
        _check_trace_has_ops(main_trace),
    ]
    # Structured mirror of ``issues``: same findings, but with the measured values attached so a consumer can
    # compare attempts instead of diffing prose.
    checks = [row for row, _issue in results]
    issues = [issue for _row, issue in results if issue]
    detail = {row["check_id"]: row["detail"] for row in checks}
    if issues:
        for issue in issues:
            log.warning("trace structure check: %s", issue)
        log.warning(
            "trace structure check: %d issue(s) detected — downstream "
            "trace analysis may be degraded. See per-issue messages "
            "above for the actionable check.",
            len(issues),
        )
    return {
        "issues": issues,
        "per_kernel_attribution_degraded": bool(detail[CHECK_STEP_ANNOTATIONS].get("confirmed_absent")),
        "capture_traces_present": bool(capture_files),
        "zero_ops": not detail[CHECK_TRACE_HAS_OPS].get("has_ops", True),
        "checks": checks,
    }


# Fold the composite's base overrides into the caller's profile params.
def _merge_profile_params(params: dict[str, Any]) -> None:
    from hyperloom.launch.server_args import merge_server_args

    merged_args = merge_server_args(
        _sanitize_profile_server_args(str(params.get("base_extra_args") or "").strip()),
        _sanitize_profile_server_args(str(params.get("extra_server_args") or "")),
    )
    if merged_args:
        params["extra_server_args"] = merged_args
    else:
        params.pop("extra_server_args", None)
    merged_envs: dict[str, Any] = {}
    for envs in (params.get("base_extra_envs"), params.get("extra_envs")):
        if isinstance(envs, dict):
            merged_envs.update(envs)
    if merged_envs:
        params["extra_envs"] = merged_envs
    else:
        params.pop("extra_envs", None)
    for base_key, key in (("base_remove_args", "remove_args"), ("base_unset_envs", "unset_envs")):
        raw = params.get(base_key)
        if raw and key not in params:
            params[key] = [raw] if isinstance(raw, str) else list(raw or [])
    if str(params.get("base_args_mode") or "").strip().lower() == "replace":
        params.setdefault("args_mode", "replace")


def _first_trace_dir_with(workspace: Path, finder: Any) -> tuple[Path | None, list[Path]]:
    for trace_dir in _candidate_trace_dirs(workspace):
        if not trace_dir.is_dir():
            continue
        files = finder(trace_dir)
        if files:
            return trace_dir, files
    return None, []


def _record_trace_validation(result: dict[str, Any], trace_dir: Path, main_trace: Path, framework: str) -> None:
    health = _validate_trace_structure(trace_dir, framework)
    result["trace_health"] = health
    certificate: dict[str, Any] = {}
    probe_error = ""
    try:
        certificate = _certify_trace_dir(trace_dir, main_trace, framework)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        probe_error = f"{type(exc).__name__}: {exc}"
        log.debug("profile_executor: trace self-certification failed: %s", probe_error)
    result["trace_validate"] = _build_trace_validate(
        health,
        _TraceProbe(trace_dir, framework, certificate=certificate, error=probe_error),
    )
    result["trace_validate_path"] = _write_trace_certificate(trace_dir, result["trace_validate"])


def _record_missing_traces(result: dict[str, Any], workspace: Path, workspace_str: str) -> None:
    candidates = _candidate_trace_dirs(workspace)
    result["trace_dir"] = None
    result["trace_files"] = []
    result["status"] = "failed"
    result["error_class"] = "no_trace_files"
    probed = ", ".join(str(p) for p in candidates)
    result["error"] = f"no .trace.json.gz or capture sidecar under {workspace_str} (probed: {probed})"
    existing_empty = [d for d in candidates if d.is_dir()]
    if existing_empty:
        log.warning(
            "profile_executor: trace dirs exist but no .trace.json.gz or capture sidecar (bs_*_rank*.json.gz) files in %s",
            ", ".join(str(p) for p in existing_empty),
        )
    else:
        log.warning(
            "profile_executor: workspace=%s has no trace dir (checked: %s)",
            workspace_str,
            probed,
        )


def _record_rocprofv3_traces(result: dict[str, Any], workspace: Path, workspace_str: str) -> None:
    from hyperloom.trace_analysis.rocprofv3_analysis import find_rocprof_trace_files

    rocprof_dir = RunLayout(workspace).profile_rocprof_trace
    trace_files = find_rocprof_trace_files(rocprof_dir) if rocprof_dir.is_dir() else find_rocprof_trace_files(workspace)
    if not trace_files:
        result["trace_dir"] = None
        result["trace_files"] = []
        result["status"] = "failed"
        result["error_class"] = "no_trace_files"
        result["error"] = f"no rocprofv3 *_kernel_trace.csv or *_results.json found under {workspace_str}"
        return
    selected_dir = rocprof_dir if rocprof_dir.is_dir() else trace_files[0].parent
    result["trace_backend"] = "rocprofv3"
    result["trace_dir"] = str(selected_dir)
    result["trace_files"] = [str(p) for p in trace_files]
    result["main_trace_path"] = str(selected_dir)
    result["profile_trace_selection_reason"] = "rocprofv3_trace_dir"


# Attaches the single-node trace dir this run produced, and certifies it.
def _record_workspace_traces(result: dict[str, Any], workspace_str: str, framework: str) -> None:
    from hyperloom.frameworks import framework_registry

    workspace = Path(workspace_str)
    if framework_registry.profiler_backend(framework) is framework_registry.ProfilerBackend.ROCPROF_V3:
        _record_rocprofv3_traces(result, workspace, workspace_str)
        return
    trace_dir, trace_files = _first_trace_dir_with(workspace, _trace_files_for_dir)
    capture_only = False
    if trace_dir is None:
        trace_dir, trace_files = _first_trace_dir_with(workspace, _capture_sidecar_traces_for_dir)
        capture_only = trace_dir is not None
    if trace_dir is None:
        _record_missing_traces(result, workspace, workspace_str)
        return
    result["trace_dir"] = str(trace_dir)
    result["trace_files"] = [str(p) for p in trace_files]
    main_trace = trace_dir
    if capture_only:
        result["profile_trace_selection_reason"] = "capture_only_fallback"
        log.info(
            "profile_executor: no *.trace.json.gz; falling back to %d SGLang capture sidecar(s) in %s (#575)",
            len(trace_files),
            trace_dir,
        )
    else:
        main_trace = _preferred_main_trace_path(trace_dir, trace_files)
        result["profile_trace_selection_reason"] = (
            "merged_trace_preferred" if main_trace.name.startswith("merged-") else "trace_dir_preferred"
        )
    result["main_trace_path"] = str(main_trace)
    try:
        _record_trace_validation(result, trace_dir, main_trace, framework)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        log.debug("profile_executor: trace structure validator failed: %s", exc)


def profile_trace_path(result: Any) -> str:
    """The trace a profile result offers for analysis; ``""`` when it has none or marks it not ready."""
    if not isinstance(result, dict) or result.get("trace_input_ready") is False:
        return ""
    return str(result.get("main_trace_path") or "")


PROFILE_DEFAULT_TIMEOUT_SEC = 14400  # 4 h wall cap


def _trace_files_for_dir(trace_dir: Path) -> list[Path]:
    """Return annotated ``*.trace.json.gz`` files under ``trace_dir``."""
    candidates = [p for p in trace_dir.rglob("*.trace.json.gz") if not is_capture_fragment(p, trace_dir)]
    return sorted(candidates, key=lambda p: (-safe_size(p), str(p)))


def _capture_sidecar_traces_for_dir(trace_dir: Path) -> list[Path]:
    """Return CUDA-graph capture sidecars under ``trace_dir`` (fallback only)."""
    return sorted(p for p in trace_dir.rglob("*.json.gz") if is_capture_fragment(p, trace_dir))


def _preferred_main_trace_path(trace_dir: Path, trace_files: list[Path]) -> Path:
    """Trace path to pass downstream to the trace analysis: the first ``merged-*`` trace, else ``trace_dir``."""
    merged = sorted(p for p in trace_files if p.name.startswith("merged-"))
    return merged[0] if merged else trace_dir


def _candidate_trace_dirs(workspace: Path) -> list[Path]:
    """Trace directories to probe in a run_dir."""
    return list(RunLayout(workspace).profile_trace_dirs())


def _default_profile_config() -> Path:
    """Resolve the shipped profile YAML for the session's framework."""
    return shipped_config("profile", session_framework())


class ProfileExecutor(BenchmarkRunExecutor):
    """Benchmark round with the torch profiler on; extracts and certifies the trace_dir."""

    runs_accuracy_eval = False
    default_timeout_sec = PROFILE_DEFAULT_TIMEOUT_SEC

    def __init__(
        self,
        *,
        default_config_path: Path | str | None = None,
        session_dir: Path | str | None = None,
    ):
        """Initialize the profile executor with profile-specific defaults."""
        super().__init__(
            default_config_path=default_config_path,
            session_dir=session_dir,
        )
        # Set by ``_prepare_point`` once the probe is armed; read after the run to merge per-rank reports.
        self._host_probe_dir: str = ""
        # Non-empty only when arming failed, and then says why (an empty probe dir cannot tell never-asked from failed).
        self._host_probe_status: str = ""

    def _resolve_default_config(self) -> Path:
        """Use the session workload for native AgentX diagnostics."""
        from hyperloom.common.benchmark_config import benchmark_config_path

        return benchmark_config_path() or _default_profile_config()

    def _inject_host_probe(self, config_path: Path, output_dir: Path) -> str:
        """Put the profile start-up shim on the materialized config's ``PYTHONPATH`` and arm the host probe.

        The shim always goes in, since it keeps GPU events in the traces of spawned engines; the
        probe's environment only when the probe is enabled. Returns the probe's report directory,
        or ``""`` when the probe is not armed.
        """
        from .framework_change import _framework_rewrite_evidence as _evidence
        from hyperloom.rounds.runtime_environment import prepend_launch_path

        asset_dir = _evidence.probe_asset_dir()
        if not asset_dir.is_dir():
            log.warning(
                "profile_executor: start-up shim assets missing at %s; host-side rewrite evidence disabled",
                asset_dir,
            )
            return ""
        probe_env = self._host_probe_env(output_dir) if _evidence.probe_enabled() else {}
        try:
            cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            log.warning("profile_executor: cannot read %s to arm the start-up shim: %s", config_path, exc)
            return ""
        bench = cfg.get("benchmark") if isinstance(cfg, dict) else None
        if not isinstance(bench, dict):
            return ""
        envs = bench.setdefault("envs", {})
        if not isinstance(envs, dict):
            return ""
        # First on the path even when already present: Python imports only the first sitecustomize, and the
        # shim's chains to the next one.
        prepend_launch_path(envs, "PYTHONPATH", str(asset_dir))
        for key, value in probe_env.items():
            envs[key] = value
        try:
            config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        except OSError as exc:
            log.warning("profile_executor: cannot write %s after arming the start-up shim: %s", config_path, exc)
            return ""
        if not probe_env:
            return ""
        log.info(
            "profile_executor: host-side rewrite evidence probe armed (deep=%s), reports -> %s",
            bool(probe_env.get("HYPERLOOM_HOST_PROBE_DEEP")),
            probe_env["HYPERLOOM_HOST_PROBE_DIR"],
        )
        return probe_env["HYPERLOOM_HOST_PROBE_DIR"]

    def _host_probe_env(self, output_dir: Path) -> dict[str, str]:
        """Return the environment that arms the host probe, or ``{}`` when its report directory cannot be made."""
        from .framework_change import _framework_rewrite_evidence as _evidence

        probe_dir = output_dir / _evidence.PROBE_SUBDIR
        try:
            probe_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            log.warning("profile_executor: cannot create host-probe dir %s: %s", probe_dir, exc)
            return {}

        from hyperloom.frameworks.framework_paths import resolve_kernel_search_roots

        return _evidence.build_probe_env(
            probe_dir=probe_dir,
            source_roots=list(resolve_kernel_search_roots()),
            deep=_evidence.deep_probe_enabled(),
        )

    def _prepare_point(self, config_path: Path, output_dir: Path) -> None:
        """Turn the AgentX profile on, or arm the host probe, in the point either backend then runs."""
        from hyperloom.rounds.agentx_point import enable_profile, native_config

        if native_config(config_path):
            enable_profile(config_path)
            return
        try:
            self._host_probe_dir = self._inject_host_probe(config_path, output_dir)
            self._host_probe_status = ""
        except (OSError, RuntimeError, ValueError, yaml.YAMLError) as exc:
            log.warning("profile_executor: host-probe injection failed: %s", exc, exc_info=True)
            self._host_probe_dir = ""
            self._host_probe_status = f"probe_injection_failed: {exc}"

    def _collect_rewrite_evidence(self, result: dict[str, Any]) -> None:
        """Merge the per-rank host-probe reports onto ``result``."""
        probe_dir = str(self._host_probe_dir or "").strip()
        if not probe_dir:
            result["framework_rewrite_evidence_status"] = self._host_probe_status or "probe_not_armed"
            return
        from .framework_change import _framework_rewrite_evidence as _evidence

        try:
            out_path = Path(probe_dir).parent / _evidence.EVIDENCE_FILENAME
            document = _evidence.aggregate_probe_dir(probe_dir, out_path)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            log.warning(
                "profile_executor: rewrite-evidence aggregation failed for %s: %s",
                probe_dir,
                exc,
                exc_info=True,
            )
            result["framework_rewrite_evidence_status"] = f"aggregation_failed: {exc}"
            return
        candidates = document.get("candidates") or []
        if not candidates:
            log.info(
                "profile_executor: host probe produced no rewrite candidates (ranks_merged=%s); see %s for why",
                document.get("ranks_merged"),
                out_path,
            )
            result["framework_rewrite_evidence_status"] = "no_candidates"
            return
        result["framework_rewrite_evidence"] = str(out_path)
        result["framework_rewrite_candidate_count"] = len(candidates)
        result["framework_rewrite_evidence_status"] = "ok"
        log.info(
            "profile_executor: %d host-side rewrite candidate(s) from %s rank(s) -> %s",
            len(candidates),
            document.get("ranks_merged"),
            out_path,
        )

    async def __call__(self, ctx) -> dict[str, Any]:
        """Run the profiling action for the given context."""
        params = ctx.task.params or {}
        _merge_profile_params(params)
        extra = getattr(ctx, "extra", None) or {}
        from hyperloom.common.benchmark_config import configured_benchmark, is_agentx

        if is_agentx(configured_benchmark()):
            return await self._run_native_profile(ctx)
        if not (params.get("output_dir") or extra.get("workspace")):
            output_dir = self._resolve_workspace(ctx, "profile")
            output_dir.mkdir(parents=True, exist_ok=True)
            extra["workspace"] = str(output_dir)
        result = await super().__call__(ctx)
        self._collect_rewrite_evidence(result)
        workspace_str = result.get("workspace")
        if workspace_str:
            _record_workspace_traces(
                result,
                workspace_str,
                str(
                    result.get("framework")
                    or params.get("framework")
                    or getattr(ctx, "framework", "")
                    or extra.get("framework")
                    or ""
                ),
            )
        if result.get("main_trace_path"):
            result["trace_input_ready"] = True
        return result

    _measurement_succeeded = staticmethod(round_succeeded)

    async def _run_native_profile(self, ctx) -> dict[str, Any]:
        """Certify an AgentX profile round's traces as a fixed round's."""

        result = await super().__call__(ctx)
        if result.get("status") != "succeeded":
            return result
        framework = str(result.get("framework") or "")
        _record_workspace_traces(result, result["workspace"], framework)
        result["trace_input_ready"] = bool(result.get("main_trace_path"))
        return result


profile_executor = ProfileExecutor()


__all__ = [
    "PROFILE_DEFAULT_TIMEOUT_SEC",
    "ProfileExecutor",
    "profile_executor",
    "profile_trace_path",
]
