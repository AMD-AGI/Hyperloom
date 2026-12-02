# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""TraceLens analysis of a PD profile: every server node in one ``combine_by_node`` multi-trace agent run.

Run as ``python -m`` with ``tracelens_analysis``'s arguments plus ``--pd-node-traces``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from TraceLens.Agent.Analysis.post_processing import render_analysis_json
from TraceLens.Agent.Analysis.utils.config_utils import SCOPE_MULTI_TRACE

from hyperloom.inference_optimizer.framework_registry import tracelens_analysis_mode

from . import tracelens_analysis as tla
from ._analysis_json import load_report_tasks
from ._analysis_run import AnalysisRun
from ._collective_candidates_inject import _inject_collective_candidates
from ._io_utils import append_log
from ._pd_gates import evaluate_node_gates, gate_pd_candidates, node_shares, node_shares_record, pd_gate_policy
from ._pd_jobs import PdSplitContext, pd_node_traces, pd_report_jobs
from .tracelens_skill_runner import (
    TraceLensSkillRequest,
    TraceLensSkillRunResult,
    write_multi_trace_run_config,
)


def _step(run: AnalysisRun, step: str) -> None:
    """Record ``step`` as the run's current step."""
    run.run_status.write(state="running", current_step=step)


def _pd_agent_route_outcome(
    skill_result: TraceLensSkillRunResult,
    raw_traces: dict[str, Path],
    warnings: list[dict[str, Any]],
    log_path: Path,
    policy: str,
) -> tla.RouteOutcome:
    """Gate each PD node on its own ``analysis.md`` column under ``policy`` and read the surviving candidates from
    ``analysis.json``."""
    report_path = skill_result.report_path
    analysis_json = render_analysis_json(report_path)
    warnings.extend(tla._trace_quality_warnings(tla._poor_quality_reasons(analysis_json), analysis_json))
    verdicts = evaluate_node_gates(node_shares(analysis_json), raw_traces, report_path)
    for verdict in verdicts:
        append_log(
            log_path,
            f"PD gate ({policy}) {verdict.node}: idle_pct={verdict.shares.idle_pct} "
            f"compute_pct={verdict.shares.compute_pct} exempt={verdict.exempt} failing={verdict.failing}",
        )
    warnings.append(node_shares_record(verdicts, policy))
    gated = gate_pd_candidates(load_report_tasks(analysis_json), verdicts, policy)
    warnings.extend(gated.warnings)
    for warning in gated.warnings:
        append_log(log_path, f"PD gate ({policy}) {warning.get('node')}: {warning.get('code')}")
    raw_candidates: list[dict[str, Any]] = []
    if not gated.all_dropped:
        raw_candidates = _inject_collective_candidates(
            skill_result.output_dir,
            gated.kept,
            log_path=log_path,
            health_warnings=warnings,
        )
    return tla.RouteOutcome(
        report_path=report_path,
        orchestrator_mode=skill_result.runner,
        raw_candidates=raw_candidates,
    )


def _analyse_pd_traces(run: AnalysisRun, pd_input: dict[str, Any]) -> tla._RouteResult:
    """Build one job per PD node, write the ``combine_by_node`` run config and run the agent skill on it once.

    The first decode job is the focus: its chunk takes ``--steady-state-mode`` and its raw trace feeds graph-capture
    health. Each node is gated on its own report column; an invalid gate policy fails the run before any work.
    """
    args = run.args
    policy = pd_gate_policy()
    node_traces = pd_input["role_node_traces"]
    _step(run, "check_tracelens_dependencies")
    tl_root, tl_internal_root, skill = tla._check_tracelens_checkout(args, run.log_path)
    tla.require_claude_sdk()
    tracelens_dir = run.run_dir / "tracelens"
    tracelens_dir.mkdir(parents=True, exist_ok=True)
    _step(run, "populate_gpu_arch_json")
    gpu_arch_path = tla._record_gpu_arch(
        run, tla._gpu_arch_json(run, tl_root=tl_root, tl_internal_root=tl_internal_root)
    )
    _step(run, "split_trace")
    focus_mode = args.steady_state_mode
    jobs = pd_report_jobs(
        node_traces,
        PdSplitContext(output_dir=tracelens_dir, tracelens_root=tl_root, log_path=run.log_path),
        platform=args.target_platform,
        focus_mode=focus_mode,
        health_warnings=run.trace_health_warnings,
    )
    run.run_meta["selection"].update({"requested_mode": focus_mode, "pd_jobs": jobs})
    run.artifacts["tracelens_steady_state_trace"] = jobs[0]["trace_path"]
    raw_traces = {node: Path(trace) for node, trace in pd_node_traces(node_traces).items()}
    focus = jobs[0]
    request = TraceLensSkillRequest(
        skill_path=skill,
        output_dir=tracelens_dir,
        tracelens_root=tl_root,
        tracelens_internal_root=tl_internal_root,
        capture_folder=Path(focus["capture_folder"]) if focus.get("capture_folder") else None,
        scope=SCOPE_MULTI_TRACE,
        extra_capture_folders=tuple(Path(job["capture_folder"]) for job in jobs[1:] if job.get("capture_folder")),
    )
    _step(run, "run_trace_analysis")
    with tla._tracelens_knows_arch(gpu_arch_path, args.target_platform, tracelens_dir):
        write_multi_trace_run_config(
            output_dir=tracelens_dir, jobs=jobs, analysis_mode=tracelens_analysis_mode(args.framework)
        )
        skill_result = tla._run_agent_skill(request, args, run.log_path)
        run.artifacts.update(skill_result.artifact_paths)
        outcome = _pd_agent_route_outcome(skill_result, raw_traces, run.trace_health_warnings, run.log_path, policy)
    return tla._finalize_route(run, outcome, tracelens_dir)


def main() -> int:
    """CLI entry point: ``tracelens_analysis``'s run with the PD multi-trace analysis in place of the single trace."""
    return tla.main(
        lambda run, _trace_input, _trace_files: _analyse_pd_traces(run, json.loads(run.args.pd_node_traces))
    )


if __name__ == "__main__":
    raise SystemExit(main())
