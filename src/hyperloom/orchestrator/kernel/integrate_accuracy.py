# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Grading a re-baselined patch's serving accuracy against the session baseline, after its AgentX accuracy round."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from inference_suite.contracts import DEFAULT_MAX_TOKENS_CAP

from hyperloom.inference_optimizer.framework_registry import session_framework
from ..actions.executors._accuracy_gate import (
    ACCURACY_DEFINITION_DIGEST_KEY,
    EVAL_DEFINITION_DIGEST_KEY,
    AccuracyReference,
    accuracy_keep_block,
    parse_eval_results,
    require_kernel_accuracy_default,
    resolve_served_context,
    served_context_hosts_eval,
)
from ..actions.executors.serving._server_argv import config_point
from ._integrate_outcomes import _applyback_verdict_pending
from ._integrate_rebaseline import _IntegrateRebaseline

log = logging.getLogger(__name__)


def _eval_generation_budget(materialized_config: str) -> int:
    """Completion tokens the eval harness reserves per sample.

    Read where the eval reads it: the launched point's ``HYPERLOOM_EVAL_MAX_TOKENS``, else the eval's default cap.
    """
    raw = config_point(materialized_config).envs.get("HYPERLOOM_EVAL_MAX_TOKENS") if materialized_config else None
    text = str(raw or "").strip()
    return int(text) if text.isdigit() else DEFAULT_MAX_TOKENS_CAP


def _launched_max_model_len(materialized_config: str) -> Any:
    """The ``MAX_MODEL_LEN`` the launched point names, 0 when it names none."""
    return config_point(materialized_config).envs.get("MAX_MODEL_LEN", 0) if materialized_config else 0


def _integrate_eval_score(bench_result: dict[str, Any], workspace: Path) -> dict[str, Any]:
    measured = bench_result.get("accuracy")
    attached = {
        "accuracy": float(measured) if isinstance(measured, (int, float)) else None,
        "task": str(bench_result.get("accuracy_task") or ""),
        "metric": str(bench_result.get("accuracy_metric") or ""),
        "source_file": str(bench_result.get("accuracy_source") or ""),
        EVAL_DEFINITION_DIGEST_KEY: str(bench_result.get(ACCURACY_DEFINITION_DIGEST_KEY) or ""),
    }
    if attached["accuracy"] is not None:
        return attached
    eval_out = parse_eval_results(workspace, framework=session_framework())
    parsed = eval_out.get("accuracy")
    if not isinstance(parsed, (int, float)):
        return attached
    return {
        "accuracy": float(parsed),
        "task": str(eval_out.get("task") or ""),
        "metric": str(eval_out.get("metric") or ""),
        "source_file": str(eval_out.get("source_file") or ""),
        EVAL_DEFINITION_DIGEST_KEY: str(eval_out.get(EVAL_DEFINITION_DIGEST_KEY) or ""),
    }


def grade_integrate_accuracy(
    bench_result: dict[str, Any],
    *,
    reference: AccuracyReference,
    workspace: Path,
    strict: bool = False,
    server_args: str = "",
) -> dict[str, Any]:
    """Grade a kernel re-baseline's accuracy against the session baseline ``reference``.

    The staged re-baseline already ran the serving eval after hot throughput passed, so the score is read
    back rather than re-measured.
    """
    from hyperloom.common.gain_math import accuracy_passed

    scored = _integrate_eval_score(bench_result, workspace)
    new_accuracy = reference.comparable(scored)
    baseline_accuracy = reference.score

    accuracy_pass: bool | None = None
    if new_accuracy is not None and baseline_accuracy > 0:
        accuracy_pass = accuracy_passed(baseline_accuracy, new_accuracy)

    blocked, reason, degraded = accuracy_keep_block(
        accuracy_pass,
        required=True if strict else require_kernel_accuracy_default(),
        baseline_accuracy=baseline_accuracy,
    )
    if strict and degraded:
        blocked = True
        reason = "accuracy gate produced no eval result and this artifact has no other end-to-end correctness evidence"
    # A verdict can be missing because the eval broke, or because the serving
    # configuration cannot answer an eval request at all. Only the first says
    # anything about the patch. The second reproduces on every retry, so
    # charging it to the patch discards a kernel over a configuration choice.
    infeasible = False
    if accuracy_pass is None:
        fits, why = served_context_hosts_eval(
            served_max_model_len=resolve_served_context(
                server_args=server_args,
                env_max_model_len=_launched_max_model_len(str(bench_result.get("materialized_config") or "")),
            ),
            eval_max_tokens=_eval_generation_budget(str(bench_result.get("materialized_config") or "")),
        )
        if not fits:
            infeasible = True
            reason = why
            log.warning(
                "integrate_handler: the accuracy gate cannot run under this "
                "serving configuration, so no kernel can clear it until the "
                "configuration changes: %s",
                why,
            )
    log.info(
        "integrate_handler: accuracy gate pass=%s blocked=%s degraded=%s new=%s baseline=%.4f source=%s",
        accuracy_pass,
        blocked,
        degraded,
        "n/a" if new_accuracy is None else f"{new_accuracy:.4f}",
        baseline_accuracy,
        scored["source_file"] or "none",
    )
    return {
        "blocked": blocked,
        "accuracy_pass": accuracy_pass,
        "reason": reason,
        "degraded": degraded,
        "infeasible": infeasible,
        "baseline_accuracy": baseline_accuracy,
        **scored,
    }


async def _integrate_accuracy_verdict(
    payload: dict,
    bench_result: dict[str, Any],
    rebaseline: _IntegrateRebaseline,
    performance: Any,
    state: Any,
) -> tuple[dict[str, Any] | None, str]:
    from ..actions.executors.benchmark_run.accuracy import (
        accuracy_round_due,
        record_accuracy_round,
        run_candidate_accuracy_round,
    )

    if performance.decision != "KEEP":
        return None, performance.decision
    if accuracy_round_due(state):
        launch = Path(bench_result["materialized_config"])
        session = rebaseline.executor.session_dir
        outcome = await run_candidate_accuracy_round(rebaseline.workspace, launch, state, session=session)
        record_accuracy_round(bench_result, outcome)
    # Read after the re-baseline and its accuracy round, not before them: the executor shares this state object and
    # a salvaged sibling accuracy during the run republishes the reference this candidate is graded against.
    gate = grade_integrate_accuracy(
        bench_result,
        reference=AccuracyReference.of_baseline(state),
        workspace=rebaseline.workspace,
        strict=_applyback_verdict_pending(payload),
        server_args=rebaseline.server_args,
    )
    if not gate["blocked"] or gate["infeasible"]:
        return gate, "KEEP"
    # A measured regression is hard negative evidence -> REVERT. A missing
    # verdict is only an evidence gap -> NEEDS_REVIEW.
    return gate, ("REVERT" if gate["accuracy_pass"] is False else "NEEDS_REVIEW")
