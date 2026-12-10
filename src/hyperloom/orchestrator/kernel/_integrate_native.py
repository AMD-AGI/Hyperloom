# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Building a kernel candidate of a framework whose server is built from its checkout, before the re-baseline
measures it.

A session that builds its server from source (``llamacpp``) has no reinstall to run once a kernel patch lands: the
patch changes the checkout, and only a build of that checkout serves it. The apply runs no rebuild of its own; the
checkout is built as the patch left it, the re-baseline runs that build first on the server's ``PATH``, and a kept patch
makes it the session's accepted build. A patch that does not compile is reverted without a bench, a patch written
outside the checkout is one no build serves, and a build the machine failed is no verdict on the patch.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from ..actions.executors._kernel_agent_tool import HandlerResult
from hyperloom.rounds.candidate_builds import (
    NATIVE_BUILD_INFRA_CLASS,
    NATIVE_COMPILE_ERROR_CLASS,
    CandidateBuilds,
    TreeBuild,
    TreeBuildStatus,
)
from hyperloom.rounds.failure_evidence import FAILURE_ATTRIBUTION_ENVIRONMENT
from ._integrate_outcomes import _FailureVerdict, _integrate_failure, _patch_written_paths
from .served_imports import PATCH_OUTSIDE_SERVED_ROOTS

log = logging.getLogger(__name__)


async def build_native_candidate(
    native: CandidateBuilds,
    payload: dict[str, Any],
    apply_result: dict[str, Any],
) -> tuple[TreeBuild | None, HandlerResult | None]:
    """Build the checkout as the applied patch left it: the build to measure, or the failure that reverted the patch."""
    checkout = Path(native.checkout).resolve()
    paths: list[str] = []
    for raw in _patch_written_paths(apply_result):
        path = Path(raw).resolve()
        if not path.is_relative_to(checkout):
            error = f"the patch wrote {path}, and the session builds its server from {checkout}"
            verdict = _FailureVerdict(PATCH_OUTSIDE_SERVED_ROOTS, error, "REVERT")
            return None, _integrate_failure(payload, apply_result, verdict)
        paths.append(str(path.relative_to(checkout)))
    build = await asyncio.to_thread(native.build_tree, paths)
    log.info(
        "integrate_handler: native build of kernel=%s: %s key=%s reused=%s",
        payload.get("kernel_id"),
        build.status.value,
        build.key,
        build.reused,
    )
    if build.status is TreeBuildStatus.BUILT:
        return build, None
    if build.status is TreeBuildStatus.COMPILE_ERROR:
        verdict = _FailureVerdict(NATIVE_COMPILE_ERROR_CLASS, build.detail[-2000:], "REVERT")
        return None, _integrate_failure(payload, apply_result, verdict, native_build=build.to_record())
    verdict = _FailureVerdict(NATIVE_BUILD_INFRA_CLASS, build.detail[-2000:], "NEEDS_REVIEW")
    return None, _integrate_failure(
        payload,
        apply_result,
        verdict,
        failure_attribution=FAILURE_ATTRIBUTION_ENVIRONMENT,
        native_build=build.to_record(),
    )


__all__ = ["build_native_candidate"]
