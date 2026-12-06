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

from hyperloom.inference_optimizer.native_builds import NativeBuildsRefused, start_candidate_builds

from ..actions.executors._kernel_agent_tool import HandlerResult
from ..actions.executors.candidate_builds import (
    NATIVE_BUILD_INFRA_CLASS,
    NATIVE_COMPILE_ERROR_CLASS,
    CandidateBuilds,
    TreeBuild,
    TreeBuildStatus,
)
from ..state.failure_evidence import FAILURE_ATTRIBUTION_ENVIRONMENT
from ._integrate_outcomes import _FailureVerdict, _integrate_failure
from .served_imports import PATCH_OUTSIDE_SERVED_ROOTS

log = logging.getLogger(__name__)

#: In-process handoff from the pre-applied validator to the owner of the Git commit, not a persisted result field.
DEFERRED_NATIVE_KEEP = "deferred_native_keep"


def session_native_builds(framework: str, session_dir: Path) -> CandidateBuilds | None:
    """The session's builds of ``framework``'s server when it is built from its checkout; ``None`` when it is the
    image's.

    Raises:
        NativeBuildsRefused: The server is built from source and that cannot be done here.
    """
    return start_candidate_builds(session_dir, framework)


def native_builds_refused(payload: dict[str, Any], exc: NativeBuildsRefused) -> HandlerResult:
    """The result of an integration whose server cannot be built here: nothing applied, no verdict on the patch."""
    return {
        "status": "failed",
        "error_class": NATIVE_BUILD_INFRA_CLASS,
        "error": str(exc),
        "decision": "NEEDS_REVIEW",
        "failure_attribution": FAILURE_ATTRIBUTION_ENVIRONMENT,
        "kernel_id": payload.get("kernel_id"),
        "patch_path": payload.get("patch_path"),
        "target_file": payload.get("target_file") or payload.get("source_file"),
    }


async def build_native_candidate(
    native: CandidateBuilds,
    payload: dict[str, Any],
    apply_result: dict[str, Any],
) -> tuple[TreeBuild | None, HandlerResult | None]:
    """Build the checkout as the applied patch left it: the build to measure, or the failure that reverted the patch."""
    checkout = Path(native.checkout).resolve()
    written = apply_result.get("touched") or [str(apply_result.get("target_file") or payload.get("target_file") or "")]
    paths: list[str] = []
    for raw in written:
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
    if build.status is TreeBuildStatus.BUILT and build.bin is not None:
        return build, None
    if build.status is TreeBuildStatus.COMPILE_ERROR:
        verdict = _FailureVerdict(NATIVE_COMPILE_ERROR_CLASS, build.detail[-2000:], "REVERT")
        return None, _integrate_failure(payload, apply_result, verdict, native_build=build.to_record())
    verdict = _FailureVerdict(
        NATIVE_BUILD_INFRA_CLASS, build.detail[-2000:] or "the build laid no executables", "NEEDS_REVIEW"
    )
    return None, _integrate_failure(
        payload,
        apply_result,
        verdict,
        failure_attribution=FAILURE_ATTRIBUTION_ENVIRONMENT,
        native_build=build.to_record(),
    )


def measured_on_build(payload: dict[str, Any], build: TreeBuild) -> dict[str, Any]:
    """``payload`` with its re-baseline's server taken from ``build``, first on the launch's ``PATH``."""
    override = {**(payload.get("runtime_override") or {}), "path_prefix": str(build.bin)}
    return {**payload, "runtime_override": override}


__all__ = [
    "DEFERRED_NATIVE_KEEP",
    "build_native_candidate",
    "measured_on_build",
    "native_builds_refused",
    "session_native_builds",
]
