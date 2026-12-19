# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The authoring task handed to the enablement specialist.

The mandate says what to repair and how to choose a repair. How a result is handed in (where a source edit goes, which
file names it, who runs a recorded install) is the caller's to say in its own instructions, so the mandate names no
such mechanism.

:func:`build_mandate` turns a framework/model and a :class:`.FailureSignature`
into the task text: the failure and the source roots, followed by the
methodology every round shares, which ships beside this module as ``mandate.md``.

No network or LLM access; :func:`build_mandate` reads the local filesystem
(source-root probe, installed package version, ``mandate.md``).
"""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

from hyperloom.common.failure_signature import FailureSignature
from hyperloom.frameworks.framework_paths import (
    resolve_kernel_search_roots,
    summarise_framework_root_discovery,
)
from hyperloom.frameworks.framework_registry import python_package


# Source-root families the authored patch may target (fallback when discovery fails).
_FRAMEWORK_ROOT_HINT = "the serving-framework source tree (e.g. sglang / vllm / atom)"
_ROCM_HIP_ROOT_HINT = "the ROCm / HIP / aiter source tree (/opt/rocm, aiter)"


def _resolve_package_version(package: str) -> str:
    """Return the installed version of *package*, or empty string when it is not installed."""
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return ""


def _resolve_actual_root_hints(framework: str) -> list[str]:
    """Return concrete source-root strings for the mandate (never empty).

    Falls back to the generic prose hints when discovery yields nothing. Also
    appends version info for the target framework package.
    """
    roots = resolve_kernel_search_roots()
    if roots:
        hints: list[str] = list(roots)
        hints.append(f"(discovery summary: {summarise_framework_root_discovery(':'.join(roots))})")
        pkg_name = python_package(framework)
        ver = _resolve_package_version(pkg_name) if pkg_name else ""
        if ver:
            hints.append(f"({pkg_name} installed version: {ver})")
        # Always include the ROCm/HIP root hint (authoring sub-agent always
        # has /opt/rocm in scope for ROCm-side fixes, regardless of whether
        # probe discovered it or not).
        if not any(_ROCM_HIP_ROOT_HINT in h for h in hints):
            hints.append(_ROCM_HIP_ROOT_HINT)
        # Keep the generic framework hint as context even when real paths exist.
        if not any(_FRAMEWORK_ROOT_HINT in h for h in hints):
            hints.append(_FRAMEWORK_ROOT_HINT)
        return hints
    return [_FRAMEWORK_ROOT_HINT, _ROCM_HIP_ROOT_HINT]


#: The methodology, the record of each kind of change, the two requests and the rules: the same for every round.
_METHOD_FILE = Path(__file__).with_name("mandate.md")


def build_mandate(framework: str, model: str, signature: FailureSignature) -> str:
    """Render the authoring task handed to the enablement specialist.

    Args:
        framework: Target serving framework.
        model: Model id/path that must become runnable.
        signature: The verdict the round was dispatched on. The caller owns it;
            the mandate never re-derives a signature from prompt text.

    Returns:
        str: A multi-line prompt body for the authoring sub-agent.
    """
    lines = [
        f"GOAL: make model `{model}` run correctly under the `{framework}` backend. "
        "It currently fails to start, or it starts but fails its accuracy eval.",
        "",
        f"FAILURE CLASS: {signature.kind}.",
    ]
    if signature.raw_excerpt:
        lines.append(f"ERROR EXCERPT: {signature.raw_excerpt}")
    lines += ["", "SOURCE ROOTS TO SEARCH (advisory: where this session's code lives):"]
    lines += [f"  - {hint}" for hint in _resolve_actual_root_hints(framework)]
    lines += ["", _METHOD_FILE.read_text(encoding="utf-8").rstrip("\n")]
    return "\n".join(lines)


__all__ = ["build_mandate"]
