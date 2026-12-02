# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""When a test runs the long-context check: the change from its parent recipe to its candidate, read as lines.

Acceptance renders the change from the parent recipe to the candidate as lines (:func:`touch_lines`) and the rule pack's
lever list (``LONG_CONTEXT_TOUCH``) says which of them touch attention, the KV cache or prefill (:func:`lever_lines`). A
patch is rendered with the files it changes, read from the patch itself in the blob store (its path in the recipe is only
its hash), and a patch whose files cannot be read counts as touching. A test whose purpose is one of the pack's
``always_purposes`` runs the check too (:func:`purpose_reasons`).
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from hyperloom.common.outside_facts import LONG_CONTEXT_CHECK, LONG_CONTEXT_TOUCH
from hyperloom.contracts.measurement import TestRequest
from hyperloom.contracts.recipe import PatchRef, Recipe, diff
from hyperloom.measure.compile import BlobStore, CompileError, patch_targets

__all__ = [
    "MODEL_PATH_ENV",
    "CheckRules",
    "PatchFiles",
    "PatchFilesUnreadable",
    "blob_patch_files",
    "bounded_reasons",
    "check_rules",
    "lever_lines",
    "no_patch_files",
    "purpose_reasons",
    "touch_lines",
]

#: The host environment variable a session exports the directory its model is served from in.
MODEL_PATH_ENV = "MODEL_PATH"

_UNSET = "(unset)"
_MAX_LINE_CHARS = 200
_MAX_REASONS = 32
_UTF8 = "utf-8"


@dataclass(frozen=True)
class CheckRules:
    """The rule pack's facts about when the check runs, read as the toolbox uses them."""

    touch: re.Pattern[str]
    always_purposes: frozenset[str]


@functools.cache
def check_rules() -> CheckRules:
    """The check's rules, from the pack this process reads."""
    return CheckRules(
        touch=re.compile(LONG_CONTEXT_TOUCH),
        always_purposes=frozenset(LONG_CONTEXT_CHECK["always_purposes"].split()),
    )


def _shown(value: str | None) -> str:
    return _UNSET if value is None else value


class PatchFilesUnreadable(Exception):
    """The files a patch changes cannot be read; the message says why."""


#: The files a patch changes, repository-relative, read from the patch itself.
PatchFiles = Callable[[PatchRef], Sequence[str]]


def blob_patch_files(blobs: BlobStore) -> PatchFiles:
    """The files each patch changes, read from its blob in ``blobs`` (the paths of its ``diff --git`` headers)."""

    def files(patch: PatchRef) -> Sequence[str]:
        try:
            return patch_targets(blobs.get(patch.sha256).decode(_UTF8), "", patch.path)
        except (CompileError, OSError, ValueError) as exc:
            raise PatchFilesUnreadable(f"{type(exc).__name__}: {exc}") from exc

    return files


def no_patch_files(patch: PatchRef) -> Sequence[str]:
    """For an acceptance with no blob store: no patch's files can be read, so every patch counts as touching."""
    raise PatchFilesUnreadable("this toolbox has no blob store to read it from")


def _patch_lines(recipe: Recipe, hashes: frozenset[str], files: PatchFiles) -> list[str]:
    """``patch <component> <path>`` for each patch among ``hashes``, then ``patch-file <component> <file>`` for each file
    it changes, or ``unexpressed patch <path> ...`` when those cannot be read (a change that cannot be read touches)."""
    lines = []
    for component in recipe.components:
        for patch in component.patches:
            if patch.sha256 not in hashes:
                continue
            lines.append(f"patch {component.component} {patch.path}")
            try:
                lines += [f"patch-file {component.component} {path}" for path in files(patch)]
            except PatchFilesUnreadable as exc:
                lines.append(f"unexpressed patch {patch.path}: its files cannot be read ({exc})")
    return lines


def _kernel_lines(recipe: Recipe, hashes: frozenset[str]) -> list[str]:
    return [f"kernel {kernel.kind.value} {kernel.target}" for kernel in recipe.kernels if kernel.sha256 in hashes]


def touch_lines(parent: Recipe, candidate: Recipe, files: PatchFiles) -> list[str]:
    """The change from ``parent`` to ``candidate`` as the lines the rule pack's pattern reads; ``files`` reads the files a
    patch changes.

    A change the toolbox cannot read counts as touching, so it is rendered as a line the pattern matches: an entry the
    recipe names as unexpressed, or a patch whose files cannot be read.
    """
    change = diff(parent, candidate)
    lines = [f"arg {c.name} {_shown(c.after)}".rstrip() for c in change.args]
    lines += [f"env {c.name}={_shown(c.after)}" for c in change.envs]
    lines += [f"ref {r.component} {_shown(r.before)}->{_shown(r.after)}" for r in change.refs]
    lines += _patch_lines(candidate, change.patches_only_in_second, files)
    lines += _patch_lines(parent, change.patches_only_in_first, files)
    lines += _kernel_lines(candidate, change.kernels_only_in_second) + _kernel_lines(
        parent, change.kernels_only_in_first
    )
    if change.base_image_changed:
        lines.append("image changed")
    lines += [
        f"unexpressed {entry}" for entry in sorted(change.unexpressed_only_in_first | change.unexpressed_only_in_second)
    ]
    return lines


def bounded_reasons(reasons: list[str]) -> tuple[str, ...]:
    shown = [reason[:_MAX_LINE_CHARS] for reason in reasons[: _MAX_REASONS - 1]]
    if len(reasons) >= _MAX_REASONS:
        shown.append(f"... and {len(reasons) - _MAX_REASONS + 1} more lines")
    else:
        shown = [reason[:_MAX_LINE_CHARS] for reason in reasons]
    return tuple(shown)


def purpose_reasons(request: TestRequest) -> list[str]:
    """``purpose <purpose>`` when ``request``'s purpose is one of the pack's ``always_purposes`` (a baseline, which
    measures the root, and a final candidate); nothing otherwise."""
    purpose = request.purpose.value
    return [f"purpose {purpose}"] if purpose in check_rules().always_purposes else []


def lever_lines(parent: Recipe, candidate: Recipe, files: PatchFiles) -> list[str]:
    """The lines of the change from ``parent`` to ``candidate`` (:func:`touch_lines`) that the pack's lever list
    (``LONG_CONTEXT_TOUCH``) matches: what touches attention, the KV cache or prefill."""
    touch = check_rules().touch
    return [line for line in touch_lines(parent, candidate, files) if touch.search(line)]
