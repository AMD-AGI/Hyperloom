# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Apply-time checks against the operator-declared write boundary.

The boundary itself is read in :mod:`hyperloom.inference_optimizer.write_scope`, which
the launch CLI reads too and so sits below this package. What lives here is only the
question "may these destinations be written"; working out *which* destinations a patch has
belongs beside the code that applies it, so that the two cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from hyperloom.inference_optimizer.write_scope import refuse_write, writes_are_bounded


def refuse_targets(targets: Sequence[Path]) -> str | None:
    """The boundary's refusal of the first destination it excludes, or ``None``.

    Takes destinations the caller has already resolved the way the apply resolves them,
    rather than patch text to resolve here. Resolving it twice is what let the two disagree:
    a diff whose header carries extra leading components is written by the apply at the
    ``-p`` level that makes it exist, and a check that only stripped ``a/``/``b/`` both
    refused edits to the one permitted file and permitted edits that landed outside it.
    """
    if not writes_are_bounded():
        return None
    return next((refusal for target in targets if (refusal := refuse_write(target)) is not None), None)


def artifacts_refused_by_boundary(targets: Sequence[Path]) -> list[str]:
    """Name the already-resolved artifact targets the boundary excludes.

    Takes each spec's own resolved target rather than a target x search-root cross
    product, because the target is not ambiguous: ``_resolve_artifact_target`` already
    picked the one root it resolves against.
    """
    if not targets or not writes_are_bounded():
        return []
    return [str(target) for target in targets if refuse_write(target) is not None]


__all__ = ["artifacts_refused_by_boundary", "refuse_targets"]
