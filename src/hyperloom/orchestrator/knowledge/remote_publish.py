# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Result codes for publishing the final Recipe to the remote KB Store."""

from __future__ import annotations

from hyperloom.inference_optimizer.breakdown.recorder import close_out as _close_out


# Stable ``result_type`` codes for the reasons the remote KB Store returns.
# Use an exact lookup so a reason token cannot collide with the same text inside
# an exception name or explanatory message.
_REMOTE_RESULT_TYPES: dict[str, str] = {
    "no_new_keep_or_pure_warm_replay": _close_out.RESULT_NO_NEW_KEEP,
    "nonfinite_optimized_throughput": _close_out.RESULT_INVALID_THROUGHPUT,
    "missing_optimized_throughput": _close_out.RESULT_MISSING_THROUGHPUT,
    "invalid_recipe_scope": _close_out.RESULT_INVALID_SCOPE,
    "invalid_recipe_selection_profile": _close_out.RESULT_INVALID_SELECTION_PROFILE,
    "empty_replay_material": _close_out.RESULT_EMPTY_REPLAY_MATERIAL,
    "not_better_than_champion": _close_out.RESULT_NOT_BETTER,
    "champion_not_promoted": _close_out.RESULT_CHAMPION_NOT_PROMOTED,
}

# The one exception class meaning the store rejected the bundle, rather than
# that we never reached the store at all.
REMOTE_VALIDATION_ERROR = "RemoteRecipeValidationError"


def remote_result_type(status: str, reason: str) -> str:
    """The ``close_out.RESULT_*`` code for a remote KB Store write result.

    ``status`` is consulted only when the store's own reason token is
    unrecognized.
    """
    known = _REMOTE_RESULT_TYPES.get(str(reason or "").strip())
    if known:
        return known
    verdict = str(status or "").strip().lower()
    if verdict == "written":
        return _close_out.RESULT_WRITTEN
    if verdict in {"skipped", "disabled"}:
        return _close_out.RESULT_SKIPPED_OTHER
    return _close_out.RESULT_TRANSPORT_FAILED
