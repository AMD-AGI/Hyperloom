# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The golden-acceptance lookup of a session, for the model its frozen base launch names."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from inference_suite import GoldenLookupError, SourceGolden, candidate_golden

from hyperloom.launch.session_base import frozen_base
from hyperloom.rounds.spec_decode_golden import GoldenLookup
from hyperloom.rounds.suite.rounds import staged_tool_cache


def session_golden_lookup(session_dir: Path | None, framework: str) -> GoldenLookup:
    """The lookup a candidate of the session at ``session_dir`` is graded with: the model its frozen base was resolved
    for, on ``framework``, from the staged InferenceX. The base is read when a draft is first looked up."""

    def answer(argv: Sequence[str]) -> SourceGolden | None:
        frozen = None if session_dir is None else frozen_base(Path(session_dir))
        if frozen is None:
            raise GoldenLookupError(f"the session {session_dir} froze no base launch to name its model")
        return candidate_golden(staged_tool_cache(), framework, frozen.launch.query.model_id, argv)

    return GoldenLookup(framework, answer)
