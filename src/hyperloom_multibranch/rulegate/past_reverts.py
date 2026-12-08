# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The explores earlier sessions measured as no faster than their parent, so a later session does not measure them again.

The rule gate files each explore it records only for speed in the measurement store
(:mod:`hyperloom.common.measurement_store`, on with ``HYPERLOOM_MEASUREMENT_STORE``), and acceptance refuses an explore
filed there before it is queued. A key holds everything two verdicts have to share to be the same verdict:

* the session's conditions: the workload as the run names it and the digest of its frozen base launch (model,
  topology, server arguments and environment, client);
* the digest of the parent's recipe and of the candidate's, which name the image, the component pins, the patches, the
  kernels and the launch;
* the request's concurrency and attachments.

A session draws its bar from the spread of its own baselines, so a gain below one session's bar may clear another's.
Every bar is above 0, so only a judgement at or below 0 is a revert under any of them, and only such a judgement is
filed. It is filed only when every refusal it carries is one of the rules' speed gates and its accuracy did not fail:
a defect, a pair that did not measure the same work, a checkpoint that stopped the test early or a correctness fix is
measured again.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from hyperloom.common import measurement_store
from hyperloom.contracts.measurement import TestRequest
from hyperloom.contracts.recipe import Recipe, apply
from hyperloom_multibranch.contracts.judgement import AccuracyVerdict, Judgement
from hyperloom_multibranch.rulegate import agentx, inferencex

#: The refusals that say only that a candidate is not faster than its parent, under either rule.
SPEED_GATES = inferencex.SPEED_GATES | agentx.SPEED_GATES


def reverted_for_speed(judgement: Judgement) -> bool:
    """Whether every session would revert ``judgement``'s candidate: no faster than its parent, and refused for speed
    alone."""
    return (
        judgement.gain_pct <= 0
        and set(judgement.refused_by) <= SPEED_GATES
        and judgement.accuracy is not AccuracyVerdict.FAILED
        and not judgement.fixes_correctness
    )


@dataclass(frozen=True)
class PastReverts:
    """The store as one session files and reads it; ``conditions`` are what the session measures every test under."""

    session_id: str
    conditions: Mapping[str, Any]

    def _identity(self, request: TestRequest, parent: Recipe) -> dict[str, Any]:
        return {
            "conditions": dict(self.conditions),
            "parent_recipe": parent.digest(),
            "candidate_recipe": apply(parent, request.delta).digest(),
            "concurrency": list(request.concurrency),
            "attachments": [attachment.to_document() for attachment in request.attachments],
        }

    def find(self, request: TestRequest, parent: Recipe) -> Mapping[str, Any] | None:
        """The fresh record of ``request``'s change on ``parent`` an earlier judgement filed, or ``None``. Blocks."""
        return measurement_store.lookup_revert(measurement_store.measurement_key(self._identity(request, parent)))

    def record(self, request: TestRequest, judgement: Judgement, parent: Recipe) -> None:
        """File ``request``'s change on ``parent`` as reverted by ``judgement``; a later filing replaces it. Blocks."""
        identity = self._identity(request, parent)
        fields = {
            "session_id": self.session_id,
            "request_id": request.request_id,
            "branch": request.branch,
            "verdict": judgement.verdict.value,
            "gain_pct": judgement.gain_pct,
            "threshold_pct": judgement.threshold_pct,
        }
        measurement_store.record_revert(measurement_store.measurement_key(identity), identity, fields)


__all__ = ["SPEED_GATES", "PastReverts", "reverted_for_speed"]
