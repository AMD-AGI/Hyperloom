# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The baseline of the node a resumed session runs on.

A resume skips PRELUDE and judges every new test against a value an earlier leg recorded: a merge test against the
integration head's, a new branch's first test against the commit it opens on, and every gain over the root's baseline.
A value is a node's. Where the session's tests run on the cards of the machine that submits them, a leg on another
node would judge its tests on the difference between two nodes, and the bar, read from how far the root's tests lay
apart, would be the other node's too.

:class:`NodeBaseline` measures again, on the node the session now runs on, the two commits a resumed session's next
tests are judged against:

- the root, with the root tests the rule asks for, which the gate anchors as it anchored PRELUDE's: the session's
  baseline and its bar are this node's from then on;
- the integration head, where a merge moved it off the root, with one test of the head as it stands, judged as any
  test is, its confirming retest included: what the judgement records becomes the head's recorded value.

It measures no other commit. A resume opens its branches on the integration head, so no test of the new leg has
another parent; FINAL reads a candidate whose value another node recorded as it reads the root, for what its
reproduction measures here.

The caller asks :func:`~hyperloom.toolbox.resume_guard.check_local_baseline` whether this is needed, runs it before
anything is judged, and records where the baseline now is.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.records import BaselineRecord, RecordedValue
from hyperloom.contracts.gate import NotMeasured
from hyperloom.contracts.measurement import Purpose, TestKind
from hyperloom.contracts.repo import ExperimentRepo
from hyperloom.contracts.toolbox import RequestRejected
from hyperloom.scheduling.decisions import Decision, DecisionKind, DecisionLog
from hyperloom.session.requests import SessionChecks, integration_test_request

#: The reason of the decision a baseline measured again is recorded with; PRELUDE's own keeps its reason.
BASELINE_MEASURED_AGAIN = "baseline measured again on this node"


class NodeBaselineFailed(RuntimeError):
    """The baseline could not be measured on this node: the session judges nothing here."""


@dataclass(frozen=True)
class NodeBaselineResult:
    """What was measured again: the root's ``baseline``, and the integration ``head``'s value, ``None`` where the head
    is the root."""

    baseline: BaselineRecord
    head: RecordedValue | None = None


class NodeBaseline:
    """Measures the root and the integration head again through the session's own tests and gate."""

    def __init__(self, checks: SessionChecks, repo: ExperimentRepo, decisions: DecisionLog) -> None:
        self._tests = checks.tests
        self._gate = checks.gate
        self._repo = repo
        self._decisions = decisions

    async def measure(self, root: str) -> NodeBaselineResult:
        """Measure ``root`` as a baseline, then the integration head where it is not ``root``; what was recorded.

        The root comes first: the head is judged with the root's values at hand, and they must be this node's.

        Raises:
            NodeBaselineFailed: The toolbox refused a test, which takes back the root tests accepted before it, or
                the tests gave the gate nothing to record. Whatever was recorded before the failure stays: a root
                whose baseline is this node's and a head whose value is not is the state a second call mends.
        """

        baseline = await self._root(root)
        head = await self._repo.head(INTEGRATION_BRANCH)
        value = None if head == root else await self._head(head)
        detail: dict[str, object] = {"root": root, "request_ids": list(baseline.request_ids)}
        if value is not None:
            detail.update(head=head, head_request_ids=list(value.request_ids))
        self._decisions.record(Decision(DecisionKind.PRELUDE, BASELINE_MEASURED_AGAIN, INTEGRATION_BRANCH, detail))
        return NodeBaselineResult(baseline, value)

    async def _root(self, root: str) -> BaselineRecord:
        request = integration_test_request(TestKind.TEST, Purpose.BASELINE, root)
        request_ids: list[str] = []
        try:
            for _ in range(await self._gate.baseline_test_count()):
                request_ids.append(await self._tests.submit(request))
            return await self._gate.establish_baseline(root, request_ids)
        except RequestRejected as exc:
            await self._withdraw(request_ids)
            raise NodeBaselineFailed(f"the toolbox refused a root test: {exc}") from exc
        except NotMeasured as exc:
            raise NodeBaselineFailed(f"the root's tests anchor nothing on this node: {exc}") from exc
        except asyncio.CancelledError:
            await asyncio.shield(self._withdraw(request_ids))
            raise

    async def _head(self, head: str) -> RecordedValue:
        request = integration_test_request(TestKind.TEST, Purpose.INTEGRATION, head)
        try:
            return await self._tests.judged(request, self._gate.remeasure)
        except RequestRejected as exc:
            raise NodeBaselineFailed(f"the toolbox refused the test of the integration head: {exc}") from exc
        except NotMeasured as exc:
            raise NodeBaselineFailed(f"the integration head did not measure on this node: {exc}") from exc

    async def _withdraw(self, request_ids: list[str]) -> None:
        for request_id in request_ids:
            await self._tests.withdraw(request_id)


__all__ = ["BASELINE_MEASURED_AGAIN", "NodeBaseline", "NodeBaselineFailed", "NodeBaselineResult"]
