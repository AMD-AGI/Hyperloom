# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Measuring the root for a baseline: PRELUDE's, and the one of the node a resumed session moved to."""

from __future__ import annotations

import asyncio

from hyperloom.contracts.blackboard.records import BaselineRecord
from hyperloom.contracts.gate import SessionGate
from hyperloom.contracts.measurement import Purpose, TestKind
from hyperloom.session.requests import SessionTests, integration_test_request

__all__ = ["measure_root"]


async def measure_root(tests: SessionTests, gate: SessionGate, root: str) -> BaselineRecord:
    """Measure ``root`` until ``gate`` has the root tests its baseline takes, and have it anchor them. Each test starts
    once the one before it ended, so what slows the machine down for a while slows one of them and the others show it.

    Raises ``RequestRejected`` when the toolbox refuses a root test and ``NotMeasured`` when they anchor nothing; a
    cancelled call takes the test it waits for back."""

    request = integration_test_request(TestKind.TEST, Purpose.BASELINE, root)
    asked = [await tests.submit(request)]
    try:
        while not await gate.baseline_settled(asked):
            asked.append(await tests.submit(request))
        return await gate.establish_baseline(root, asked)
    except asyncio.CancelledError:
        await asyncio.shield(tests.withdraw(asked[-1]))
        raise
