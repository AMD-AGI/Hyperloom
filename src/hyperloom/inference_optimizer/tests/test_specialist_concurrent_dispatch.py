# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PR-A3 (Arbor-into-Hyperloom): multi-emit concurrent specialist dispatch."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest


async def _pump_until_drained(coord) -> None:
    """Pump until nothing is queued or in flight; each pump returns on its first completion."""
    while await coord.tasks.queued() or coord.dispatcher._inflight_actions:
        await coord.dispatcher.pump_dispatcher_once()


class _ConcurrencyProbe:
    """Captures per-task entry/exit times to detect actual parallelism."""

    def __init__(
        self, sleep_seconds: float = 0.2, *, expected_concurrency: int | None = None, wait_timeout: float = 10.0
    ):
        self.sleep_seconds = sleep_seconds
        self.expected_concurrency = expected_concurrency
        self.wait_timeout = wait_timeout
        self.entries: list[tuple[str, float]] = []
        self.exits: list[tuple[str, float]] = []
        self.gpu_ids_by_task: dict[str, list[int]] = {}
        self._lock = asyncio.Lock()
        self._wave_ready = asyncio.Event()
        self._wave_entries = 0

    async def __call__(self, ctx) -> dict:
        async with self._lock:
            self.entries.append((ctx.task.task_id, time.monotonic()))
            self.gpu_ids_by_task[ctx.task.task_id] = list((ctx.extra or {}).get("gpu_ids") or [])
            wave_ready = self._wave_ready
            if self.expected_concurrency is not None:
                self._wave_entries += 1
                if self._wave_entries == self.expected_concurrency:
                    wave_ready.set()
                    self._wave_ready = asyncio.Event()
                    self._wave_entries = 0
        if self.expected_concurrency is not None:
            await asyncio.wait_for(wave_ready.wait(), timeout=self.wait_timeout)
        await asyncio.sleep(self.sleep_seconds)
        async with self._lock:
            self.exits.append((ctx.task.task_id, time.monotonic()))
        return {
            "runner_status": "succeeded",
            "task_id": ctx.task.task_id,
            "domain": "serving_specialist",
            "gap_canonical_id": ctx.task.params.get("gap_canonical_id", ""),
            "specialist_done": {
                "gap_canonical_id": ctx.task.params.get("gap_canonical_id", ""),
                "domain": "serving_specialist",
                "proposal_set": [],
                "summary": "concurrency-probe noop",
                "reason": "test",
                "confidence": 0.0,
                "new_findings": [],
                "residual_questions": [],
            },
            "workspace": "",
            "transcript_path": "",
            "done_path": "",
            "error": None,
            "notes": [],
        }


def _max_concurrent(entries: list[tuple[str, float]], exits: list[tuple[str, float]]) -> int:
    """Compute peak concurrency from entry/exit timestamps."""
    events: list[tuple[float, int]] = []
    for _, t in entries:
        events.append((t, 1))
    for _, t in exits:
        events.append((t, -1))
    events.sort()
    peak = 0
    cur = 0
    for _, delta in events:
        cur += delta
        peak = max(peak, cur)
    return peak


@pytest.mark.asyncio
@pytest.mark.parametrize("participants, capacity", [(3, 3), (4, 1)], ids=["missing-participant", "serial"])
async def test_concurrency_probe_rejects_insufficient_concurrency(participants: int, capacity: int):
    probe = _ConcurrencyProbe(sleep_seconds=0, expected_concurrency=4, wait_timeout=0.05)
    slots = asyncio.Semaphore(capacity)

    async def _run(index):
        async with slots:
            ctx = SimpleNamespace(task=SimpleNamespace(task_id=str(index), params={}), extra={})
            return await probe(ctx)

    tasks = [asyncio.create_task(_run(i)) for i in range(participants)]
    try:
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=10)
        assert sum(isinstance(result, asyncio.TimeoutError) for result in results) == 3
        assert len(probe.entries) == participants
        assert len(probe.exits) == participants - 3
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_concurrency_probe_requires_a_fresh_second_wave():
    probe = _ConcurrencyProbe(sleep_seconds=0.01, expected_concurrency=2)
    contexts = [SimpleNamespace(task=SimpleNamespace(task_id=str(i), params={}), extra={}) for i in range(4)]
    tasks = [asyncio.create_task(probe(ctx)) for ctx in contexts[:2]]
    try:
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=10)
        tasks.append(asyncio.create_task(probe(contexts[2])))
        await asyncio.sleep(0.4)
        assert len(probe.exits) == 2
        tasks.append(asyncio.create_task(probe(contexts[3])))
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=10)
        assert len(probe.entries) == len(probe.exits) == 4
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
