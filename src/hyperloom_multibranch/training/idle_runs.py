# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Runs of the bench script on cards of an idle node, for the tools specialists start beside the measured tests
(:mod:`.kernel_check`, :mod:`.gpu_run` on one card, :mod:`.gemm_tune` on all of them).

A run takes its cards from :class:`~.slots.NodeSlots`, stages the tree it needs in the directory of its first card and
runs in that card's own remote copy (``hyperloom-kc<card>``), so runs on different cards never share files. A test that
arrives stops it; the work then starts again from the beginning on the next cards lent, under a new tag (a transport
ends a tag it killed for good), and that attempt runs to its end (:class:`~.slots.NodeSlots` stops a job once).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from hyperloom.measure.compile import BlobStore
from hyperloom_multibranch.toolbox.tools.base import ToolFailure
from hyperloom_multibranch.training.executor import TrainingSetup
from hyperloom_multibranch.training.planner import PatchFile
from hyperloom_multibranch.training.slots import NodeSlots
from hyperloom_multibranch.training.staging import PatchDoesNotApply, stage_tree
from hyperloom_multibranch.training.transport import RGPU_TREE, RunOutcome, ScriptRun, Transport

T = TypeVar("T")


@dataclass(frozen=True)
class Card:
    """The cards held for one attempt of a tool's work: the first one's number, which names the directory its tree is
    staged in and its remote copy, the cards its runs see (``gpus``), and how its runs are tagged."""

    number: int
    staging: Path
    tag: str
    gpus: str


class IdleRuns:
    """Lends cards of an idle node to tools and runs the bench script on them."""

    def __init__(self, slots: NodeSlots, transport: Transport, setup: TrainingSetup, blobs: BlobStore) -> None:
        self._slots = slots
        self._transport = transport
        self._setup = setup
        self._blobs = blobs

    @property
    def setup(self) -> TrainingSetup:
        return self._setup

    @property
    def cards(self) -> int:
        return self._slots.cards

    async def on_cards(self, name: str, work: Callable[[Card], Awaitable[T]], count: int = 1) -> T:
        """``work`` done on ``count`` cards, from its start again if a test stops it (once: the second attempt runs to its
        end)."""

        attempt = 0
        while True:
            attempt += 1
            tag = f"{name}-{attempt}"
            stopped: list[bool] = []

            def stop(tag: str = tag, stopped: list[bool] = stopped) -> None:
                stopped.append(True)
                asyncio.get_running_loop().run_in_executor(None, self._kill_all, tag)

            numbers = await self._slots.take(stop if attempt == 1 else None, count)
            try:
                staging = self._setup.toolbox_dir / "idle-cards" / f"card{numbers[0]}"
                done = await work(Card(numbers[0], staging, tag, ",".join(map(str, numbers))))
            except asyncio.CancelledError:
                # The job was cancelled, not the run it waits on in a thread: end that run before its cards are lent.
                await asyncio.to_thread(self._kill_all, tag)
                raise
            finally:
                for number in numbers:
                    self._slots.give_back(number)
            if not stopped:
                return done

    def _kill_all(self, tag: str) -> None:
        for step in range(_STEPS):
            self._transport.kill(f"{tag}.{step}")

    async def stage(self, card: Card, patches: Sequence[PatchFile]) -> None:
        try:
            await asyncio.to_thread(stage_tree, self._setup.checkout, card.staging, tuple(patches), self._blobs)
        except PatchDoesNotApply as error:
            raise ToolFailure(f"the patches do not apply: {error}") from error

    async def run(
        self, card: Card, step: int, mode: str, args: Sequence[str], envs: dict[str, str], timeout_sec: int
    ) -> RunOutcome:
        """Step ``step`` of the card's work: the bench script in ``mode`` from the card's staged tree."""

        if not 0 <= step < _STEPS:
            raise ValueError(f"a card's work runs at most {_STEPS} steps")
        run = ScriptRun(
            mode,
            tuple(args),
            envs,
            timeout_sec,
            f"{card.tag}.{step}",
            gpus=card.gpus,
            tree=f"{RGPU_TREE}-kc{card.number}",
        )
        return await asyncio.to_thread(self._transport.run, card.staging, self._setup.bench_script, run)


#: The most runs one attempt makes on its card (a kernel check timed against its parent makes three).
_STEPS = 3


def run_log(outcome: RunOutcome) -> str:
    """The console output of a run: beside its outputs (rgpu) or among them (a local run)."""

    if outcome.out_dir is None:
        return ""
    for path in (outcome.out_dir / "output.log", outcome.out_dir.parent / "output.log"):
        if path.is_file():
            return path.read_text(errors="replace")
    return ""


__all__ = ["Card", "IdleRuns", "run_log"]
