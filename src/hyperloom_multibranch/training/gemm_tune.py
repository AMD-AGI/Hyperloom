# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``gemm_tune`` tool of a training session: the GEMMs of a candidate's training run tuned on the idle node.

Most of a training step's GPU time is GEMMs, and hipBLASLt picks each one's kernel by a heuristic. Its runtime tuning
benchmarks the kernels that can run a GEMM shape the first time a process meets it and records the fastest in a table;
a run with ``HIPBLASLT_TUNING_MODE=cache`` and the table replays those winners. The tool runs the candidate (its parent's
recipe with the delta applied, staged as a test's is) for a few iterations with tuning on, in the bench script's
``gemm_tune`` mode, on every card of the session's node in an idle slot (:mod:`.idle_runs`). The session keeps one
table on the node, named after the session: a row is one GEMM problem's winner on this GPU and library build, whatever
recipe met it, so a tuning a test stopped resumes where it was and a tuning of another candidate (an attention change,
a micro batch) benchmarks only the shapes the table lacks. The result is the whole table; a candidate uses it as a file
in its tree that its environment names, and is judged as any other change.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from hyperloom.contracts.recipe import RecipeError
from hyperloom_multibranch.toolbox.analysis import GEMM_TUNE_DELTA, GEMM_TUNE_PARENT, GEMM_TUNE_TOOL
from hyperloom_multibranch.toolbox.tools.base import InvalidRequest, ToolFailure, ToolOutput, ToolRequest
from hyperloom_multibranch.training.idle_runs import Card, IdleRuns, run_log
from hyperloom_multibranch.training.kernel_check import PlanCandidate

TUNE_MODE = "gemm_tune"
TABLE_FILE = "tuned_gemm.txt"
#: The bench script's name of the table on the node, under its directory of tables.
TABLE_ENV = "HL_GEMM_TABLE"
#: How long one attempt may take: a search is capped at two minutes a shape (the bench script's default).
TIMEOUT_SEC = 120 * 60
OUTPUT_LINES = 40


class GemmTuneTool:
    """Tunes the GEMMs of a candidate's training run on every card of an idle node."""

    name = GEMM_TUNE_TOOL

    def __init__(self, plan: PlanCandidate, runs: IdleRuns) -> None:
        self._plan = plan
        self._runs = runs

    def validate(self, request: ToolRequest) -> None:
        if not isinstance(request.params.get(GEMM_TUNE_PARENT), str):
            raise InvalidRequest(f"{GEMM_TUNE_TOOL} needs the candidate's {GEMM_TUNE_PARENT}")

    async def run(self, request: ToolRequest, workdir: Path) -> ToolOutput:
        params = request.params
        try:
            job = await self._plan(params[GEMM_TUNE_PARENT], params.get(GEMM_TUNE_DELTA) or {})
        except RecipeError as error:
            raise ToolFailure(f"the candidate cannot be planned: {error}") from error
        envs = {**job.envs, TABLE_ENV: self._runs.setup.toolbox_dir.parent.name}

        async def tune(card: Card):
            await self._runs.stage(card, job.patches)
            return await self._runs.run(card, 0, TUNE_MODE, job.args, envs, TIMEOUT_SEC)

        outcome = await self._runs.on_cards(workdir.name, tune, self._runs.cards)
        if outcome.lost:
            raise ToolFailure(f"the tuning run was lost: {outcome.lost}")
        table = outcome.out_dir / TABLE_FILE if outcome.out_dir is not None else None
        tail = run_log(outcome).splitlines()[-OUTPUT_LINES:]
        if outcome.exit_code != 0 or table is None or not table.is_file():
            raise ToolFailure(f"the tuning run failed (exit {outcome.exit_code}): {' | '.join(tail[-5:])}")
        workdir.mkdir(parents=True, exist_ok=True)
        kept = workdir / TABLE_FILE
        shutil.copyfile(table, kept)
        shapes = len(table_rows(kept.read_text()))
        result: dict[str, Any] = {"table": str(kept), "shapes": shapes, "output_tail": tail}
        return ToolOutput(result, f"{shapes} GEMM shapes in the session's table {kept}", ok=shapes > 0)


def table_rows(text: str) -> list[str]:
    """The rows of a hipBLASLt tuning table, one per tuned shape: the lines that start with their schema version (the
    library's version and the column names come before each one)."""

    return [line for line in text.splitlines() if line.split(",", 1)[0].isdigit()]


__all__ = ["GemmTuneTool", "table_rows"]
