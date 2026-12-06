# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``gpu_run`` tool of a training session: a specialist's own command on one card while the node runs no test.

Kernel work needs short experiments a measured test is too coarse and too dear for: a microbenchmark of a kernel at the
recipe's shapes, a profiler over one op, a sweep of tile sizes. The command runs from the root of the candidate's tree
(its parent's recipe with the delta applied, staged as a test's is) with the candidate's Primus-Turbo first on
``PYTHONPATH`` (the bench script's ``run`` mode), on one card of the session's node, in an idle slot
(:mod:`.idle_runs`); what it writes to ``$RGPU_OUT`` and the end of its output come back to the specialist. A test that
arrives stops it and it runs again from the start in the next idle slot, so a command should be short and repeatable.
Nothing it measures is judged: only a submitted test is.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hyperloom.contracts.recipe import RecipeError
from hyperloom_multibranch.toolbox.analysis import (
    GPU_RUN_COMMAND,
    GPU_RUN_DELTA,
    GPU_RUN_PARENT,
    GPU_RUN_TIMEOUT,
    GPU_RUN_TOOL,
)
from hyperloom_multibranch.toolbox.tools.base import InvalidRequest, ToolFailure, ToolOutput, ToolRequest
from hyperloom_multibranch.training.idle_runs import Card, IdleRuns, run_log
from hyperloom_multibranch.training.kernel_check import PlanCandidate

#: Where the command is written in the staged tree, and what the bench script's run mode is called.
COMMAND_FILE = ".hl-run/command.sh"
RUN_MODE = "run"
OUTPUT_LINES = 80
#: rgpu's own lines in a run's console output, which are not the command's.
RGPU_LINE = "[rgpu]"


class GpuRunTool:
    """Runs a specialist's command in a candidate's tree on a card of an idle node."""

    name = GPU_RUN_TOOL

    def __init__(self, plan: PlanCandidate, runs: IdleRuns) -> None:
        self._plan = plan
        self._runs = runs

    def validate(self, request: ToolRequest) -> None:
        if not isinstance(request.params.get(GPU_RUN_COMMAND), str):
            raise InvalidRequest(f"{GPU_RUN_TOOL} needs the {GPU_RUN_COMMAND} to run")

    async def run(self, request: ToolRequest, workdir: Path) -> ToolOutput:
        params = request.params
        try:
            job = await self._plan(params[GPU_RUN_PARENT], params.get(GPU_RUN_DELTA) or {})
        except RecipeError as error:
            raise ToolFailure(f"the candidate cannot be planned: {error}") from error
        command, timeout = params[GPU_RUN_COMMAND], int(params[GPU_RUN_TIMEOUT]) * 60

        async def run_command(card: Card):
            await self._runs.stage(card, job.patches)
            script = card.staging / COMMAND_FILE
            script.parent.mkdir(parents=True, exist_ok=True)
            script.write_text(command + "\n")
            return await self._runs.run(card, 0, RUN_MODE, (COMMAND_FILE,), dict(job.envs), timeout), card.number

        outcome, number = await self._runs.on_cards(workdir.name, run_command)
        if outcome.lost:
            raise ToolFailure(f"the run was lost: {outcome.lost}")
        kept = workdir / "out"
        written: list[str] = []
        if outcome.out_dir is not None and outcome.out_dir.is_dir():
            for path in sorted(outcome.out_dir.rglob("*")):
                if path.is_file() and path.name != "output.log":
                    target = kept / path.relative_to(outcome.out_dir)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(path.read_bytes())
                    written.append(str(target.relative_to(kept)))
        tail = [line for line in run_log(outcome).splitlines() if not line.startswith(RGPU_LINE)][-OUTPUT_LINES:]
        result: dict[str, Any] = {
            "exit_code": outcome.exit_code,
            "card": number,
            "output_tail": tail,
            "files": written,
            "output_dir": str(kept),
        }
        summary = f"exit {outcome.exit_code} on card {number}" + (f"; {tail[-1][:200]}" if tail else "")
        return ToolOutput(result, summary, ok=outcome.exit_code == 0)


__all__ = ["COMMAND_FILE", "GpuRunTool"]
