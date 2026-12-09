# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Behavior-lock tests for ``run_grid``: variant-boundary progress, ``keep_going_on_failure`` asymmetry, and
auto-warmup teardown timing.
"""

from __future__ import annotations

import asyncio
import subprocess
from unittest.mock import patch

import pytest

from hyperloom.orchestrator.actions.executors.grid import _grid_runner as gr
from hyperloom.orchestrator.actions.executors.grid._grid_runner import (
    GridVariant,
    run_grid,
    GridLaunch,
    GridRecipe,
)
from hyperloom.inference_optimizer.trace.task_progress import progress_scope

from hyperloom.orchestrator.actions.executors.workload._workload_envs import BenchmarkTarget


# Variant-boundary progress matrix


# keep_going_on_failure asymmetry


# aborting a variant mid-grid


# auto-warmup teardown timing


# the server inference_suite records in a variant's slot


@pytest.fixture
def client_servers():
    """Stand-ins for the server recorded in a variant's slot; whatever the run leaves of them dies at teardown."""
    servers: list[subprocess.Popen] = []
    yield servers
    for server in servers:
        if server.poll() is None:
            server.kill()
        server.wait(timeout=5)


# Per-variant progress heartbeat


class TestVariantHeartbeat:
    """A grid that runs for hours must be distinguishable from one that hung."""

    def _run_capture_progress(self, run_side_effect, base, out, *, grid_n=2, notes=None, sink=None):
        notes = [] if notes is None else notes

        async def _collect(**note):
            notes.append(note)

        with (
            progress_scope(sink or _collect),
            patch(
                "hyperloom.orchestrator.actions.executors.grid._grid_runner.run_with_session_kill",
                side_effect=run_side_effect,
            ),
        ):
            results = asyncio.run(
                run_grid(
                    grid=[GridVariant(name=f"c{i}") for i in range(grid_n)],
                    output_root=out,
                    recipe=GridRecipe(base_yaml_path=base, target=BenchmarkTarget(gpu_type="mi300x")),
                    launch=GridLaunch(),
                )
            )
        return results, notes

    def test_the_note_names_the_variant_that_ran_not_the_last_row(self):
        """The tail of ``results`` is not always the variant that just reported."""
        grid = [GridVariant(name=f"c{i}") for i in range(3)]
        stopped = gr.VariantResult(
            name="c0",
            extra_server_args="",
            extra_envs={},
            status="skipped",
            error_class="orchestrator_cancelled",
        )
        never_ran = [
            gr.VariantResult(
                name=variant.name,
                extra_server_args="",
                extra_envs={},
                status="not_run",
            )
            for variant in grid[1:]
        ]

        assert gr._variant_progress_note(grid, [stopped, *never_ran], 0) == {
            "unit": "variant",
            "label": "c0",
            "index": 1,
            "total": 3,
            "status": "skipped",
            "output_throughput": None,
        }
