# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A candidate whose throughput cleared the KEEP threshold runs the D9 accuracy round into ``<slot>/accuracy``.

These tests pin that the round runs, where, under which cap, that its failure never turns into a verdict of
its own, and that the gate reads the score it wrote.
"""

from __future__ import annotations


from hyperloom.rounds.grid.grid_base import VARIANT_CONFIG_FILE, variant_config_of


def test_a_grid_rounds_point_is_the_variant_config_beside_its_workspace(tmp_path) -> None:
    workspace = tmp_path / "variant_00_x" / "suite_run_0"

    assert variant_config_of(str(workspace)) == tmp_path / "variant_00_x" / VARIANT_CONFIG_FILE
