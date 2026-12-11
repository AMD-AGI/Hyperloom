# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A candidate whose throughput cleared the KEEP threshold runs the D9 accuracy round into ``<slot>/accuracy``.

These tests pin that the round runs, where, under which cap, that its failure never turns into a verdict of
its own, and that the gate reads the score it wrote.
"""

from __future__ import annotations

from pathlib import Path


from hyperloom.rounds.grid.grid_base import VARIANT_CONFIG_FILE, variant_config_of

_AGENTX = "agentx"


def test_a_grid_rounds_point_is_the_variant_config_beside_its_workspace(tmp_path) -> None:
    workspace = tmp_path / "variant_00_x" / "suite_run_0"

    assert variant_config_of(str(workspace)) == tmp_path / "variant_00_x" / VARIANT_CONFIG_FILE


_PATCH = """\
diff --git a/src.py b/src.py
index 0000000..1111111 100644
--- a/src.py
+++ b/src.py
@@ -1,2 +1,2 @@
 def f():
-    return 1
+    return 2
"""
_SPECIALIST = "t-spec-acc"


def _enablement_bench(slot: Path, *, served: bool) -> dict:
    return {
        "status": "succeeded" if served else "failed",
        "output_throughput": 137.0 if served else 0.0,
        "completed_requests": 12 if served else 0,
        "workspace": str(slot / "benchmark_1"),
        "materialized_config": "",
        "effective_config": {},
    }
