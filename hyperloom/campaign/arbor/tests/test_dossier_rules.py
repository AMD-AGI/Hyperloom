# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""check-dossier.py's part-4 check: a whole dossier names the benchmark's rules a change could break."""

from __future__ import annotations

import importlib.util
from pathlib import Path

CHECK = Path(__file__).resolve().parents[2] / ".claude" / "skills" / "dossier-v1" / "check-dossier.py"


def _check():
    spec = importlib.util.spec_from_file_location("check_dossier", CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RULES = """# 4. Optimization target

Output throughput at concurrency 64, as the host measures it.

## The benchmark's rules

| Rule | Source | Checked by |
| --- | --- | --- |
| ISL 1024, OSL 1024 and concurrency 64 are fixed | Host rule (MB) | the host's gate |
| GSM8K at least 0.5, at most 0.05 under the root's | Host rule (MB) | the host's confirm test |

## Pareto results

Reported per point.
"""


def test_a_part_4_with_the_rules_table_passes(tmp_path):
    (tmp_path / "04-target.md").write_text(RULES)

    row = _check().check_rules(str(tmp_path / "04-target.md"))

    assert row["ok"] and row["why"] == "2 rules"


def test_a_part_4_without_the_heading_or_without_a_rule_fails(tmp_path):
    bare = tmp_path / "bare.md"
    bare.write_text("# 4. Optimization target\n\nOutput throughput.\n")
    empty = tmp_path / "empty.md"
    empty.write_text("# 4. Target\n\n## The benchmark's rules\n\n| Rule | Source | Checked by |\n| --- | --- | --- |\n")
    check = _check()

    rows = [check.check_rules(str(bare)), check.check_rules(str(empty)), check.check_rules("")]

    assert [row["ok"] for row in rows] == [False, False, False]
    assert [row["why"] for row in rows] == [
        "no `## The benchmark's rules` heading",
        "the rules table lists no rule",
        "no part 4",
    ]
