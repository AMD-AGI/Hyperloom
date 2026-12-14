# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where the quality gate reads a round's eval."""

from __future__ import annotations

from pathlib import Path


def test_parse_quality_gate_paths(tmp_path: Path) -> None:
    from hyperloom.measure.tests.run_dirs import write_scriptable_run_dir
    from hyperloom.rounds import accuracy_gate as ag

    assert ag.parse_quality_gate(tmp_path)["quality_gate"] is None

    run_dir = tmp_path / "suite_run_0"
    run_dir.mkdir()
    (run_dir / "report.json").write_text("{not valid json", encoding="utf-8")
    res = ag.parse_quality_gate(tmp_path)
    assert res["quality_gate"] is None
    assert "parse error" in res["error"]

    write_scriptable_run_dir(run_dir, None)
    res2 = ag.parse_quality_gate(tmp_path)
    assert res2["quality_gate"] is None

    write_scriptable_run_dir(run_dir, {"passed": True})
    res3 = ag.parse_quality_gate(tmp_path)
    assert res3["quality_gate"] == {"passed": True}
