# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What the harness reads beside a reading and a change (arbor/policy/claude_loop.py): a per-GPU metric booked as
the server's total (``_per_gpu_mismatch``, ``_gpus_and_per_gpu``), and the files a turn wrote outside the git
workspace, which the critic is shown and the iteration keeps (``_out_of_tree_artifacts``,
``_render_out_of_tree_block``, ``_archive_out_of_tree``). On files in a temporary directory."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from arbor.policy import claude_loop

PER_GPU = {"unit": "tok/s/GPU"}


# ── a per-GPU metric booked as the total ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("doc,found", [
    ({"num_gpus": 8, "per_gpu": {"tput": 1000.0, "ttft": 12}}, (8, [1000.0, 12.0])),
    ({"num_gpus": 4, "results": {"summary": {"per_gpu": {"tput": 500}}}}, (4, [500.0])),    # nested
    ({"run": {"num_gpus": 2, "per_gpu": {"tput": 7.5}}}, (2, [7.5])),                     # both nested together
    ({"num_gpus": 8, "per_gpu": {"ok": True, "name": "x"}}, None),                          # no number in it
    ({"num_gpus": True, "per_gpu": {"tput": 1.0}}, None),                                  # a bool is no count
    ({"per_gpu": {"tput": 1.0}}, None),
    ([{"num_gpus": 8}], None),
])
def test_a_client_report_s_gpu_count_and_per_gpu_values_are_found_where_they_sit(doc, found):
    assert claude_loop._gpus_and_per_gpu(doc) == found


def test_the_search_for_a_report_s_block_stops_at_its_depth_limit():
    deep: dict = {"num_gpus": 2, "per_gpu": {"tput": 1.0}}
    for _ in range(7):
        deep = {"x": deep}
    assert claude_loop._gpus_and_per_gpu(deep) is None
    assert claude_loop._gpus_and_per_gpu(deep["x"]) == (2, [1.0])


def _report(iter_dir: Path, name: str, doc) -> None:
    (iter_dir / name).parent.mkdir(parents=True, exist_ok=True)
    (iter_dir / name).write_text(json.dumps(doc))


def test_a_per_gpu_metric_booked_as_the_server_s_total_is_named(tmp_path):
    _report(tmp_path, "client/report.json", {"num_gpus": 8, "per_gpu": {"tput": 1000.0}})
    why = claude_loop._per_gpu_mismatch(PER_GPU, "tput", {"tput": 8040.0}, tmp_path)
    assert why == ("the booked tput 8040.0 is the server's total, not per GPU: the client's report "
                   f"({Path('client/report.json')}) gives 8 GPUs and 1000.0 per GPU, and the pack's unit is tok/s/GPU")


@pytest.mark.parametrize("booked", [1000.0, 1049.0, 951.0])
def test_a_booked_value_within_5_percent_of_a_per_gpu_value_is_per_gpu(tmp_path, booked):
    _report(tmp_path, "r.json", {"num_gpus": 8, "per_gpu": {"tput": 1000.0}})
    assert claude_loop._per_gpu_mismatch(PER_GPU, "tput", {"tput": booked}, tmp_path) is None


@pytest.mark.parametrize("objective,bench,report", [
    ({"unit": "tok/s"}, {"tput": 8000.0}, {"num_gpus": 8, "per_gpu": {"tput": 1000.0}}),   # a total by its unit
    (PER_GPU, {"tput": 0}, {"num_gpus": 8, "per_gpu": {"tput": 0}}),
    (PER_GPU, {"tput": True}, {"num_gpus": 8, "per_gpu": {"tput": 1.0}}),
    (PER_GPU, {"tput": 1000.0}, {"num_gpus": 1, "per_gpu": {"tput": 1000.0}}),             # one GPU: the same
    (PER_GPU, {"tput": 7000.0}, {"num_gpus": 8, "per_gpu": {"tput": 1000.0}}),             # neither: not said
    (PER_GPU, {"tput": 8440.0}, {"num_gpus": 8, "per_gpu": {"tput": 1000.0}}),             # 5.5% off the total
    (None, {"tput": 8000.0}, {"num_gpus": 8, "per_gpu": {"tput": 1000.0}}),
])
def test_nothing_is_said_where_the_unit_the_value_or_the_count_rules_it_out(tmp_path, objective, bench, report):
    _report(tmp_path, "r.json", report)
    assert claude_loop._per_gpu_mismatch(objective, "tput", bench, tmp_path) is None


def test_a_booked_value_that_is_one_per_gpu_value_is_per_gpu_whatever_another_times_n_gives(tmp_path):
    _report(tmp_path, "r.json", {"num_gpus": 8, "per_gpu": {"tput": 1000.0, "ttft": 125.0}})     # 8 x 125 = 1000
    assert claude_loop._per_gpu_mismatch(PER_GPU, "tput", {"tput": 1000.0}, tmp_path) is None


def test_a_one_gpu_report_says_nothing_and_a_later_report_is_still_read(tmp_path):
    _report(tmp_path, "a.json", {"num_gpus": 1, "per_gpu": {"tput": 8000.0}})
    _report(tmp_path, "b.json", {"num_gpus": 8, "per_gpu": {"tput": 1000.0}})
    assert "(b.json) gives 8 GPUs" in claude_loop._per_gpu_mismatch(PER_GPU, "tput", {"tput": 8000.0}, tmp_path)


def test_the_bench_s_own_output_a_broken_file_and_a_large_file_are_not_read_as_reports(tmp_path, monkeypatch):
    _report(tmp_path, "bench_output.json", {"num_gpus": 8, "per_gpu": {"tput": 1000.0}})
    (tmp_path / "broken.json").write_text("{not json")
    assert claude_loop._per_gpu_mismatch(PER_GPU, "tput", {"tput": 8000.0}, tmp_path) is None
    _report(tmp_path, "big.json", {"num_gpus": 8, "per_gpu": {"tput": 1000.0}})
    monkeypatch.setattr(claude_loop.evidence, "PER_GPU_REPORT_MAX_BYTES", 10)
    assert claude_loop._per_gpu_mismatch(PER_GPU, "tput", {"tput": 8000.0}, tmp_path) is None
    monkeypatch.setattr(claude_loop.evidence, "PER_GPU_REPORT_MAX_BYTES", 10_000)
    assert claude_loop._per_gpu_mismatch(PER_GPU, "tput", {"tput": 8000.0}, tmp_path) is not None


# ── what a turn wrote outside the workspace ──────────────────────────────────────────────────────────────────────

def _pack(tmp_path: Path) -> Path:
    pack = tmp_path / "pack"
    for rel, text in (("eval/sweep.py", "print('x')\n" * 200), ("knowledge/notes.md", "# notes\n"),
                      ("eval/data.bin", "\x00\x01"), ("eval/__pycache__/sweep.cpython-312.pyc", "pyc"),
                      ("validator/bench.sh", "echo\n"), ("eval/old.txt", "old\n")):
        (pack / rel).parent.mkdir(parents=True, exist_ok=True)
        (pack / rel).write_text(text)
    os.utime(pack / "eval" / "old.txt", (1000, 1000))
    return pack


def test_the_files_written_this_iteration_under_eval_and_knowledge_are_found(tmp_path):
    pack = _pack(tmp_path)
    found = claude_loop._out_of_tree_artifacts(pack, since_ts=2000)
    assert [p.relative_to(pack).as_posix() for p, _ in found] == ["eval/data.bin", "eval/sweep.py",
                                                                  "knowledge/notes.md"]
    assert {p.name: n for p, n in found}["notes.md"] == 8
    assert claude_loop._out_of_tree_artifacts(tmp_path / "nowhere", since_ts=0) == []


def test_at_most_25_files_are_listed(tmp_path):
    for k in range(30):
        (tmp_path / "eval").mkdir(exist_ok=True)
        (tmp_path / "eval" / f"f{k:02d}.txt").write_text("x")
    assert len(claude_loop._out_of_tree_artifacts(tmp_path, since_ts=0)) == claude_loop.MAX_OUT_OF_TREE_ARTIFACTS == 25


def test_the_critic_is_told_the_files_are_the_deliverable_with_the_head_of_each_text(tmp_path):
    pack = _pack(tmp_path)
    found = claude_loop._out_of_tree_artifacts(pack, since_ts=2000)
    block = claude_loop._render_out_of_tree_block(found, pack)
    assert block.startswith("### Out-of-tree artifacts written this iteration\n\n")
    assert "absent from the diff below BY DESIGN" in block
    assert f"- `{Path('eval/sweep.py')}` (2200 bytes)" in block and f"- `{Path('eval/data.bin')}` (2 bytes)" in block
    assert block.count("```") == 4, "a head for the .py and the .md only"
    assert "print('x')\n" * 109 in block and "print('x')\n" * 110 not in block, "the head is 1200 characters"
    assert claude_loop._render_out_of_tree_block([], pack) == ""


def test_the_iteration_keeps_its_own_copy_of_each_file(tmp_path):
    pack = _pack(tmp_path)
    found = claude_loop._out_of_tree_artifacts(pack, since_ts=2000)
    elsewhere = tmp_path / "elsewhere.txt"
    elsewhere.write_text("e")
    gone = pack / "eval" / "gone.txt"
    it = tmp_path / "iter_3"
    assert claude_loop._archive_out_of_tree([*found, (elsewhere, 1), (gone, 1)], pack, it) == 4
    assert (it / "artifacts" / "eval" / "sweep.py").read_text() == "print('x')\n" * 200
    assert (it / "artifacts" / "knowledge" / "notes.md").exists() and (it / "artifacts" / "elsewhere.txt").exists()
    assert not (it / "artifacts" / "eval" / "gone.txt").exists(), "one that cannot be read is skipped"
