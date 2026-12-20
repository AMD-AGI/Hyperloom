# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""dossier:directions' image_drift.py: newer tags of the image's own line, what they changed in a served package, and
where that meets the campaign's kept patch (.claude/skills/dossier/directions/scripts/image_drift.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / ".claude/skills/dossier/directions/scripts/image_drift.py"


def _module():
    spec = importlib.util.spec_from_file_location("image_drift", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_newer_tags_of_the_line_are_marked():
    m = _module()
    assert m.split_image("vllm/vllm-openai-rocm:line-1111aaa@sha256:aaaa") == ("vllm/vllm-openai-rocm",
                                                                                   "line-1111aaa")
    with pytest.raises(SystemExit):
        m.split_image("localhost:5000/img")
    hub = [{"name": "line-2222bbb", "last_updated": "2026-11-23T03:31:00Z", "digest": "sha256:bbbb"},
           {"name": "line-1111aaa", "last_updated": "2026-11-15T09:46:00Z", "digest": "sha256:aaaa"},
           {"name": "line-0000ccc", "last_updated": "2026-11-13T07:30:00Z"},
           {"name": "glm-52-abc", "last_updated": "2026-11-24T00:00:00Z"}]
    rows = m.newer_tags(hub, "line-1111aaa", "line-")
    assert [(r["tag"], r["newer"], r["ours"]) for r in rows] == [
        ("line-2222bbb", True, False), ("line-1111aaa", False, True), ("line-0000ccc", False, False)]


def test_a_newer_image_meets_the_kept_tree_where_both_change_a_file(tmp_path):
    m = _module()
    for name, files in (("old", {"envs.py": "a", "v1/sched.py": "b", "same.py": "c", "gone.py": "d"}),
                        ("new", {"envs.py": "a2", "v1/sched.py": "b", "same.py": "c", "swa.py": "e"})):
        root = tmp_path / name / "vllm"
        for rel, text in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text)
        (root / "__pycache__").mkdir()
        (root / "__pycache__" / "x.pyc").write_bytes(b"0")
    old, new = m.manifest(str(tmp_path / "old"), "vllm"), m.manifest(str(tmp_path / "new"), "vllm")
    assert "x.pyc" not in str(old["files"])
    kept = m.kept_paths("diff --git a/vllm/envs.py b/vllm/envs.py\n+x\ndiff --git a/vllm/swa.py b/vllm/swa.py\n"
                        "diff --git a/vllm/ours.py b/vllm/ours.py\n", strip="vllm/")
    assert kept == {"envs.py", "swa.py", "ours.py"}
    d = m.compare(old, new, kept)
    assert d == {"added": ["swa.py"], "removed": ["gone.py"], "changed": ["envs.py"], "meets_kept": ["envs.py"],
                 "added_in_kept": ["swa.py"]}
    text = m.report(d, "old.json", "new.json", 10)
    assert text.index("## Where it meets the kept tree") < text.index("## Changed (1)")
    assert "- `swa.py` (added by both)" in text and "## Removed (1)" in text
    assert "Where it meets" not in m.report(m.compare(old, new), "a", "b", 10)
