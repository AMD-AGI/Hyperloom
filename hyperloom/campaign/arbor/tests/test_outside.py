# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Links that leave the served tree are recorded and rebuilt, never stored.

A campaign's landed.patch once held hundreds of links into AITER's install directory and none of the modules
(arbor/execute/outside.py). These run on a real git repository on @host: links like those, a
"JIT" that installs a module over a dangling link as AITER's atomic_copy does, and Arbor's own
commit, discard and patch paths over the result.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

from arbor.execute import outside
from arbor.execute.workspace import HOST, commit, save_landed_patch
from arbor.tests.test_component_mode import _commit, _git, _keep, _keep_world, _rev, _snap

MODULE = b"\x7fELF" + bytes(range(256)) * 8          # binary, as a JIT module is
REBUILT = b"\x7fELF" + bytes(range(255, -1, -1)) * 8  # the same module, built again


def _install(tmp_path: Path) -> Path:
    """AITER's install directory, outside the tree: one module there, one never built."""
    d = tmp_path / "dist-packages" / "aiter" / "jit"
    d.mkdir(parents=True)
    (d / "module_there.so").write_bytes(MODULE)
    (d.parent / "csrc").mkdir()
    return d


def _tree(tmp_path: Path) -> tuple[Path, Path]:
    """A served tree with those kinds of links, committed: (workspace, install dir)."""
    ws = tmp_path / "ws"
    ws.mkdir()
    for args in (("init", "-q"), ("config", "user.email", "t@t"), ("config", "user.name", "t")):
        _git(ws, *args)
    (ws / "serve.py").write_text("x = 1\n")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "template")
    jit = _install(tmp_path)
    links = {"arbor/aiter_jit/module_there.so": jit / "module_there.so",
             "arbor/aiter_jit/module_gone.so": jit / "module_gone.so",
             "arbor/aiter_meta/csrc": jit.parent / "csrc",
             "arbor/inside.py": "../serve.py",                 # stays in the tree
             "arbor/eval/probe.so": jit / "module_there.so"}  # scratch, never served
    for rel, target in links.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(str(target), p)
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "iter-1: the agent's JIT dir")
    return ws, jit


def _jit_builds(ws: Path, rel: str) -> None:
    """AITER's atomic_copy: a temporary file, then os.replace over the path (the link)."""
    tmp = ws / (rel + ".tmp")
    tmp.write_bytes(REBUILT)
    os.replace(tmp, ws / rel)


def _status(ws: Path) -> str:
    return subprocess.run(["git", "status", "--porcelain"], cwd=ws, check=True,
                          capture_output=True, text=True).stdout


def _mode(ws: Path, rel: str) -> str:
    out = subprocess.run(["git", "ls-tree", "HEAD", rel], cwd=ws, check=True,
                         capture_output=True, text=True).stdout
    return out.split()[0] if out else ""


def test_the_record_lists_only_links_that_leave_the_served_tree(tmp_path):
    ws, jit = _tree(tmp_path)
    doc = outside.record(HOST, str(ws), None, tmp_path / "outside.json")
    by = {e["path"]: e for e in doc["entries"]}
    assert set(by) == {"arbor/aiter_jit/module_there.so", "arbor/aiter_jit/module_gone.so",
                       "arbor/aiter_meta/csrc"}          # not the in-tree link, not scratch
    there, gone, src = (by["arbor/aiter_jit/module_there.so"],
                        by["arbor/aiter_jit/module_gone.so"], by["arbor/aiter_meta/csrc"])
    assert there["kind"] == "module" and there["present"] and there["served_by"] == "target"
    assert there["sha256"] == hashlib.sha256(MODULE).hexdigest() and there["size"] == len(MODULE)
    assert gone["kind"] == "module" and not gone["present"] and gone["in_tree"] == "link"
    assert gone["sha256"] is None and gone["target"] == str(jit / "module_gone.so")
    assert src["kind"] == "dir" and src["sha256"] is None
    assert doc["head"] == _rev(ws) and doc["counts"] == {
        "links": 3, "modules": 2, "rebuilt_in_tree": 0, "missing": 1}
    assert json.loads((tmp_path / "outside.json").read_text()) == doc
    assert not list(tmp_path.glob(".outside.json.tmp"))


def test_a_module_rebuilt_over_its_link_never_enters_a_commit_or_a_patch(tmp_path):
    ws, _ = _tree(tmp_path)
    assert outside.prepare(HOST, str(ws)) == ["arbor/aiter_jit/module_gone.so"]
    assert outside.prepare(HOST, str(ws)) == []           # once
    _jit_builds(ws, "arbor/aiter_jit/module_gone.so")     # the server's first call
    assert (ws / "arbor/aiter_jit/module_gone.so").read_bytes() == REBUILT
    assert _status(ws) == ""
    (ws / "serve.py").write_text("x = 2\n")
    commit(HOST, str(ws), "iter-2: an edit")               # Arbor's own `git add -A`
    assert _mode(ws, "arbor/aiter_jit/module_gone.so") == "120000"
    root = _rev(ws, "HEAD~2")
    patch = tmp_path / "landed.patch"
    save_landed_patch(HOST, str(ws), patch)
    text = patch.read_text(errors="replace")
    assert "x = 2" in text and text.count("new file mode 120000") == 4
    assert "GIT binary patch" not in text
    # Arbor's discard of an iteration's edits, and its revert, leave the rebuilt module be.
    _git(ws, "checkout", "--", ".")
    _git(ws, "clean", "-fd")
    _git(ws, "revert", "--no-edit", "HEAD")
    assert (ws / "arbor/aiter_jit/module_gone.so").read_bytes() == REBUILT and _status(ws) == ""
    assert root == _rev(ws, "HEAD~3")


def test_a_module_already_rebuilt_in_the_tree_is_marked_too(tmp_path):
    # A launcher's server may start before the driver's first iteration prepares the tree.
    ws, _ = _tree(tmp_path)
    _jit_builds(ws, "arbor/aiter_jit/module_gone.so")
    assert _status(ws).strip() == "T arbor/aiter_jit/module_gone.so"
    assert outside.prepare(HOST, str(ws)) == ["arbor/aiter_jit/module_gone.so"]
    assert _status(ws) == ""


def test_a_link_whose_target_is_there_is_left_alone(tmp_path):
    ws, _ = _tree(tmp_path)
    outside.prepare(HOST, str(ws))
    flags = subprocess.run(["git", "ls-files", "-v", "arbor/aiter_jit/module_there.so"], cwd=ws,
                           check=True, capture_output=True, text=True).stdout
    assert flags.startswith("H ")


def test_check_tells_same_rebuilt_and_missing(tmp_path, capsys):
    ws, jit = _tree(tmp_path)
    rec = tmp_path / "outside.json"
    outside.record(HOST, str(ws), None, rec)
    args = ["check", "--container", HOST, "--workspace", str(ws), "--record", str(rec)]
    assert outside.main(args) == 1                       # module_gone: neither there nor built
    outside.prepare(HOST, str(ws))
    _jit_builds(ws, "arbor/aiter_jit/module_gone.so")
    res = outside.check(HOST, str(ws), json.loads(rec.read_text()))
    assert sorted(res["same"]) == ["arbor/aiter_jit/module_there.so", "arbor/aiter_meta/csrc"]
    assert res["rebuilt"] == ["arbor/aiter_jit/module_gone.so"]
    assert res["missing"] == [] and outside.main(args) == 0
    (jit / "module_there.so").unlink()                   # another image, without it
    capsys.readouterr()
    assert outside.main(args) == 1
    assert "  missing: arbor/aiter_jit/module_there.so" in capsys.readouterr().out


def test_a_keep_records_outside_json_and_the_snapshot_carries_it(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    jit = _install(tmp_path)
    (ws / "arbor" / "aiter_jit").mkdir()
    os.symlink(str(jit / "module_there.so"), ws / "arbor" / "aiter_jit" / "module_there.so")
    head = _commit(ws, 1, {"serve.py": "x = 2\n"})
    _keep(tmp_path, session, cfg, 1, 120.0)
    doc = json.loads((session / "outside.json").read_text())
    assert doc["head"] == head and doc["counts"]["links"] == 1
    d, keep = _snap(session, 1)
    assert keep["outside"] == doc["counts"]
    assert json.loads((d / "outside.json").read_text()) == doc


def test_a_tree_with_no_links_out_records_an_empty_list(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch, mode=None)
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    _keep(tmp_path, session, cfg, 1, 120.0)
    doc = json.loads((session / "outside.json").read_text())
    assert doc["entries"] == [] and doc["counts"]["missing"] == 0
    assert not (session / "keeps").exists()


def test_a_snapshot_of_a_tree_with_no_links_out_has_no_outside_json(tmp_path, monkeypatch):
    ws, session, cfg = _keep_world(tmp_path, monkeypatch)
    _commit(ws, 1, {"serve.py": "x = 2\n"})
    _keep(tmp_path, session, cfg, 1, 120.0)
    d, keep = _snap(session, 1)
    assert (session / "outside.json").is_file()
    assert not (d / "outside.json").exists() and "outside" not in keep
