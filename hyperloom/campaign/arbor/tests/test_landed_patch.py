# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""landed.patch holds the served tree only; scratch.patch the agent's probes.

On a host workspace ("@host"), shaped like a campaign launcher's: a baseline commit that tracks the
image's bytecode, then an iteration that adds each kind of file a campaign's records once mixed
together: served code, a served binary, a served table under arbor/, the agent's
probes under arbor/eval/, and bytecode at the package root and below it.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from arbor.execute import workspace
from arbor.execute.workspace import HOST

BINARY = bytes(range(256))


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def _baseline() -> Path:
    """The launcher's root commit: `git add -A` of the package, bytecode included."""
    d = Path(tempfile.mkdtemp())
    _git(d, "init", "-q")
    _git(d, "config", "user.email", "test@test.com")
    _git(d, "config", "user.name", "Test")
    (d / "model.py").write_text("x = 1\n")
    (d / "__pycache__").mkdir()
    (d / "__pycache__" / "model.cpython-312.pyc").write_bytes(b"\x00old")
    (d / "pkg").mkdir()
    (d / "pkg" / "layer.py").write_text("y = 1\n")
    (d / "pkg" / "__pycache__").mkdir()
    (d / "pkg" / "__pycache__" / "layer.cpython-312.pyc").write_bytes(b"\x00old")
    _git(d, "add", "-A")
    _git(d, "commit", "-q", "-m", "baseline: vllm source before campaign")
    return d


def _iterate(d: Path, extra: dict[str, bytes] | None = None) -> None:
    """One kept iteration, committed the way the loop commits it."""
    workspace.ensure_git_excludes(HOST, str(d))
    files = {
        "model.py": b"x = 2\n",                                      # served code
        "pkg/table.bin": BINARY,                                     # a served binary
        "arbor/tunableop/t.csv": b"op,us\ngemm,3\n",                 # served, under arbor/
        "arbor/eval/probe.py": b"print('probe')\n",                  # the agent's probe
        "arbor/eval/shapes.bin": BINARY[::-1],                       # its binary input
        "__pycache__/model.cpython-312.pyc": b"\x00new",             # tracked bytecode, root
        "pkg/__pycache__/layer.cpython-312.pyc": b"\x00new",         # tracked bytecode, below
        "pkg/__pycache__/table.cpython-312.pyc": b"\x00fresh",       # untracked bytecode
        **(extra or {}),
    }
    for rel, data in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    workspace.commit(HOST, str(d), "iter 1")


def _paths(patch: str) -> set[str]:
    return {line.split(" b/", 1)[1] for line in patch.splitlines() if line.startswith("diff --git ")}


def _write_both(d: Path, config: dict | None = None) -> tuple[str, str]:
    landed, scratch = d.parent / f"{d.name}.landed.patch", d.parent / f"{d.name}.scratch.patch"
    workspace.save_landed_patch(HOST, str(d), landed, config)
    workspace.save_scratch_patch(HOST, str(d), scratch, config)
    return landed.read_text(), scratch.read_text()


def test_landed_patch_holds_the_served_tree_only():
    d = _baseline()
    _iterate(d)
    landed, scratch = _write_both(d)
    assert _paths(landed) == {"model.py", "pkg/table.bin", "arbor/tunableop/t.csv"}
    assert "GIT binary patch" in landed and landed.endswith("\n")
    # No bytecode, at any depth, and not the harness's own config.
    assert not any(p.endswith(".pyc") or "__pycache__" in p for p in _paths(landed))
    assert "arbor/config.json" not in _paths(landed)
    assert _paths(scratch) == {"arbor/eval/probe.py", "arbor/eval/shapes.bin"}
    assert "GIT binary patch" in scratch


def test_both_patches_rebuild_the_tree_on_a_fresh_baseline():
    d = _baseline()
    _iterate(d)
    landed, scratch = _write_both(d)
    root = _git(d, "rev-list", "--max-parents=0", "HEAD")
    fresh = Path(tempfile.mkdtemp()) / "fresh"
    _git(d.parent, "clone", "-q", str(d), str(fresh))
    _git(fresh, "checkout", "-q", root)
    # pkg/table.bin is the last file in landed.patch: a stripped patch lost its binary
    # hunk's closing blank line, and `git apply` said "corrupt binary patch" yet exited 0.
    assert landed.endswith("\n\n")
    for text in (landed, scratch):
        r = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], cwd=fresh,
                           input=text.encode(), capture_output=True)
        assert r.returncode == 0 and b"corrupt" not in r.stderr, r.stderr.decode()
    for rel in ("model.py", "pkg/table.bin", "arbor/tunableop/t.csv",
                "arbor/eval/probe.py", "arbor/eval/shapes.bin"):
        assert (fresh / rel).read_bytes() == (d / rel).read_bytes(), rel
    # Bytecode stays as the baseline had it: the server regenerates it.
    assert (fresh / "__pycache__" / "model.cpython-312.pyc").read_bytes() == b"\x00old"
    assert not (fresh / "pkg" / "__pycache__" / "table.cpython-312.pyc").exists()


def test_scratch_patch_is_empty_without_scratch():
    d = _baseline()
    (d / "model.py").write_text("x = 3\n")
    workspace.commit(HOST, str(d), "iter 1")
    landed, scratch = _write_both(d)
    assert _paths(landed) == {"model.py"} and scratch == ""


def test_a_config_adds_scratch_paths():
    d = _baseline()
    _iterate(d, {"arbor/notes/plan.md": b"notes\n"})
    landed, scratch = _write_both(d, {"scratch_paths": ["arbor/notes/"]})
    assert "arbor/notes/plan.md" in _paths(scratch) and "arbor/notes/plan.md" not in _paths(landed)
    assert workspace.scratch_paths({"scratch_paths": "arbor/notes/"}) == (*workspace.SCRATCH_PATHS, "arbor/notes")
    assert workspace.scratch_paths({"scratch_paths": ["arbor/eval/"]}) == workspace.SCRATCH_PATHS


def test_the_packs_eval_dir_and_logs_are_scratch_wherever_the_agent_leaves_them():
    """Under Hyperloom MB the agent kept its probes and logs in eval/ at the worktree's top, and
    they rode in a KEEP's patches."""
    d = _baseline()
    probes = {"eval/attn_probe.py": b"print(1)\n", "eval/cold_m64.log": b"10%\r 20%\n",
              "pkg/server.log": b"ready\n"}
    _iterate(d, {**probes, "evaluate.py": b"z = 1\n"})
    landed, scratch = _write_both(d)
    assert not set(probes) & _paths(landed) and "evaluate.py" in _paths(landed)
    assert set(probes) <= _paths(scratch)


def test_a_file_over_the_size_cap_stays_in_the_tree_and_out_of_both_patches(monkeypatch, capsys):
    monkeypatch.setattr(workspace, "OVERSIZE_BYTES", 1024)
    d = _baseline()
    _iterate(d, {"pkg/huge.bin": BINARY * 8, "eval/gpucore.1249796.gpu": BINARY * 16})
    landed, scratch = _write_both(d)
    assert "pkg/huge.bin" not in _paths(landed) and "model.py" in _paths(landed)
    assert "eval/gpucore.1249796.gpu" not in _paths(scratch) and "arbor/eval/probe.py" in _paths(scratch)
    err = capsys.readouterr().err
    assert "landed.patch leaves out pkg/huge.bin (2048 bytes" in err
    assert "scratch.patch leaves out eval/gpucore.1249796.gpu (4096 bytes" in err
    assert {"pkg/huge.bin", "eval/gpucore.1249796.gpu"} <= set(_git(d, "ls-files").splitlines())


def test_a_name_that_only_starts_like_a_scratch_path_is_served():
    d = _baseline()
    _iterate(d, {"arbor/evaluator_table.csv": b"a,b\n"})
    landed, _ = _write_both(d)
    assert "arbor/evaluator_table.csv" in _paths(landed)
