# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.execute.packages: a KEEP's editable packages, captured and put back.

A campaign's iterations once edited AITER's fused_moe.py and were kept,
landed_aiter.py never received them, and the next chunk's container was rebuilt without
them. Here the "container" is a directory on this host (HOST), the image a pristine copy.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from arbor.execute import packages
from arbor.execute.workspace import HOST


def _sums(d: Path) -> dict[str, str]:
    return packages._sums(
        subprocess.run(
            ["bash", "-c", f"cd {d} && {packages.PY_SUMS}"], capture_output=True, text=True, check=True
        ).stdout
    )


@pytest.fixture
def world(tmp_path: Path):
    image = tmp_path / "image" / "aiter"
    image.mkdir(parents=True)
    (image / "fused_moe.py").write_text("def get_2stage_cfgs(): return 'ep-only'\n")
    (image / "untouched.py").write_text("x = 1\n")
    (image / "jit").mkdir()
    (image / "jit" / "core.py").write_text("y = 2\n")
    live = tmp_path / "container" / "aiter"
    shutil.copytree(image, live)
    ws = tmp_path / "container" / "vllm"
    ws.mkdir()
    session = tmp_path / "session"
    session.mkdir()
    config = {
        "workspace_root": str(ws),
        "editable_packages": [{"name": "vllm", "path": str(ws)}, {"name": "aiter", "path": str(live), "rebuild": None}],
    }

    def pristine(path: str) -> dict[str, str]:
        assert path == str(live)
        return _sums(image)

    return image, live, session, config, pristine


def test_capture_lists_what_differs_from_the_image(world):
    image, live, session, config, pristine = world
    # Iterations 51 and 52: a stage-1 and a stage-2 edit, and a module of the agent's own.
    (live / "fused_moe.py").write_text("def get_2stage_cfgs(): return 'fused-quant + v2 layout'\n")
    (live / "flydsl_extra.py").write_text("KERNELS = []\n")
    m = packages.capture(HOST, config, session, pristine)
    assert list(m) == ["aiter"]  # the workspace is landed.patch's
    a = m["aiter"]
    assert sorted(a["files"]) == ["./flydsl_extra.py", "./fused_moe.py"] and a["added"] == ["./flydsl_extra.py"]
    assert json.loads((session / packages.MANIFEST).read_text()) == m
    kept = session / packages.FILES / "aiter"
    assert (kept / "fused_moe.py").read_text() == (live / "fused_moe.py").read_text()
    assert not (kept / "untouched.py").exists()
    # A later KEEP that undid an edit drops it from the capture.
    (live / "flydsl_extra.py").unlink()
    m = packages.capture(HOST, config, session, pristine)
    assert list(m["aiter"]["files"]) == ["./fused_moe.py"] and not (kept / "flydsl_extra.py").exists()


def test_restore_puts_back_what_the_container_lost(world, capsys):
    image, live, session, config, pristine = world
    (live / "fused_moe.py").write_text("def get_2stage_cfgs(): return 'fused-quant + v2 layout'\n")
    (live / "flydsl_extra.py").write_text("KERNELS = []\n")
    kept = (live / "fused_moe.py").read_text()
    packages.capture(HOST, config, session, pristine)
    # The next chunk: a fresh container, and a landed_aiter.py that rebuilt the EP change only.
    shutil.rmtree(live)
    shutil.copytree(image, live)
    (live / "__pycache__").mkdir()
    (live / "__pycache__" / "fused_moe.cpython-312.pyc").write_bytes(b"stale")
    assert packages.main(["restore", "--container", HOST, "--session", str(session)]) == 0
    out = capsys.readouterr().out
    assert "WARNING: aiter: 2 of 2 file(s) were not as the last KEEP measured, restored" in out
    assert (live / "fused_moe.py").read_text() == kept and (live / "flydsl_extra.py").exists()
    assert not (live / "__pycache__" / "fused_moe.cpython-312.pyc").exists()
    assert (live / "untouched.py").read_text() == "x = 1\n"
    # Once the container holds them, there is nothing to do.
    assert packages.restore(HOST, session) == {}
    assert packages.main(["restore", "--container", HOST, "--session", str(session)]) == 0
    assert "aiter: 2 file(s) as the last KEEP measured" in capsys.readouterr().out


def test_nothing_to_capture(world, tmp_path: Path):
    image, live, session, config, pristine = world
    assert (
        packages.capture(
            HOST, {"workspace_root": "/w", "editable_packages": [{"name": "vllm", "path": "/w"}]}, session, pristine
        )
        == {}
    )
    assert packages.capture(HOST, config, session) == {}  # no image to compare with here
    assert not (session / packages.MANIFEST).exists()
    m = packages.capture(HOST, config, session, pristine)  # an AITER the KEEP never touched
    assert m["aiter"]["files"] == {} and packages.restore(HOST, session) == {}


def test_a_restore_that_cannot_land_fails(world, capsys):
    image, live, session, config, pristine = world
    (live / "fused_moe.py").write_text("edited\n")
    packages.capture(HOST, config, session, pristine)
    shutil.rmtree(session / packages.FILES)
    (live / "fused_moe.py").write_text("lost\n")
    assert packages.main(["restore", "--container", HOST, "--session", str(session)]) == 1
    assert "restore failed" in capsys.readouterr().err


def test_the_bar_counts_the_capture_as_landed_work():
    import importlib.util

    root = Path(__file__).resolve().parents[2]
    f = next(iter(sorted(root.glob("scripts/*/rebase_bar.py"))), None)  # an internal campaign script
    if f is None:
        pytest.skip("rebase_bar.py is not in this checkout")
    spec = importlib.util.spec_from_file_location("rebase_bar", f)
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    assert packages.MANIFEST in rb.LANDED


def test_a_capture_in_a_later_container_carries_on_a_table_kept_in_an_earlier_one(world, tmp_path: Path):
    """A KEEP's tuned table is not Python, so it is captured as a file the tree changed since its baseline. In the
    next container a restore lays it before the baseline is made, so that container's diff no longer lists it: the
    next KEEP's capture replaced the session's copy without it, and a third container's restore missed it."""
    image, live, session, config, pristine = world

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(live), "-c", "user.name=t", "-c", "user.email=t@t", *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    def baseline():
        shutil.rmtree(live / ".git", ignore_errors=True)
        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "baseline")
        (session / "trees.json").write_text(json.dumps({"trees": {str(live): git("rev-parse", "HEAD")}}))

    # The first container: a KEEP edits a kernel and adds a tuned table.
    baseline()
    (live / "fused_moe.py").write_text("def get_2stage_cfgs(): return 'tuned'\n")
    (live / "tuned.csv").write_text("M,N,K,kernel\n")
    git("add", "-A")
    git("commit", "-q", "-m", "iter-1")
    first = packages.capture(HOST, config, session, pristine)["aiter"]["files"]
    assert set(first) == {"./fused_moe.py", "./tuned.csv"}

    # The second container: the image's files, the restore, then the baseline; a KEEP there edits another file.
    shutil.rmtree(live)
    shutil.copytree(image, live)
    assert packages.restore(HOST, session) == {"aiter": ["./fused_moe.py", "./tuned.csv"]}
    baseline()
    (live / "jit" / "core.py").write_text("y = 3\n")
    git("add", "-A")
    git("commit", "-q", "-m", "iter-2")
    second = packages.capture(HOST, config, session, pristine)["aiter"]["files"]
    assert set(second) == {"./fused_moe.py", "./tuned.csv", "./jit/core.py"}, "the table kept before is carried on"
    assert second["./tuned.csv"] == first["./tuned.csv"]
    assert (session / "landed_packages" / "aiter" / "tuned.csv").read_text() == "M,N,K,kernel\n"

    # A table that a later KEEP removed is not carried on.
    (live / "tuned.csv").unlink()
    git("add", "-A")
    git("commit", "-q", "-m", "iter-3")
    third = packages.capture(HOST, config, session, pristine)["aiter"]["files"]
    assert set(third) == {"./fused_moe.py", "./jit/core.py"}
