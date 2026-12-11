# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A ``tree`` root: each test's private copy of the session's snapshot of the operator's checkout, and the server
variables pointed at it."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest
import yaml

from hyperloom.measure.farm import FarmError, FrameworkVersionMismatch, build_farm, lay_tree, place_farm, verify_farm
from hyperloom.measure.jit.native.needs import TREE_ROOT
from hyperloom.measure.spec import EnvEntry, EnvRoot
from hyperloom.measure.tests._user_trees import operator_checkout, snapshot
from hyperloom.measure.user_tree import USER_TREE_ENV, UserTree, UserTreeError

CHECKOUT = {"pkg/__init__.py": "", "pkg/mod.py": "VALUE = 'original'\n", "pkg/old.py": "", "pkg/_ext.so": "binary"}
PATCHED = b"VALUE = 'patched'\n"


@pytest.fixture
def tree(tmp_path: Path) -> UserTree:
    checkout = operator_checkout(tmp_path, CHECKOUT)
    (checkout / "pkg" / "_version.py").write_text("version = '1'\n")
    return snapshot(checkout, tmp_path / "user-tree")


def _address(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _build(tmp_path: Path, tree: UserTree | None, *entries: EnvEntry, version: str = ""):
    root = EnvRoot("custom", TREE_ROOT, "custom_tree", "custom_tree", version or (tree.sha256 if tree else ""), entries)
    blobs = {_address(PATCHED): PATCHED}
    farm = build_farm([root], tmp_path / "farm", python=sys.executable, read_blob=blobs.__getitem__)
    environ = {} if tree is None else {USER_TREE_ENV: str(tree.directory)}
    return lay_tree(farm, [root], tmp_path / "farm", environ, blobs.__getitem__)


def test_a_test_that_patches_nothing_still_runs_on_a_writable_copy_with_the_linked_files_linked(tmp_path, tree):
    farm = _build(tmp_path, tree)

    copy = farm.tree.path
    assert copy == tmp_path / "farm" / "custom_tree" and farm.packages == () and not farm.imports
    assert not farm.tree.patched and farm.tree.upserted == ()
    module = copy / "pkg" / "mod.py"
    assert not module.is_symlink() and module.read_text() == CHECKOUT["pkg/mod.py"] and module.stat().st_mode & 0o200
    for linked in ("pkg/_ext.so", "pkg/_version.py"):
        assert (copy / linked).is_symlink() and (copy / linked).resolve() == (tree.path / linked).resolve(), linked


def test_the_candidates_entries_are_laid_over_the_copy_and_the_snapshot_is_not_written(tmp_path, tree):
    entries = (EnvEntry("pkg/mod.py", "upsert", _address(PATCHED), "0644"), EnvEntry("pkg/old.py", "delete"))

    laid = _build(tmp_path, tree, *entries).tree
    copy = laid.path

    assert laid.patched and laid.upserted == ("pkg/mod.py",)
    assert (copy / "pkg" / "mod.py").read_bytes() == PATCHED and not (copy / "pkg" / "old.py").exists()
    assert (tree.path / "pkg" / "mod.py").read_text() == CHECKOUT["pkg/mod.py"]
    assert (tree.path / "pkg" / "old.py").exists() and not (tree.path / "pkg" / "mod.py").stat().st_mode & 0o222


def test_a_root_compiled_on_another_snapshot_is_a_version_mismatch_and_nothing_is_laid(tmp_path, tree):
    with pytest.raises(FrameworkVersionMismatch, match=f"compiled on the snapshot {'0' * 64}, .* {tree.sha256}"):
        _build(tmp_path, tree, version="0" * 64)

    assert not (tmp_path / "farm").exists()


def test_a_tree_root_the_runner_cannot_lay_is_refused(tmp_path, tree):
    with pytest.raises(UserTreeError, match=f"{USER_TREE_ENV} names no snapshot"):
        _build(tmp_path, None, version=tree.sha256)
    with pytest.raises(FarmError, match="pkg/absent.py is to be deleted but the snapshot has no such file"):
        _build(tmp_path, tree, EnvEntry("pkg/absent.py", "delete"))


def _point(tmp_path: Path, envs: dict) -> Path:
    path = tmp_path / "point.yaml"
    path.write_text(yaml.safe_dump({"benchmark": {"model": "/m", "framework": "custom", "envs": envs}}))
    return path


def test_every_variable_naming_the_checkout_or_its_snapshot_names_the_copy_and_nothing_else_moves(tmp_path, tree):
    farm = _build(tmp_path, tree)
    copy, origin = farm.tree.path, tree.origin
    envs = {
        "FRAMEWORK_REPO_PATH": str(origin),
        "CUSTOM_DIR": str(tree.path),
        "PYTHONPATH": os.pathsep.join((str(origin / "pkg"), "/opt/other")),
        "DATA": str(origin / "data" / "x"),
        "MODEL_DIR": "/models/m",
        "TP": 1,
    }

    placed = place_farm(_point(tmp_path, envs), farm, {})

    assert placed == {
        "FRAMEWORK_REPO_PATH": str(copy),
        "CUSTOM_DIR": str(copy),
        "PYTHONPATH": os.pathsep.join((str(farm.site), str(copy / "pkg"), "/opt/other")),
        "DATA": str(copy / "data" / "x"),
        "MODEL_DIR": "/models/m",
        "TP": 1,
    }
    verify_farm(farm, placed, python=sys.executable, cwd=tmp_path)


def test_a_variable_naming_the_checkout_through_a_link_names_the_copy(tmp_path, tree):
    home = tmp_path / "home"
    home.symlink_to(tree.origin.parent, target_is_directory=True)
    farm = _build(tmp_path, tree)

    placed = place_farm(_point(tmp_path, {"PYTHONPATH": str(home / tree.origin.name / "pkg")}), farm, {})

    assert placed["PYTHONPATH"] == os.pathsep.join((str(farm.site), str(farm.tree.path / "pkg")))
