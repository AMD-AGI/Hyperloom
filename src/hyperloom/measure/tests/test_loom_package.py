# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A native Loom package freezes its sources and tokenizer but pins weights in place, including linked archives."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from hyperloom.common.outside_facts import component_layouts
from hyperloom.contracts.recipe import ComponentPatches
from hyperloom.measure import user_tree
from hyperloom.measure.loom_package import check_loom_package, take_loom_snapshot
from hyperloom.measure.tests._recipes import write_tree
from hyperloom.measure.user_tree import USER_TREE_ENV, UserTreeError, load_snapshot, session_tree

LAYOUT = component_layouts()["loom"]
PROGRAM = "program/lib/decode.loom"
WEIGHTS = "parameter/shard/model.gguf"
CARD = {
    "model": {"id": "demo/q4"},
    "origins": {"document": {"kind": "local", "path": "/build/original"}},
    "programs": [{"path": PROGRAM, "origin": f"@document/{PROGRAM}"}],
    "parameters": [WEIGHTS],
}
DEPLOYMENT = {"name": "demo", "model": {"path": "model.json"}}


@pytest.fixture
def package(tmp_path: Path) -> Path:
    return write_tree(
        tmp_path / "package",
        {
            "model.json": json.dumps(CARD),
            "deployment.json": json.dumps(DEPLOYMENT),
            ".cache/huggingface/download/file.metadata": "local only",
            ".env": "local only",
            PROGRAM: "original",
            "assets/schedule.txt": "one",
            "config.json": "{}",
            "tokenizer.json": "tokenizer",
            "tokenizer_config.json": "{}",
            WEIGHTS: "weights",
        },
    )


def test_a_non_git_package_freezes_its_sources_and_tokenizer_and_has_a_recipe_pin(package, tmp_path):
    taken = take_loom_snapshot(package, tmp_path / "session" / "tree", LAYOUT)
    assert set(taken.copied) == {"model.json", "deployment.json", PROGRAM, "assets/schedule.txt"}
    assert set(taken.linked) == {"config.json", "tokenizer.json", "tokenizer_config.json", WEIGHTS}
    assert (taken.origin, taken.repo_url) == (package, "loom-package:package")
    assert ComponentPatches("loom", taken.repo_url, taken.ref).upstream_ref == taken.ref
    assert take_loom_snapshot(package, tmp_path / "again", LAYOUT).sha256 == taken.sha256

    (package / PROGRAM).write_text("later")
    (package / "tokenizer.json").write_text("later")
    assert session_tree({USER_TREE_ENV: str(taken.directory)}) == taken
    assert (taken.path / "tokenizer.json").read_text() == "tokenizer"
    assert not (taken.path / "tokenizer.json").stat().st_mode & 0o222
    copy = tmp_path / "branch" / PROGRAM
    copy.parent.mkdir(parents=True)
    taken.copy_file(PROGRAM, copy)
    assert copy.read_text() == "original"
    copy.write_text("branch")
    assert (taken.path / PROGRAM).read_text() == "original"
    assert take_loom_snapshot(package, tmp_path / "next", LAYOUT).ref != taken.ref


def test_weights_over_the_carried_cap_are_not_copied_even_once(package, tmp_path, monkeypatch):
    (package / "deployment.json").unlink()
    weight = package / WEIGHTS
    monkeypatch.setattr(user_tree, "CARRIED_CAP_BYTES", weight.stat().st_size - 1)
    mode = weight.stat().st_mode

    taken = take_loom_snapshot(package, tmp_path / "tree", LAYOUT)

    assert (taken.path / WEIGHTS).is_symlink()
    assert (taken.path / WEIGHTS).samefile(weight)
    assert weight.stat().st_mode == mode
    assert "deployment.json" not in taken.copied


def test_metadata_changes_recheck_the_bytes_without_changing_the_pin(package, tmp_path, monkeypatch):
    weight = package / WEIGHTS
    reads = []
    digest = user_tree.file_sha256

    def counted(path):
        if path == weight:
            reads.append(path)
        return digest(path)

    monkeypatch.setattr(user_tree, "file_sha256", counted)
    taken = take_loom_snapshot(package, tmp_path / "tree", LAYOUT)
    assert load_snapshot(taken.directory) == taken
    assert reads == [weight]
    weight.chmod(0o444)
    assert load_snapshot(taken.directory) == taken
    (tmp_path / "another-name").hardlink_to(weight)
    assert load_snapshot(taken.directory) == taken
    again = take_loom_snapshot(package, tmp_path / "again", LAYOUT)
    assert (again.ref, again.sha256) == (taken.ref, taken.sha256)


def test_a_same_size_in_place_rewrite_with_restored_mtime_refuses_resume(package, tmp_path):
    weight = package / WEIGHTS
    taken = take_loom_snapshot(package, tmp_path / "tree", LAYOUT)
    stamp = weight.stat()
    weight.write_text("changed")
    os.utime(weight, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert weight.stat().st_ino == stamp.st_ino and weight.stat().st_size == stamp.st_size
    with pytest.raises(UserTreeError, match="changed.*model.gguf"):
        load_snapshot(taken.directory)
    assert take_loom_snapshot(package, tmp_path / "next", LAYOUT).ref != taken.ref


def test_a_linked_directory_and_relative_archive_link_are_pinned_to_the_resolved_file(package, tmp_path):
    store = (package / "parameter").rename(tmp_path / "store")
    (package / "parameter").symlink_to(store)
    weight = (package / WEIGHTS).rename(tmp_path / "blob")
    (package / WEIGHTS).symlink_to("../../blob")

    taken = take_loom_snapshot(package, tmp_path / "tree", LAYOUT)
    (package / WEIGHTS).unlink()
    (package / WEIGHTS).write_text("different file")

    assert (taken.path / WEIGHTS).samefile(weight)
    assert load_snapshot(taken.directory) == taken
    assert take_loom_snapshot(package, tmp_path / "next", LAYOUT).sha256 != taken.sha256


def test_a_changed_or_missing_parameter_refuses_a_resume_and_changes_the_pin(package, tmp_path):
    taken = take_loom_snapshot(package, tmp_path / "tree", LAYOUT)
    weight = package / WEIGHTS
    replacement = tmp_path / "replacement"
    replacement.write_text("changed")
    stamp = weight.stat()
    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    replacement.replace(weight)
    with pytest.raises(UserTreeError, match="changed.*model.gguf"):
        load_snapshot(taken.directory)
    assert take_loom_snapshot(package, tmp_path / "next", LAYOUT).ref != taken.ref
    weight.unlink()
    with pytest.raises(UserTreeError, match="model.gguf"):
        session_tree({USER_TREE_ENV: str(taken.directory)})


@pytest.mark.parametrize("missing", ["model.json", PROGRAM, WEIGHTS])
def test_an_incomplete_package_never_publishes_a_snapshot(package, tmp_path, missing):
    (package / missing).unlink()
    with pytest.raises(UserTreeError, match="model.json|program"):
        take_loom_snapshot(package, tmp_path / "tree", LAYOUT)
    assert not (tmp_path / "tree").exists()


@pytest.mark.parametrize("file", ["tokenizer.json", "program/link.loom", "assets/dir", "parameter/dir"])
def test_other_package_symlinks_are_refused(package, tmp_path, file):
    link = package / file
    link.unlink(missing_ok=True)
    link.symlink_to(tmp_path if link.name == "dir" else package / PROGRAM)
    with pytest.raises(UserTreeError, match="symlink"):
        take_loom_snapshot(package, tmp_path / "tree", LAYOUT)


@pytest.mark.parametrize("file", ["misplaced.gguf", "assets/model.safetensors", "parameter/unknown.bin"])
def test_a_misplaced_or_unsupported_archive_is_not_copied(package, tmp_path, file):
    (package / file).write_text("bytes")
    with pytest.raises(UserTreeError, match="parameter"):
        take_loom_snapshot(package, tmp_path / "tree", LAYOUT)


@pytest.mark.parametrize("path", ["../package/model.json", "/model.json", "other.json"])
def test_a_deployment_must_reference_the_local_model_card(package, tmp_path, path):
    (package / "deployment.json").write_text(json.dumps({"model": {"path": path}}))
    with pytest.raises(UserTreeError, match="model.path"):
        take_loom_snapshot(package, tmp_path / "tree", LAYOUT)
    assert not (tmp_path / "tree").exists()


@pytest.mark.parametrize("path", ["../package/program/lib/decode.loom", "/absolute/weights.gguf", "missing.loom"])
def test_a_patched_model_cannot_read_original_or_missing_assets(package, path):
    (package / "model.json").write_text(json.dumps({**CARD, "programs": [{"path": path}]}))
    with pytest.raises(UserTreeError, match="package-relative"):
        check_loom_package(package)
