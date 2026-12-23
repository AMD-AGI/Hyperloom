# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A native Loom package freezes its sources and tokenizer but pins weights in place, including linked archives."""

from __future__ import annotations

import json
import os
import shutil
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


@pytest.mark.parametrize("document", ["deployment.json", "model.json"])
@pytest.mark.parametrize("directory", ["/srv/models/qwen", ".", "served"])
def test_no_document_may_move_the_files_it_names_to_another_directory(package, tmp_path, document, directory):
    deployment = {"model": {"path": "model.json"}}
    documents = {"deployment.json": deployment, "model.json": CARD}
    documents[document] = {**documents[document], "base_directory": directory}
    for name, data in documents.items():
        (package / name).write_text(json.dumps(data))
    with pytest.raises(UserTreeError, match=f"{document} sets base_directory"):
        take_loom_snapshot(package, tmp_path / "tree", LAYOUT)
    assert not (tmp_path / "tree").exists()


@pytest.mark.parametrize("path", ["../package/program/lib/decode.loom", "/absolute/weights.gguf", "missing.loom"])
def test_a_patched_model_cannot_read_original_or_missing_assets(package, path):
    (package / "model.json").write_text(json.dumps({**CARD, "programs": [{"path": path}]}))
    with pytest.raises(UserTreeError, match="package-relative"):
        check_loom_package(package)


def test_strings_that_name_no_file_are_not_held_to_the_package(package):
    chat = {"endpoint": "/v1/chat/completions", "think_off": "/no_think", "template": "templates/chat.jinja"}
    (package / "model.json").write_text(json.dumps({**CARD, "services": {"chat": chat}}))
    check_loom_package(package)


@pytest.mark.parametrize(
    "value", ["file:///models/original", "/models/original/llm_config.json", "../original/tokenizer.json"]
)
def test_a_string_naming_a_file_outside_the_package_is_refused_under_any_key(package, value):
    (package / "model.json").write_text(json.dumps({**CARD, "services": {"chat": {"data": [value]}}}))
    with pytest.raises(UserTreeError, match="package-relative"):
        check_loom_package(package)


OTHER_WEIGHTS = "parameter/shard/other.gguf"
PRESET = {
    "execution": {"rows": 4, "context_capacity": 4096, "prefill_capacity": 512, "max_tokens": 4096, "draft_depth": 3},
    "options": {"sampling": {"temperature": 1.0, "top_k": 20}},
}
UNDRAFTED = {**PRESET, "execution": {"rows": 4, "max_tokens": 4096}}


@pytest.fixture
def snapshot(package: Path, tmp_path: Path) -> Path:
    """The package as a session snapshotted it; ``package`` is then the candidate a test edits."""
    (package / OTHER_WEIGHTS).write_text("other weights")
    (package / "model.json").write_text(json.dumps({**CARD, "presets": {"chat": PRESET, "plain": UNDRAFTED}}))
    (package / "deployment.json").write_text(json.dumps({**DEPLOYMENT, "definition": {"pending_requests": 64}}))
    return Path(shutil.copytree(package, tmp_path / "snapshot", symlinks=True))


def _edit(root: Path, name: str, change) -> None:
    document = json.loads((root / name).read_text())
    change(document)
    (root / name).write_text(json.dumps(document))


TUNED = {
    "rows": lambda c: c["presets"]["chat"]["execution"].update(rows=8),
    "prefill_capacity": lambda c: c["presets"]["chat"]["execution"].update(prefill_capacity=2048),
    "pending_requests in a preset": lambda c: c["presets"]["chat"]["execution"].update(pending_requests=128),
    "a drafting preset's depth": lambda c: c["presets"]["chat"]["execution"].update(draft_depth=5),
    "drafting turned off": lambda c: c["presets"]["chat"]["execution"].update(draft_depth=0),
}


@pytest.mark.parametrize("change", TUNED.values(), ids=TUNED.keys())
def test_a_candidate_may_change_the_tunable_capacities(package, snapshot, change):
    _edit(package, "model.json", change)
    _edit(package, "deployment.json", lambda d: d["definition"].update(pending_requests=128))
    check_loom_package(package, snapshot=snapshot)


REFUSED = {
    "context_capacity": ("model.json", lambda c: c["presets"]["chat"]["execution"].update(context_capacity=8192)),
    "max_tokens": ("model.json", lambda c: c["presets"]["chat"]["execution"].update(max_tokens=1)),
    "another execution key": ("model.json", lambda c: c["presets"]["chat"]["execution"].update(max_sessions=2)),
    "temperature": ("model.json", lambda c: c["presets"]["chat"]["options"]["sampling"].update(temperature=0.2)),
    "parameters": ("model.json", lambda c: c.update(parameters=[OTHER_WEIGHTS])),
    "model.id": ("model.json", lambda c: c["model"].update(id="demo/other")),
    "a new preset": ("model.json", lambda c: c["presets"].update(extra=PRESET)),
    "a removed preset": ("model.json", lambda c: c["presets"].pop("plain")),
    "a new top-level key": ("model.json", lambda c: c.update(notes="tuned")),
    "the deployment name": ("deployment.json", lambda d: d.update(name="tuned")),
    "the deployment preset": ("deployment.json", lambda d: d["model"].update(preset="plain")),
    "max_output_tokens": ("deployment.json", lambda d: d["definition"].update(max_output_tokens=1)),
    "a deployment temperature": ("deployment.json", lambda d: d["definition"].update(temperature=0.0)),
    "a deployment max_tokens": ("deployment.json", lambda d: d["definition"].update(max_tokens=1)),
}


@pytest.mark.parametrize(("name", "change"), REFUSED.values(), ids=REFUSED.keys())
def test_every_other_field_must_match_the_snapshot(package, snapshot, name, change):
    _edit(package, name, change)
    with pytest.raises(UserTreeError, match=f"{name} .* differs from the snapshot"):
        check_loom_package(package, snapshot=snapshot)


def test_a_section_holding_only_tunable_capacities_may_be_added(package, snapshot):
    for root in (package, snapshot):
        _edit(root, "deployment.json", lambda d: d.pop("definition"))
        _edit(root, "model.json", lambda c: c["presets"]["plain"].pop("execution"))
    _edit(package, "deployment.json", lambda d: d.update(definition={"pending_requests": 128}))
    _edit(package, "model.json", lambda c: c["presets"]["plain"].update(execution={"rows": 8}))
    check_loom_package(package, snapshot=snapshot)


def test_a_candidate_may_neither_add_nor_remove_the_deployment(package, snapshot, tmp_path):
    (package / "deployment.json").unlink()
    with pytest.raises(UserTreeError, match="removes deployment.json"):
        check_loom_package(package, snapshot=snapshot)
    (snapshot / "deployment.json").unlink()
    check_loom_package(package, snapshot=snapshot)
    (package / "deployment.json").write_text(json.dumps(DEPLOYMENT))
    with pytest.raises(UserTreeError, match="adds deployment.json"):
        check_loom_package(package, snapshot=snapshot)


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("model.json", lambda c: c["presets"]["plain"]["execution"].update(draft_depth=2)),
        ("deployment.json", lambda d: d["definition"].update(draft_depth=2)),
    ],
    ids=["a preset without a draft", "a definition without a draft"],
)
def test_draft_depth_changes_only_where_the_snapshot_already_drafts(package, snapshot, name, change):
    _edit(package, name, change)
    with pytest.raises(UserTreeError, match="does not draft here"):
        check_loom_package(package, snapshot=snapshot)


@pytest.mark.parametrize("value", [0, -1, "8", True, 2.5])
def test_a_tunable_capacity_is_a_positive_integer(package, snapshot, value):
    _edit(package, "model.json", lambda c: c["presets"]["chat"]["execution"].update(rows=value))
    with pytest.raises(UserTreeError, match="rows must be an integer of at least 1"):
        check_loom_package(package, snapshot=snapshot)
