# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session's snapshot of the operator's checkout: what it holds, what it refuses to take, and how paths into the
checkout are moved onto a copy of it."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from hyperloom.measure import user_tree
from hyperloom.measure.tests._user_trees import REMOTE, git, operator_checkout, snapshot
from hyperloom.measure.user_tree import (
    USER_TREE_ENV,
    UserTreeError,
    load_snapshot,
    relocate,
    session_tree,
    stage_snapshot,
)

FILES = {
    "run.py": "import model\n",
    "model/__init__.py": "",
    "model/_C.so": "tracked binary\n",
    ".gitignore": "*.so\n_version.py\nbuild/\n.venv/\n",
}
#: What a build of the checkout leaves beside its tracked files, and whether a snapshot carries each.
UNTRACKED = {
    "model/_ext.cpython-312-x86_64-linux-gnu.so": True,
    "model/_version.py": True,
    "notes.txt": False,
    "build/lib/model/_ext.so": False,
    "model/__pycache__/run.cpython-312.pyc": False,
    "model.egg-info/top.py": False,
    ".venv/pyvenv.cfg": False,
    ".venv/lib/site.py": False,
    "lib/_built.so": True,
}


def _built(root: Path) -> None:
    for path in UNTRACKED:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("built\n")


def test_a_snapshot_holds_the_tracked_files_its_submodules_and_the_build_outputs_a_run_needs(tmp_path: Path) -> None:
    checkout = operator_checkout(tmp_path, FILES, submodule={"ops.py": "x = 1\n"})
    _built(checkout)

    tree = snapshot(checkout, tmp_path / "session" / "user-tree")

    carried = {path for path, kept in UNTRACKED.items() if kept}
    assert set(tree.copied) == {"run.py", "model/__init__.py", ".gitignore", ".gitmodules", "lib/ops.py"}
    assert set(tree.linked) == {"model/_C.so", *carried}
    assert all((tree.path / path).is_file() for path in (*tree.copied, *tree.linked))
    assert not any((tree.path / path).stat().st_mode & 0o222 for path in ("model/_C.so", "run.py"))
    assert (tree.origin, tree.repo_url, tree.ref) == (checkout.resolve(), REMOTE, git(checkout, "rev-parse", "HEAD"))
    assert load_snapshot(tree.directory) == tree


def test_a_snapshot_is_named_by_what_it_holds(tmp_path: Path) -> None:
    checkout = operator_checkout(tmp_path, FILES)
    first = snapshot(checkout, tmp_path / "first")
    again = snapshot(checkout, tmp_path / "again")
    (checkout / "model" / "_version.py").write_text("version = '1'\n")
    carried = snapshot(checkout, tmp_path / "carried")

    assert first.sha256 == again.sha256 != carried.sha256


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(document: object) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode()


def test_the_manifest_of_a_snapshot_lists_its_files_by_hash_and_its_own_hash_names_the_snapshot(tmp_path: Path) -> None:
    checkout = operator_checkout(tmp_path, {"run.py": "import model\n", "model/_C.so": "tracked binary\n"})
    (checkout / "link.py").symlink_to("run.py")
    git(checkout, "add", "link.py")
    git(checkout, "commit", "-q", "-m", "link")
    (checkout / "model" / "_version.py").write_text("version = '1'\n")

    tree = snapshot(checkout, tmp_path / "session" / "user-tree")

    manifest = {
        "origin": str(checkout.resolve()),
        "repo_url": REMOTE,
        "ref": git(checkout, "rev-parse", "HEAD"),
        "files": [
            {"path": "link.py", "sha256": _sha256(b"run.py"), "linked": False},
            {"path": "model/_C.so", "sha256": _sha256(b"tracked binary\n"), "linked": True},
            {"path": "model/_version.py", "sha256": _sha256(b"version = '1'\n"), "linked": True},
            {"path": "run.py", "sha256": _sha256(b"import model\n"), "linked": False},
        ],
    }
    assert (tree.directory / "manifest.json").read_bytes() == _canonical(manifest)
    assert tree.sha256 == _sha256(_canonical(manifest))
    assert os.readlink(tree.path / "link.py") == "run.py"


def test_a_snapshot_pins_an_external_file_by_what_it_is_and_is_named_without_when_it_was_last_checked(
    tmp_path: Path,
) -> None:
    package = tmp_path / "package"
    package.mkdir()
    (package / "model.py").write_text("x = 1\n")
    weights = tmp_path / "store" / "weights.bin"
    weights.parent.mkdir()
    weights.write_bytes(b"weights")
    (package / "weights.bin").symlink_to(weights)

    with stage_snapshot(package, tmp_path / "user-tree", "loom://package") as writer:
        writer.copy("model.py", linked=False)
        writer.link_external("weights.bin")
    tree = load_snapshot(tmp_path / "user-tree")

    info = weights.stat()
    external = {"target": str(weights.resolve()), "inode": info.st_ino, "size": 7}
    files = [
        {"path": "model.py", "sha256": _sha256(b"x = 1\n"), "linked": False},
        {"path": "weights.bin", "external": external, "sha256": _sha256(b"weights"), "linked": True},
    ]
    pinned = {"origin": str(package), "repo_url": "loom://package", "ref": _sha256(_canonical(files)), "files": files}
    verified = {"weights.bin": [info.st_mtime_ns, info.st_ctime_ns]}
    assert (tmp_path / "user-tree" / "manifest.json").read_bytes() == _canonical({**pinned, "verified": verified})
    assert (tree.ref, tree.sha256) == (pinned["ref"], _sha256(_canonical(pinned)))
    assert (tree.copied, tree.linked) == (("model.py",), ("weights.bin",))
    assert os.readlink(tree.path / "weights.bin") == str(weights.resolve())
    assert not list(tmp_path.glob(".user-tree.*")), "the staging area is gone once the snapshot is published"


@pytest.mark.parametrize("where", ["run.py", "lib/ops.py"])
def test_a_checkout_with_changed_tracked_files_is_refused_in_its_submodules_too(tmp_path: Path, where: str) -> None:
    checkout = operator_checkout(tmp_path, FILES, submodule={"ops.py": "x = 1\n"})
    (checkout / where).write_text("changed\n")

    with pytest.raises(UserTreeError, match="has changes to tracked files .*commit or stash them"):
        snapshot(checkout, tmp_path / "user-tree")
    assert not (tmp_path / "user-tree").exists()


def test_a_checkout_without_a_remote_or_below_its_top_is_refused(tmp_path: Path) -> None:
    checkout = operator_checkout(tmp_path, FILES, remote="")

    with pytest.raises(UserTreeError, match="has no git remote"):
        snapshot(checkout, tmp_path / "a")
    with pytest.raises(UserTreeError, match="is not the top of its git checkout"):
        snapshot(checkout / "model", tmp_path / "b")


def test_a_checkout_whose_build_outputs_exceed_the_cap_is_refused_naming_where_they_lie(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout = operator_checkout(tmp_path, FILES)
    _built(checkout)
    monkeypatch.setattr(user_tree, "CARRIED_CAP_BYTES", 8)

    with pytest.raises(
        UserTreeError, match=r"hold 0 MiB, more than the 0 MiB a session carries; the most lie in model"
    ):
        snapshot(checkout, tmp_path / "user-tree")


def test_a_session_reads_the_snapshot_its_environment_names_whatever_the_checkout_holds_since(tmp_path: Path) -> None:
    taken = snapshot(operator_checkout(tmp_path, FILES), tmp_path / "user-tree")
    (taken.origin / "run.py").write_text("changed\n")

    assert session_tree({USER_TREE_ENV: str(tmp_path / "user-tree")}) == taken
    with pytest.raises(UserTreeError, match=f"{USER_TREE_ENV} names no snapshot"):
        session_tree({})
    with pytest.raises(UserTreeError, match="holds no snapshot"):
        load_snapshot(tmp_path)


def test_a_copy_of_a_snapshot_file_is_its_owners_to_write(tmp_path: Path) -> None:
    taken = snapshot(operator_checkout(tmp_path, FILES), tmp_path / "user-tree")

    taken.copy_file("run.py", tmp_path / "run.py")

    assert (tmp_path / "run.py").stat().st_mode & 0o200 and not (taken.path / "run.py").stat().st_mode & 0o222


def test_a_path_into_the_checkout_the_snapshot_does_not_hold_is_a_stray(tmp_path: Path) -> None:
    checkout = operator_checkout(tmp_path, FILES)
    _built(checkout)
    taken = snapshot(checkout, tmp_path / "user-tree")
    envs = {
        "PYTHONPATH": os.pathsep.join([str(checkout / "model"), str(checkout / ".venv" / "lib"), "/opt/lib"]),
        "VENV": str(checkout / ".venv"),
        "ROOT": str(checkout),
        "BUILT": str(checkout / "lib" / "_built.so"),
    }

    assert taken.strays(envs) == [f"PYTHONPATH={checkout / '.venv' / 'lib'}", f"VENV={checkout / '.venv'}"]


def test_relocate_moves_every_value_and_path_list_element_below_a_root_and_leaves_the_rest() -> None:
    roots = {Path("/work/tree"): Path("/run/copy"), Path("/snap/tree"): Path("/run/copy")}
    envs = {
        "CUSTOM_DIR": "/work/tree",
        "PYTHONPATH": os.pathsep.join(["/work/tree/src", "/opt/lib", "", "rel/path", "/snap/tree/x/"]),
        "DATA": "/work/treehouse/data",
        "STEPS": "4",
    }

    assert relocate(envs, roots) == {
        "CUSTOM_DIR": "/run/copy",
        "PYTHONPATH": os.pathsep.join(["/run/copy/src", "/opt/lib", "", "rel/path", "/run/copy/x"]),
        "DATA": "/work/treehouse/data",
        "STEPS": "4",
    }


def test_relocate_moves_a_path_that_names_a_root_through_a_link(tmp_path: Path) -> None:
    (tmp_path / "data" / "u" / "proj" / "src").mkdir(parents=True)
    (tmp_path / "home").symlink_to(tmp_path / "data", target_is_directory=True)
    roots = {tmp_path / "data" / "u" / "proj": Path("/run/copy")}

    moved = relocate({"PYTHONPATH": str(tmp_path / "home" / "u" / "proj" / "src")}, roots)

    assert moved == {"PYTHONPATH": "/run/copy/src"}
