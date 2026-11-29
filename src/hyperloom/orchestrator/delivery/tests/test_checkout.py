# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A checkout on real git: which tree has one, what its uncommitted work is, and a commit of exactly the kept files."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from hyperloom.orchestrator.delivery.checkout import (
    Checkout,
    KeptCommit,
    PreparedCommit,
    advance_head,
    checkout_of,
    commit_paths,
    dirty_paths,
    read_blob,
    prepare_commit,
    realized_diff,
    uncommit,
    uncommitted_change,
)

_ENV = {
    **{key: value for key, value in os.environ.items() if not key.startswith("GIT_")},
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}
MESSAGE = "hyperloom KEEP t-1 (+2.50%)"


def _git(cwd: Path, *args: str, check: bool = True) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, env=_ENV, capture_output=True, text=True, check=check)
    return done.stdout


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())
    return path


def _init(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True)
    _git(root, "init", "-q", "-b", "main")
    for name, text in files.items():
        _write(root / name, text)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    return root


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return _init(
        tmp_path / "framework",
        {"pkg/mod.py": "value = 1\n", "pkg/gone.py": "gone\n", "other.py": "other\n", ".gitignore": "*.so\nbuild/\n"},
    )


def _checkout(tree: Path) -> Checkout:
    found = checkout_of(tree)
    assert found is not None
    return found


def _head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD").strip()


def _committed_files(repo: Path, commit: str = "HEAD") -> list[str]:
    return _git(repo, "diff-tree", "-r", "--no-commit-id", "--name-only", commit).split()


# -- which tree has a checkout ---------------------------------------------------------------------------------------


def test_a_repository_with_a_commit_is_the_checkout_of_its_top_and_of_a_tracked_directory(repo: Path) -> None:
    top = _checkout(repo)
    below = _checkout(repo / "pkg")

    assert (top.top, top.head, top.below) == (repo, _head(repo), "")
    assert (below.top, below.head, below.below) == (repo, _head(repo), "pkg")
    assert below.paths(["mod.py", "sub/../mod.py", "new.py"]) == ["pkg/mod.py", "pkg/new.py"]


def test_a_tree_inside_a_repository_that_does_not_track_it_is_a_plain_tree(repo: Path) -> None:
    site = repo / "venv" / "site-packages" / "vllm"
    _write(site / "envs.py", "x = 1\n")

    assert checkout_of(site) is None


def test_a_repository_without_a_commit_is_a_plain_tree(tmp_path: Path) -> None:
    root = tmp_path / "fresh"
    root.mkdir()
    _git(root, "init", "-q")
    _write(root / "a.py", "a\n")
    _git(root, "add", "a.py")

    assert checkout_of(root) is None


def test_a_gitfile_naming_a_directory_that_is_gone_is_a_plain_tree(tmp_path: Path) -> None:
    root = tmp_path / "stale"
    _write(root / "a.py", "a\n")
    _write(root / ".git", f"gitdir: {tmp_path / 'removed' / 'worktrees' / 'stale'}\n")

    assert checkout_of(root) is None


def test_a_directory_without_a_repository_and_a_missing_one_are_no_checkout(tmp_path: Path) -> None:
    assert checkout_of(tmp_path) is None
    assert checkout_of(tmp_path / "absent") is None
    assert checkout_of("") is None


# -- the commit of the kept files ------------------------------------------------------------------------------------


def _candidate(repo: Path) -> list[str]:
    """Edit a tracked file, create one, remove one; the paths as the checkout names them."""
    _write(repo / "pkg/mod.py", "value = 2\n")
    _write(repo / "pkg/new.py", "new\n")
    (repo / "pkg/gone.py").unlink()
    return ["pkg/mod.py", "pkg/new.py", "pkg/gone.py"]


def test_the_commit_holds_exactly_the_kept_files_on_a_branch(repo: Path) -> None:
    base = _head(repo)
    files = _candidate(repo)

    kept = commit_paths(_checkout(repo), files, MESSAGE)

    assert kept == KeptCommit(_head(repo))
    assert _git(repo, "rev-parse", "HEAD^").strip() == base
    assert _git(repo, "symbolic-ref", "HEAD").strip() == "refs/heads/main"
    assert sorted(_committed_files(repo)) == sorted(files)
    assert _git(repo, "show", "HEAD:pkg/mod.py") == "value = 2\n"
    assert _git(repo, "log", "-1", "--format=%an <%ae>|%s") == f"Hyperloom <hyperloom@local>|{MESSAGE}\n"
    assert _git(repo, "status", "--porcelain") == ""


def test_the_commit_tree_is_what_git_add_and_commit_of_the_same_files_make(repo: Path, tmp_path: Path) -> None:
    twin = tmp_path / "twin"
    _git(tmp_path, "clone", "-q", str(repo), str(twin))
    files = _candidate(repo)
    _candidate(twin)
    _git(twin, "add", "-A", "--", *files)
    _git(twin, "commit", "-qm", MESSAGE)

    commit_paths(_checkout(repo), files, MESSAGE)

    assert _git(repo, "rev-parse", "HEAD^{tree}") == _git(twin, "rev-parse", "HEAD^{tree}")


def test_the_commit_moves_a_detached_head(repo: Path) -> None:
    _git(repo, "checkout", "-q", "--detach")
    base = _head(repo)
    files = _candidate(repo)

    kept = commit_paths(_checkout(repo), files, MESSAGE)

    assert _head(repo) == kept.commit != base
    assert _git(repo, "rev-parse", "main").strip() == base
    assert _git(repo, "status", "--porcelain") == ""


def test_the_commit_lands_in_a_linked_worktree_of_a_bare_repository(repo: Path, tmp_path: Path) -> None:
    bare = tmp_path / "campaign.git"
    _git(tmp_path, "clone", "-q", "--bare", str(repo), str(bare))
    linked = tmp_path / "site-packages"
    _git(bare, "worktree", "add", "-q", "--detach", str(linked), "main")
    files = _candidate(linked)

    kept = commit_paths(_checkout(linked), files, MESSAGE)

    assert _head(linked) == kept.commit
    assert sorted(_committed_files(linked)) == sorted(files)
    assert _git(bare, "rev-parse", "main").strip() != kept.commit
    assert _git(linked, "status", "--porcelain") == ""


def test_files_of_a_tree_below_the_top_are_committed_under_their_checkout_paths(repo: Path) -> None:
    _candidate(repo)
    below = _checkout(repo / "pkg")

    commit_paths(below, below.paths(["mod.py", "new.py", "gone.py"]), MESSAGE)

    assert sorted(_committed_files(repo)) == ["pkg/gone.py", "pkg/mod.py", "pkg/new.py"]


def test_other_staged_unstaged_and_untracked_work_is_neither_committed_nor_changed(repo: Path) -> None:
    _write(repo / "other.py", "staged\n")
    _git(repo, "add", "other.py")
    _write(repo / "other.py", "unstaged\n")
    _write(repo / "notes.txt", "mine\n")
    _write(repo / "pkg/lib.so", "built\n")
    index_before = _git(repo, "ls-files", "-s", "other.py")
    files = _candidate(repo)

    commit_paths(_checkout(repo), files, MESSAGE)

    assert sorted(_committed_files(repo)) == sorted(files)
    assert _git(repo, "show", "HEAD:other.py") == "other\n"
    assert _git(repo, "ls-files", "-s", "other.py") == index_before
    assert (repo / "other.py").read_text() == "unstaged\n"
    assert _git(repo, "status", "--porcelain", "--ignored") == "MM other.py\n?? notes.txt\n!! pkg/lib.so\n"


def test_an_unmerged_index_elsewhere_does_not_stop_the_commit(repo: Path) -> None:
    _git(repo, "checkout", "-q", "-b", "side")
    _write(repo / "other.py", "side\n")
    _git(repo, "commit", "-qam", "side")
    _git(repo, "checkout", "-q", "main")
    _write(repo / "other.py", "main\n")
    _git(repo, "commit", "-qam", "main")
    _git(repo, "merge", "side", check=False)
    _git(repo, "update-ref", "-d", "MERGE_HEAD")
    assert _git(repo, "ls-files", "-u") != ""
    unmerged = _git(repo, "ls-files", "-s", "other.py")
    files = _candidate(repo)

    kept = commit_paths(_checkout(repo), files, MESSAGE)

    assert sorted(_committed_files(repo, kept.commit)) == sorted(files)
    assert _git(repo, "ls-files", "-s", "other.py") == unmerged


def test_a_kept_file_git_ignores_stays_in_the_tree_uncommitted_and_the_commit_stands(repo: Path) -> None:
    _write(repo / "pkg/mod.py", "value = 2\n")
    _write(repo / "pkg/fast.so", "compiled\n")
    _write(repo / "build/gen.py", "generated\n")

    kept = commit_paths(_checkout(repo), ["pkg/mod.py", "pkg/fast.so", "build/gen.py"], MESSAGE)

    assert kept.commit == _head(repo)
    assert sorted(kept.left_out) == ["build/gen.py", "pkg/fast.so"]
    assert _committed_files(repo) == ["pkg/mod.py"]
    assert (repo / "pkg/fast.so").read_text() == "compiled\n"
    assert _git(repo, "status", "--porcelain") == ""


def test_a_tracked_file_an_ignore_rule_names_is_committed(repo: Path) -> None:
    _write(repo / "pkg/tracked.so", "v1\n")
    _git(repo, "add", "-f", "pkg/tracked.so")
    _git(repo, "commit", "-qm", "track it")
    _write(repo / "pkg/tracked.so", "v2\n")

    kept = commit_paths(_checkout(repo), ["pkg/tracked.so"], MESSAGE)

    assert kept.left_out == ()
    assert _git(repo, "show", "HEAD:pkg/tracked.so") == "v2\n"


def test_a_directory_and_a_file_inside_a_nested_repository_are_left_out(repo: Path) -> None:
    _init(repo / "third_party", {"lib.py": "lib\n"})
    _write(repo / "third_party/lib.py", "patched\n")
    _write(repo / "pkg/mod.py", "value = 2\n")

    kept = commit_paths(_checkout(repo), ["pkg/mod.py", "pkg", "third_party/lib.py"], MESSAGE)

    assert sorted(kept.left_out) == ["pkg", "third_party/lib.py"]
    assert _committed_files(repo) == ["pkg/mod.py"]
    assert _git(repo / "third_party", "status", "--porcelain") == " M lib.py\n"


def test_a_removal_head_already_carries_and_a_file_that_never_existed_commit_nothing(repo: Path) -> None:
    (repo / "pkg/gone.py").unlink()
    _git(repo, "commit", "-qam", "removed before")
    base = _head(repo)

    kept = commit_paths(_checkout(repo), ["pkg/gone.py", "pkg/never.py"], MESSAGE)

    assert kept == KeptCommit("")
    assert _head(repo) == base
    assert _git(repo, "status", "--porcelain") == ""


def test_files_head_already_holds_make_no_commit_and_no_files_touch_nothing(repo: Path) -> None:
    files = _candidate(repo)
    first = commit_paths(_checkout(repo), files, MESSAGE)
    _write(repo / "other.py", "mine\n")

    again = commit_paths(_checkout(repo), files, MESSAGE)
    none = commit_paths(_checkout(repo), [], MESSAGE)

    assert (again, none) == (KeptCommit(""), KeptCommit(""))
    assert _head(repo) == first.commit
    assert _git(repo, "diff", "--cached", "--name-only") == ""
    assert _git(repo, "status", "--porcelain") == " M other.py\n"


def test_no_hook_runs_and_a_signing_program_is_not_started(repo: Path) -> None:
    for name in ("pre-commit", "commit-msg", "post-commit", "reference-transaction"):
        hook = _write(repo / ".git" / "hooks" / name, f"#!/bin/sh\ntouch {repo}/hook-ran\nexit 1\n")
        hook.chmod(0o755)
    _git(repo, "config", "commit.gpgSign", "true")
    _git(repo, "config", "gpg.program", str(_write(repo / ".git" / "sign", "#!/bin/sh\nexit 1\n")))

    kept = commit_paths(_checkout(repo), _candidate(repo), MESSAGE)

    assert kept.commit == _head(repo)
    assert not (repo / "hook-ran").exists()


def test_a_file_under_an_eol_attribute_is_committed_normalized_and_status_stays_clean(repo: Path) -> None:
    _write(repo / ".gitattributes", "*.txt text eol=crlf\n")
    _git(repo, "add", ".gitattributes")
    _git(repo, "commit", "-qm", "attributes")
    _write(repo / "doc.txt", "one\r\ntwo\r\n")

    kept = commit_paths(_checkout(repo), ["doc.txt"], MESSAGE)

    blob = subprocess.run(
        ["git", "cat-file", "blob", f"{kept.commit}:doc.txt"], cwd=repo, env=_ENV, capture_output=True
    )
    assert blob.stdout == b"one\ntwo\n"
    assert (repo / "doc.txt").read_bytes() == b"one\r\ntwo\r\n"
    assert _git(repo, "status", "--porcelain") == ""


def test_an_executable_file_is_committed_executable(repo: Path) -> None:
    _write(repo / "run.sh", "#!/bin/sh\n").chmod(0o755)

    commit_paths(_checkout(repo), ["run.sh"], MESSAGE)

    assert _git(repo, "ls-tree", "HEAD", "run.sh").split()[0] == "100755"


def test_a_head_that_moved_underneath_refuses_and_leaves_head_and_index_as_found(repo: Path) -> None:
    stale = _checkout(repo)
    _write(repo / "other.py", "someone else\n")
    _git(repo, "commit", "-qam", "moved")
    moved = _head(repo)
    files = _candidate(repo)
    index_before = _git(repo, "ls-files", "-s")

    with pytest.raises(OSError, match="update-ref"):
        commit_paths(stale, files, MESSAGE)

    assert _head(repo) == moved
    assert _git(repo, "ls-files", "-s") == index_before
    assert (repo / "pkg/mod.py").read_text() == "value = 2\n"


def test_an_index_that_cannot_be_written_takes_the_commit_back(repo: Path) -> None:
    base = _head(repo)
    files = _candidate(repo)
    _write(repo / ".git" / "index.lock", "")

    with pytest.raises(OSError, match="update-index"):
        commit_paths(_checkout(repo), files, MESSAGE)

    assert _head(repo) == base


# -- taking a commit back --------------------------------------------------------------------------------------------


def _committed(checkout: Checkout, files: list[str]) -> PreparedCommit:
    prepared = prepare_commit(checkout, files, MESSAGE)
    advance_head(checkout, prepared)
    return prepared


def test_uncommit_moves_head_back_and_the_index_holds_the_files_as_before(repo: Path) -> None:
    _write(repo / "other.py", "staged\n")
    _git(repo, "add", "other.py")
    base, index_before = _head(repo), _git(repo, "ls-files", "-s")
    files = _candidate(repo)
    checkout = _checkout(repo)
    prepared = _committed(checkout, files)

    uncommit(checkout, prepared, base)
    uncommit(checkout, prepared, base)

    assert _head(repo) == base
    assert _git(repo, "ls-files", "-s") == index_before
    assert (repo / "pkg/mod.py").read_text() == "value = 2\n"
    assert _git(repo, "status", "--porcelain") == "M  other.py\n D pkg/gone.py\n M pkg/mod.py\n?? pkg/new.py\n"


def test_uncommit_gives_the_index_back_what_was_staged_for_the_committed_files(repo: Path) -> None:
    _write(repo / "pkg/mod.py", "staged = 1\n")
    _write(repo / "pkg/added.py", "added\n")
    _git(repo, "add", "pkg/mod.py", "pkg/added.py")
    _git(repo, "rm", "-q", "--cached", "pkg/gone.py")
    base, index_before = _head(repo), _git(repo, "ls-files", "-s")
    files = [*_candidate(repo), "pkg/added.py"]
    checkout = _checkout(repo)
    prepared = _committed(checkout, files)
    assert _git(repo, "ls-files", "-s") != index_before

    uncommit(checkout, prepared, base)

    assert _head(repo) == base
    assert _git(repo, "ls-files", "-s") == index_before


def test_uncommit_gives_the_index_back_an_unresolved_merge_of_a_committed_file(repo: Path) -> None:
    _git(repo, "checkout", "-q", "-b", "side")
    _write(repo / "pkg/mod.py", "value = 'side'\n")
    _git(repo, "commit", "-qam", "side")
    _git(repo, "checkout", "-q", "main")
    _write(repo / "pkg/mod.py", "value = 'main'\n")
    _git(repo, "commit", "-qam", "main")
    _git(repo, "merge", "side", check=False)
    _git(repo, "update-ref", "-d", "MERGE_HEAD")
    base, unmerged = _head(repo), _git(repo, "ls-files", "-s")
    assert _git(repo, "ls-files", "-u") != ""
    checkout = _checkout(repo)
    prepared = _committed(checkout, _candidate(repo))
    assert _git(repo, "ls-files", "-u") == ""

    uncommit(checkout, prepared, base)

    assert _git(repo, "ls-files", "-s") == unmerged


def test_uncommit_before_head_moved_leaves_head_and_the_index_as_found(repo: Path) -> None:
    _write(repo / "pkg/mod.py", "staged = 1\n")
    _git(repo, "add", "pkg/mod.py")
    base, index_before = _head(repo), _git(repo, "ls-files", "-s")
    checkout = _checkout(repo)
    prepared = prepare_commit(checkout, _candidate(repo), MESSAGE)

    uncommit(checkout, prepared, base)

    assert _head(repo) == base
    assert _git(repo, "ls-files", "-s") == index_before


def test_uncommit_refuses_a_head_that_is_neither_commit(repo: Path) -> None:
    base = _head(repo)
    checkout = _checkout(repo)
    prepared = _committed(checkout, _candidate(repo))
    _write(repo / "other.py", "later\n")
    _git(repo, "commit", "-qam", "later work")
    later = _head(repo)

    with pytest.raises(OSError, match="update-ref"):
        uncommit(checkout, prepared, base)

    assert _head(repo) == later


# -- the realized diff -----------------------------------------------------------------------------------------------


def test_the_realized_diff_is_the_commit_as_a_p1_patch_that_applies_to_its_parent(repo: Path, tmp_path: Path) -> None:
    _git(repo, "config", "diff.noprefix", "true")
    _write(repo / "pkg/crlf.py", "a = 1\r\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "crlf")
    twin = tmp_path / "twin"
    _git(tmp_path, "clone", "-q", str(repo), str(twin))
    files = [*_candidate(repo), "pkg/crlf.py", "pkg/blob.bin"]
    _write(repo / "pkg/crlf.py", "a = 2\r\n")
    (repo / "pkg/blob.bin").write_bytes(b"\x00\x01\xff")
    checkout = _checkout(repo)
    kept = commit_paths(checkout, files, MESSAGE)
    dest = tmp_path / "out" / "realized.patch"

    assert realized_diff(checkout, kept.commit, dest) is True

    assert b"--- a/pkg/mod.py\n+++ b/pkg/mod.py\n" in dest.read_bytes()
    _git(twin, "apply", str(dest))
    for name in ("pkg/mod.py", "pkg/new.py", "pkg/crlf.py", "pkg/blob.bin"):
        assert (twin / name).read_bytes() == (repo / name).read_bytes()
    assert not (twin / "pkg/gone.py").exists()


def test_the_realized_diff_of_a_commit_that_changed_nothing_writes_no_file(repo: Path, tmp_path: Path) -> None:
    _git(repo, "commit", "-q", "--allow-empty", "-m", "empty")
    dest = tmp_path / "realized.patch"

    assert realized_diff(_checkout(repo), _head(repo), dest) is False
    assert not dest.exists()


# -- uncommitted work ------------------------------------------------------------------------------------------------


def test_dirty_paths_are_the_changed_tracked_and_the_existing_untracked_files_asked_about(repo: Path) -> None:
    _write(repo / "pkg/mod.py", "edited\n")
    _write(repo / "other.py", "staged\n")
    _git(repo, "add", "other.py")
    _write(repo / "pkg/untracked.py", "u\n")
    _write(repo / "pkg/lib.so", "ignored\n")
    _write(repo / "elsewhere.py", "not asked\n")
    asked = ["pkg/mod.py", "other.py", "pkg/untracked.py", "pkg/lib.so", "pkg/gone.py", "pkg/absent.py"]

    assert dirty_paths(_checkout(repo), asked) == ("other.py", "pkg/mod.py", "pkg/untracked.py")
    assert dirty_paths(_checkout(repo), ["pkg/gone.py"]) == ()


def test_uncommitted_change_sets_aside_what_a_stash_of_everything_untracked_would(repo: Path, tmp_path: Path) -> None:
    _write(repo / "pkg/mod.py", "staged\r\n")
    _git(repo, "add", "pkg/mod.py")
    _write(repo / "pkg/mod.py", "unstaged\r\n")
    (repo / "pkg/gone.py").unlink()
    _write(repo / "notes/todo.txt", "mine\n")
    _write(repo / "run.sh", "#!/bin/sh\n").chmod(0o755)
    os.symlink("mod.py", repo / "pkg/link.py")
    _write(repo / "pkg/lib.so", "ignored\n")
    _init(repo / "nested", {"n.py": "n\n"})
    _write(repo / "session/runtime/record.json", "{}\n")
    status_before = _git(repo, "status", "--porcelain", "--ignored")

    files = {file.path: file for file in uncommitted_change(_checkout(repo), tmp_path / "scratch", ["session"])}

    assert sorted(files) == ["notes/todo.txt", "pkg/gone.py", "pkg/link.py", "pkg/mod.py", "run.sh"]
    assert files["pkg/mod.py"].pre.read_bytes() == b"unstaged\r\n"
    assert files["pkg/mod.py"].post.read_bytes() == b"value = 1\n"
    assert (files["pkg/gone.py"].pre, files["pkg/gone.py"].post.read_bytes()) == (None, b"gone\n")
    assert (files["notes/todo.txt"].pre.read_bytes(), files["notes/todo.txt"].post) == (b"mine\n", None)
    assert os.access(files["run.sh"].pre, os.X_OK)
    assert os.readlink(files["pkg/link.py"].pre) == "mod.py"
    assert all(
        tmp_path / "scratch" in image.parents for file in files.values() for image in (file.pre, file.post) if image
    )
    assert _git(repo, "status", "--porcelain", "--ignored") == status_before


def test_uncommitted_change_writes_heads_file_as_a_checkout_would_and_skips_a_file_equal_to_heads(
    repo: Path, tmp_path: Path
) -> None:
    _write(repo / ".gitattributes", "*.txt text eol=crlf\n")
    _write(repo / "doc.txt", "one\r\n")
    _write(repo / "tool.sh", "#!/bin/sh\n").chmod(0o755)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "attributes")
    _write(repo / "doc.txt", "two\r\n")
    _write(repo / "tool.sh", "#!/bin/sh\necho\n").chmod(0o755)
    _write(repo / "other.py", "staged\n")
    _git(repo, "add", "other.py")
    _write(repo / "other.py", "other\n")

    files = {file.path: file for file in uncommitted_change(_checkout(repo), tmp_path / "scratch")}

    assert sorted(files) == ["doc.txt", "tool.sh"]
    assert files["doc.txt"].post.read_bytes() == b"one\r\n"
    assert os.access(files["tool.sh"].post, os.X_OK)


def test_a_file_removed_from_the_index_alone_is_uncommitted_work_once(repo: Path, tmp_path: Path) -> None:
    _git(repo, "rm", "-q", "--cached", "pkg/mod.py", "other.py")
    _write(repo / "other.py", "edited\n")
    assert _git(repo, "status", "--porcelain") == "D  other.py\nD  pkg/mod.py\n?? other.py\n?? pkg/mod.py\n"

    files = uncommitted_change(_checkout(repo), tmp_path / "scratch")

    assert [(file.path, file.pre.read_bytes(), file.post.read_bytes()) for file in files] == [
        ("other.py", b"edited\n", b"other\n")
    ]


def test_a_clean_checkout_has_no_uncommitted_change(repo: Path, tmp_path: Path) -> None:
    assert uncommitted_change(_checkout(repo), tmp_path / "scratch") == ()


# -- blobs -----------------------------------------------------------------------------------------------------------


def test_read_blob_returns_the_bytes_of_a_full_or_abbreviated_id_and_none_for_anything_else(repo: Path) -> None:
    (repo / "pkg/raw.bin").write_bytes(b"a\r\nb\rc\n\x00\xff")
    _git(repo, "add", "pkg/raw.bin")
    oid = _git(repo, "rev-parse", ":pkg/raw.bin").strip()
    checkout = _checkout(repo)
    listing_before = sorted(path.name for path in repo.iterdir())

    assert read_blob(checkout, oid) == b"a\r\nb\rc\n\x00\xff"
    assert read_blob(checkout, oid[:10]) == b"a\r\nb\rc\n\x00\xff"
    assert read_blob(checkout, "f" * 40) is None
    assert read_blob(checkout, checkout.head) is None
    assert sorted(path.name for path in repo.iterdir()) == listing_before
