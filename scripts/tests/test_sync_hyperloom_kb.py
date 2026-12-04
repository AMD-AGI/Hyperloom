# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""scripts/sync_hyperloom_kb.py: a verbatim copy of a merged Hyperloom-KB commit, the overlay kept, and its pin."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import sync_hyperloom_kb

OVERLAY = "src/hyperloom_kb/mappings/own-v1.yaml"
UNPINNED = """\
repository = "example/Hyperloom-KB"
commit = ""
listing = ""
overlay = ["src/hyperloom_kb/mappings/own-v1.yaml"]
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


def _repo(path: Path, files: dict[str, str]) -> Path:
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    for key, value in (("user.email", "ci@example.com"), ("user.name", "ci"), ("commit.gpgsign", "false")):
        _git(path, "config", key, value)
    _commit(path, files, "base")
    return path


def _merge_to_main(source: Path) -> None:
    _git(source, "update-ref", "refs/remotes/origin/main", "HEAD")


@pytest.fixture
def repos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    source = _repo(
        tmp_path / "Hyperloom-KB",
        {"src/hyperloom_kb/__init__.py": "upstream = 1\n", "src/hyperloom_kb/schema.py": "fields = ()\n"},
    )
    _merge_to_main(source)
    root = _repo(
        tmp_path / "Hyperloom",
        {
            "src/hyperloom_kb/__init__.py": "forked = 1\n",
            "src/hyperloom_kb/fork_only.py": "gone = True\n",
            OVERLAY: "declaration: own-v1\n",
            "scripts/hyperloom_kb_upstream.toml": UNPINNED,
        },
    )
    monkeypatch.chdir(root)
    return source, root


def _pinned_listing_holds(root: Path) -> bool:
    pin = sync_hyperloom_kb.read_pin(root)
    return sync_hyperloom_kb.digest(sync_hyperloom_kb.tree_listing(root), pin.overlay) == pin.listing


def test_a_sync_copies_the_merged_commit_keeps_the_overlay_and_pins_it(repos, capsys) -> None:
    source, root = repos

    assert sync_hyperloom_kb.main(["--source", str(source)]) == 0

    package = root / "src" / "hyperloom_kb"
    assert sorted(p.name for p in package.iterdir() if p.is_file()) == ["__init__.py", "schema.py"]
    assert (package / "__init__.py").read_text(encoding="utf-8") == "upstream = 1\n"
    assert (root / OVERLAY).read_text(encoding="utf-8") == "declaration: own-v1\n"
    pin = sync_hyperloom_kb.read_pin(root)
    assert (pin.repository, pin.commit, pin.overlay) == (
        "example/Hyperloom-KB",
        _git(source, "rev-parse", "HEAD"),
        {OVERLAY},
    )
    assert _pinned_listing_holds(root)
    assert capsys.readouterr().out.splitlines() == [f"src/hyperloom_kb is now example/Hyperloom-KB {pin.commit}"]

    (package / "schema.py").write_text("fields = ('edited here',)\n", encoding="utf-8")
    assert not _pinned_listing_holds(root)


def test_a_second_sync_names_the_source_commits_since_the_previous_pin(repos, capsys) -> None:
    source, root = repos
    assert sync_hyperloom_kb.main(["--source", str(source)]) == 0
    _commit(source, {"src/hyperloom_kb/schema.py": "fields = ('scope',)\n"}, "Let list take a scope")
    _commit(source, {"README.md": "docs\n"}, "Outside the package")
    _merge_to_main(source)
    capsys.readouterr()

    assert sync_hyperloom_kb.main(["--source", str(source)]) == 0

    changes = capsys.readouterr().out.splitlines()[2:]
    assert [line.split(" ", 3)[3] for line in changes] == ["Let list take a scope"]
    assert _pinned_listing_holds(root)


def test_a_commit_hyperloom_kb_has_not_merged_is_refused(repos, capsys) -> None:
    source, root = repos
    _git(source, "switch", "-q", "-c", "unmerged")
    _commit(source, {"src/hyperloom_kb/schema.py": "fields = ('draft',)\n"}, "Not merged")

    assert sync_hyperloom_kb.main(["--source", str(source), "--ref", "unmerged"]) == 1

    assert "is not on origin/main" in capsys.readouterr().err
    assert (root / "src" / "hyperloom_kb" / "__init__.py").read_text(encoding="utf-8") == "forked = 1\n"


def test_a_source_that_ships_an_overlay_file_is_refused(repos, capsys) -> None:
    source, root = repos
    _commit(source, {OVERLAY: "declaration: upstream\n"}, "Ship the overlay file")
    _merge_to_main(source)

    assert sync_hyperloom_kb.main(["--source", str(source)]) == 1

    assert f"Hyperloom-KB now ships {OVERLAY}" in capsys.readouterr().err
    assert (root / OVERLAY).read_text(encoding="utf-8") == "declaration: own-v1\n"
