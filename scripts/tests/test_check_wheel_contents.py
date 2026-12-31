# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for scripts/check_wheel_contents.py: where it looks for the data a package declares, and the Inspector page
checks: shipped with its script, self-contained, no inline scripts."""

from __future__ import annotations

import os
import subprocess
import zipfile
from pathlib import Path

import pytest

import check_wheel_contents as check

# The shape Vite writes: a module script and a stylesheet, both relative.
_VITE_PAGE = """<!doctype html>
<html lang="en">
  <head>
    <title>Hyperloom Inspector</title>
    <script type="module" crossorigin src="./assets/index-QPjJ1TBn.js"></script>
    <link rel="stylesheet" crossorigin href="./assets/index-DbQn1dPJ.css">
  </head>
  <body><div id="app" data-src="//not-a-load"></div></body>
</html>
"""


def _errors(tmp_path, page: str | None) -> list[str]:
    wheel = tmp_path / "w.whl"
    with zipfile.ZipFile(wheel, "w") as zf:
        if page is not None:
            zf.writestr(check._INSPECTOR_PAGE, page)
    with zipfile.ZipFile(wheel) as zf:
        return check._check_inspector_page_is_self_contained(zf, zf.namelist())


def test_a_vite_page_passes(tmp_path):
    assert _errors(tmp_path, _VITE_PAGE) == []


@pytest.mark.parametrize(
    "tag",
    [
        '<script type="module" src="https://cdn.example.com/x.js"></script>',
        "<link rel=stylesheet href=//cdn.example.com/x.css>",
        "<img SRC='http://example.com/x.png'>",
    ],
)
def test_a_resource_from_another_host_fails(tmp_path, tag):
    errors = _errors(tmp_path, _VITE_PAGE.replace("</head>", f"{tag}</head>"))
    assert len(errors) == 1
    assert "another host" in errors[0]


@pytest.mark.parametrize("tag", ["<script>boot()</script>", '<script type="module" data-src="x">boot()</script>'])
def test_an_inline_script_fails(tmp_path, tag):
    errors = _errors(tmp_path, _VITE_PAGE.replace("</body>", f"{tag}</body>"))
    assert len(errors) == 1
    assert "inline <script>" in errors[0]


def _inspector_errors(names: list[str]) -> list[str]:
    return [e for e in check._check_resource_trees_are_populated(names) if check._INSPECTOR_DIR in e]


def test_a_wheel_without_the_page_or_its_script_is_refused(tmp_path):
    script = check._INSPECTOR_DIR + "assets/index-QPjJ1TBn.js"
    assert _inspector_errors([check._INSPECTOR_PAGE, script]) == []
    [no_script] = _inspector_errors([check._INSPECTOR_PAGE])
    assert "ships no script" in no_script
    no_page = _inspector_errors([script])
    assert no_page == [f"{check._INSPECTOR_PAGE} is declared but missing from the wheel"]
    assert len(_inspector_errors([])) == 2
    assert _errors(tmp_path, None) == [], "the page check leaves a missing page to the required files"


def _config(where: list[str], package_data: dict[str, list[str]]) -> dict:
    return {"tool": {"setuptools": {"packages": {"find": {"where": where}}, "package-data": package_data}}}


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout with one package in one folder and another in a second folder the build finds packages in."""
    monkeypatch.setattr(check, "_REPO_ROOT", tmp_path)
    (tmp_path / "hyperloom" / "program" / "one").mkdir(parents=True)
    (tmp_path / "hyperloom" / "program" / "one" / "a.json").write_text("{}", encoding="utf-8")
    (tmp_path / "hyperloom" / "libs" / "two" / "sub").mkdir(parents=True)
    (tmp_path / "hyperloom" / "libs" / "two" / "sub" / "b.yaml").write_text("x: 1\n", encoding="utf-8")
    return tmp_path


def test_declared_data_is_looked_for_in_the_folder_that_holds_the_package(tree: Path) -> None:
    """The wheel names a file by its path below the folder its package was found in, whichever folder that is."""
    config = _config(["hyperloom/program", "hyperloom/libs"], {"one": ["*.json"], "two.sub": ["*.yaml"]})
    assert check.package_place(config, "one") == tree / "hyperloom" / "program"
    assert check.package_place(config, "two.sub") == tree / "hyperloom" / "libs"
    assert check._check_declared_package_data_is_present(config, ["one/a.json", "two/sub/b.yaml"]) == []
    assert check._check_declared_package_data_is_present(config, ["one/a.json"]) == [
        "two.sub: declared 'two/sub/b.yaml' is missing from the wheel"
    ]


_CARRIED = ["arbor/__main__.py", "docs/hosts.md", ".claude/skills/dossier/SKILL.md"]
_LEFT_OUT = ["arbor/tests/test_loop.py", "arbor/tests/data/session.json", "arbor/__pycache__/loop.cpython-311.pyc"]
#: What somebody can leave in a clone's engine folder: a settings file, and a dossier the engine wrote there.
_UNTRACKED = [".claude/settings.local.json", "docs/dossier/model/summary.md"]
_WHOLE = [check._ENGINE_DIR + name for name in _CARRIED]


def _git(repo: Path, *args: str) -> None:
    """Run git in ``repo``, away from whatever repository the test run itself is in, and with no hook: a hooks
    folder of whoever runs the tests is theirs for their own repositories."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
    no_hooks = ["-c", f"core.hooksPath={os.devnull}"]
    subprocess.run(["git", "-C", str(repo), *identity, *no_hooks, *args], check=True, capture_output=True, env=env)


def _write(root: Path, names: list[str]) -> None:
    for name in names:
        path = root / check._ENGINE_DIR / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")


@pytest.fixture
def engine(tree: Path) -> dict:
    """The tree's engine folder with the files a wheel carries and the ones it leaves out, and the build's config."""
    _write(tree, [*_CARRIED, *_LEFT_OUT])
    config = _config(["hyperloom/program"], {})
    config["tool"]["setuptools"]["packages"]["find"]["exclude"] = ["*.tests", "*.tests.*"]
    return config


@pytest.fixture
def clone(tree: Path, engine: dict) -> Path:
    """The tree as a git repository that tracks every file of the engine but its bytecode."""
    _git(tree, "init", "-q")
    # ``-f``: whatever the ignore file of whoever runs the tests names, these are tracked.
    _git(tree, "add", "-f", "--", *(check._ENGINE_DIR + name for name in (*_CARRIED, *_LEFT_OUT[:2])))
    return tree


def test_the_engine_is_in_the_wheel_as_the_checkout_has_it_less_its_tests_and_bytecode(
    clone: Path, engine: dict
) -> None:
    """The engine is files the build copies, which no declaration names: a wheel that lacks one of them, or holds
    one the checkout does not track, is told by the file. Its tests are what packages.find excludes, wherever they
    are."""
    assert check._check_copied_folders_are_whole(engine, [*_WHOLE, "hyperloom/cli/main.py", check._ENGINE_DIR]) == []
    assert check._check_copied_folders_are_whole(engine, _WHOLE[:2]) == [
        f"the wheel lacks 1 of the copied folders' files, e.g. ['{_WHOLE[2]}']"
    ]
    [extra] = check._check_copied_folders_are_whole(
        engine, [*_WHOLE, *(check._ENGINE_DIR + name for name in _LEFT_OUT[:2])]
    )
    assert extra.startswith("the wheel has 2 entries in the copied folders that the checkout has not")
    [stale] = check._check_copied_folders_are_whole(engine, [*_WHOLE, check._ENGINE_DIR + "arbor/gone.py"])
    assert "arbor/gone.py" in stale


def test_a_file_git_does_not_track_in_the_engine_s_folder_is_not_the_engine_s(clone: Path, engine: dict) -> None:
    """The build copies whatever lies in the folder, so a file left there untracked is in the wheel. The folder's
    own listing would count it as expected; git's list does not, and the check names it."""
    _write(clone, _UNTRACKED)
    stray = sorted(check._ENGINE_DIR + name for name in _UNTRACKED)

    assert check._check_copied_folders_are_whole(engine, [*_WHOLE, *stray]) == [
        f"the wheel has 2 entries in the copied folders that the checkout has not, e.g. {stray}"
    ]
    assert check._check_copied_folders_are_whole(engine, _WHOLE) == [], (
        "left out of the wheel, an untracked file is nothing"
    )


def test_a_file_git_does_not_track_beside_ruppells_is_named(clone: Path, engine: dict) -> None:
    """The build copies ruppell's package and its runtime's sources to another place of the wheel."""
    sources = ["python/ruppell/cli.py", "runtime/build.sh"]
    for name in [*sources, "python/ruppell/notes.txt"]:
        path = clone / "hyperloom" / "tools" / "ruppell" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    _git(clone, "add", "-f", "--", *(f"hyperloom/tools/ruppell/{name}" for name in sources))
    shipped = [*_WHOLE, *(f"hyperloom/measure/_ruppell/{name}" for name in sources)]
    stray = "hyperloom/measure/_ruppell/python/ruppell/notes.txt"

    assert check._check_copied_folders_are_whole(engine, shipped) == []
    [extra] = check._check_copied_folders_are_whole(engine, [*shipped, stray])
    assert "['hyperloom/tools/ruppell/python/ruppell/notes.txt']" in extra
    [lacking] = check._check_copied_folders_are_whole(engine, shipped[:-1])
    assert "['hyperloom/tools/ruppell/runtime/build.sh']" in lacking


def test_a_tracked_file_that_is_gone_from_the_folder_is_still_the_engine_s(clone: Path, engine: dict) -> None:
    """What git tracks is the engine, also where the working tree lost a file: the wheel built there lacks it."""
    (clone / _WHOLE[1]).unlink()

    assert check._check_copied_folders_are_whole(engine, [_WHOLE[0], _WHOLE[2]]) == [
        f"the wheel lacks 1 of the copied folders' files, e.g. ['{_WHOLE[1]}']"
    ]


def test_in_a_worktree_the_engine_is_what_git_tracks_there(
    clone: Path, engine: dict, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worktree's ``.git`` is a file that names the repository, not a folder: it is a repository all the same."""
    _git(clone, "commit", "-q", "-m", "the engine")
    worktree = tmp_path_factory.mktemp("worktrees") / "second"
    _git(clone, "worktree", "add", "-q", "--detach", str(worktree))
    monkeypatch.setattr(check, "_REPO_ROOT", worktree)
    _write(worktree, _UNTRACKED[:1])

    assert (worktree / ".git").is_file()
    assert check._check_copied_folders_are_whole(engine, _WHOLE) == []
    [extra] = check._check_copied_folders_are_whole(engine, [*_WHOLE, check._ENGINE_DIR + _UNTRACKED[0]])
    assert _UNTRACKED[0] in extra


def test_in_a_tree_that_is_no_repository_the_engine_is_the_folder_s_files(tree: Path, engine: dict) -> None:
    """A tree unpacked from an sdist or an archive has no list of tracked files: there the engine is the files the
    folder holds, less its tests and bytecode, and a file somebody added there cannot be told from them."""
    assert not (tree / ".git").exists()
    assert check._check_copied_folders_are_whole(engine, _WHOLE) == []
    assert check._check_copied_folders_are_whole(engine, _WHOLE[:2]) == [
        f"the wheel lacks 1 of the copied folders' files, e.g. ['{_WHOLE[2]}']"
    ]
    _write(tree, _UNTRACKED)
    assert (
        check._check_copied_folders_are_whole(engine, [*_WHOLE, *(check._ENGINE_DIR + name for name in _UNTRACKED)])
        == []
    )


def test_a_repository_git_cannot_list_fails_the_check_and_is_not_read_as_a_plain_folder(
    tree: Path, engine: dict
) -> None:
    """Where the tree says it is a repository and git cannot list it, falling back to the folder's listing would
    pass the very file the list is asked for: the check says that it could not be made."""
    (tree / ".git").write_text(f"gitdir: {tree / 'gone'}\n", encoding="utf-8")

    [error] = check._check_copied_folders_are_whole(engine, _WHOLE)
    assert error.startswith(
        "git could not list the tracked files of the folders the build copies, so they are not checked: "
    )


def test_a_package_in_none_of_the_folders_is_an_error_by_its_name(tree: Path) -> None:
    """A package that moved to a folder the build is not told of ships nothing, and setuptools says nothing: the
    declaration is then an error here, and not a glob that matches no file."""
    config = _config(["hyperloom/program"], {"one": ["*.json"], "two.sub": ["*.yaml"]})
    assert check.package_place(config, "two.sub") is None
    assert check._check_declared_package_data_is_present(config, ["one/a.json"]) == [
        "two.sub: its folder is in none of the places packages are found in (packages.find where)"
    ]
