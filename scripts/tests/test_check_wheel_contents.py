# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for scripts/check_wheel_contents.py: where it looks for the data a package declares, and the Inspector page
checks: shipped with its script, self-contained, no inline scripts."""

from __future__ import annotations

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


def test_the_engine_is_in_the_wheel_as_the_checkout_has_it_less_its_tests_and_bytecode(tree: Path) -> None:
    """The engine is files the build copies, which no declaration names: a wheel that lacks one of them, or holds
    one the checkout does not, is told by the file. Its tests are what packages.find excludes, wherever they are."""
    config = _config(["hyperloom/program"], {})
    config["tool"]["setuptools"]["packages"]["find"]["exclude"] = ["*.tests", "*.tests.*"]
    carried = ["arbor/__main__.py", "docs/hosts.md", ".claude/skills/dossier/SKILL.md"]
    left_out = ["arbor/tests/test_loop.py", "arbor/tests/data/session.json", "arbor/__pycache__/loop.cpython-311.pyc"]
    for name in (*carried, *left_out):
        path = tree / check._ENGINE_DIR / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    whole = [check._ENGINE_DIR + name for name in carried]

    assert check._check_engine_is_whole(config, [*whole, "hyperloom/cli/main.py", check._ENGINE_DIR]) == []
    assert check._check_engine_is_whole(config, whole[:2]) == [
        f"the wheel lacks 1 of the engine's files, e.g. ['{whole[2]}']"
    ]
    [extra] = check._check_engine_is_whole(config, [*whole, *(check._ENGINE_DIR + name for name in left_out[:2])])
    assert extra.startswith(f"the wheel has 2 entries below {check._ENGINE_DIR} that are not the engine's")
    [stale] = check._check_engine_is_whole(config, [*whole, check._ENGINE_DIR + "arbor/gone.py"])
    assert "arbor/gone.py" in stale


def test_a_package_in_none_of_the_folders_is_an_error_by_its_name(tree: Path) -> None:
    """A package that moved to a folder the build is not told of ships nothing, and setuptools says nothing: the
    declaration is then an error here, and not a glob that matches no file."""
    config = _config(["hyperloom/program"], {"one": ["*.json"], "two.sub": ["*.yaml"]})
    assert check.package_place(config, "two.sub") is None
    assert check._check_declared_package_data_is_present(config, ["one/a.json"]) == [
        "two.sub: its folder is in none of the places packages are found in (packages.find where)"
    ]
