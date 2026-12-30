# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for scripts/check_cli_references.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from check_cli_references import check, main

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A tree with the package ``hyperloom`` in the first of the two folders its build finds packages in."""
    (tmp_path / "pyproject.toml").write_text(
        '[tool.setuptools.packages.find]\nwhere = ["hyperloom/program", "hyperloom/libs"]\n', encoding="utf-8"
    )
    (tmp_path / "hyperloom" / "program" / "hyperloom" / "agents" / "example" / "runtime").mkdir(parents=True)
    (tmp_path / "hyperloom" / "program" / "hyperloom" / "agents" / "example" / "runtime" / "cli.py").write_text(
        'if __name__ == "__main__":\n    main()\n', encoding="utf-8"
    )
    (tmp_path / "hyperloom" / "program" / "hyperloom" / "tool.py").write_text("def main(): ...\n", encoding="utf-8")
    return tmp_path


def _skill(root: Path, body: str) -> None:
    (root / "SKILL.md").write_text(body, encoding="utf-8")


def test_resolvable_references_pass(root: Path) -> None:
    (root / "hyperloom" / "program" / "hyperloom" / "served").mkdir(parents=True)
    (root / "hyperloom" / "program" / "hyperloom" / "served" / "__main__.py").write_text(
        'if __name__ == "__main__":\n    main()\n', encoding="utf-8"
    )
    _skill(
        root,
        "python3 -m hyperloom run --model m\n"
        '"$PYTHON" -m hyperloom check "$MODEL_PATH"\n'
        "python -m hyperloom.agents.example.runtime.cli prepare --request r\n"
        '"$PYTHON" -m pip install x\n'
        "python3 -m hyperloom.served --host 0.0.0.0 --port 8787\n"
        'python3 -m hyperloom review show --session "$S"\n'
        "python3 -m atom.entrypoints.openai_server --help\n"
        'python3 "$REPO_ROOT/hyperloom/program/hyperloom/tool.py" x\n'
        "run `python -m hyperloom <command>` for help\n"
        'git commit -m "msg"\n',
    )
    assert check(root) == []


def test_unresolvable_references_are_reported(root: Path) -> None:
    _skill(
        root,
        "python -m runtime.cli prepare\n"
        "python -m hyperloom.agents.example.cli prepare\n"
        "python -m hyperloom recover-session --session-dir s\n"
        "python3 -m hyperloom optimize --model m\n"
        'python -m hyperloom session events "$S"\n'
        "python3 hyperloom/program/hyperloom/tools/gone.py; python3 src/hyperloom/tool.py\n"
        "python -m hyperloom.tool\n",
    )
    assert check(root) == [
        "SKILL.md:1: module runtime.cli is not a hyperloom/kernelforge module",
        "SKILL.md:2: module hyperloom.agents.example.cli is not runnable with -m",
        "SKILL.md:3: `hyperloom recover-session` is not a hyperloom command",
        "SKILL.md:4: `hyperloom optimize` is not a hyperloom command",
        "SKILL.md:5: `hyperloom session` is not a hyperloom command",
        "SKILL.md:6: script hyperloom/program/hyperloom/tools/gone.py does not exist",
        "SKILL.md:6: script src/hyperloom/tool.py does not exist",
        "SKILL.md:7: module hyperloom.tool is not runnable with -m",
    ]
    assert main([str(root)]) == 1


def test_a_module_is_found_in_each_folder_the_build_finds_packages_in(root: Path) -> None:
    """The tree here has modules of the one package in two folders, so that each folder is seen to be looked in."""
    package = root / "hyperloom" / "libs" / "hyperloom" / "served"
    package.mkdir(parents=True)
    (package / "__main__.py").write_text('if __name__ == "__main__":\n    main()\n', encoding="utf-8")
    _skill(
        root,
        "python3 -m hyperloom.served --port 8787\n"
        "python -m hyperloom.agents.example.runtime.cli prepare\n"
        "python -m kernelforge.cli\n",
    )
    assert check(root) == ["SKILL.md:3: module kernelforge.cli is not runnable with -m"]


def test_a_program_that_is_no_package_of_the_build_is_held_to_its_own_folder(root: Path) -> None:
    """A module of it must be there and run. A package of the same name in a folder the build finds packages in does
    not stand in for it."""
    _skill(root, "python3 -m arbor run --out x\npython -m arbor.absent\npython -m arbor.helper\n")
    guarded = 'if __name__ == "__main__":\n    main()\n'
    for file, body in (
        ("hyperloom/campaign/arbor/__main__.py", guarded),
        ("hyperloom/campaign/arbor/helper.py", "def main(): ...\n"),
        ("hyperloom/program/arbor/absent.py", guarded),
    ):
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).write_text(body, encoding="utf-8")
    assert check(root) == [
        "SKILL.md:2: module arbor.absent is not runnable with -m",
        "SKILL.md:3: module arbor.helper is not runnable with -m",
    ]


def test_repository_references_resolve() -> None:
    assert check(REPO_ROOT) == []
