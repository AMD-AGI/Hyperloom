# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The wheel's checker (``tests/wheel_contents.py``), held to wheels made by hand.

No wheel is built here: a build needs the network for its tools. The ``checks`` workflow builds one and runs the
checker on it. These tests say that the checker finds what it is there to find.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

import wheel_contents

DECLARED = wheel_contents.project()["project"]
DIST = f"{DECLARED['name'].replace('-', '_')}-{DECLARED['version']}"
METADATA = (
    "Metadata-Version: 2.4\n"
    f"Name: {DECLARED['name']}\n"
    f"Version: {DECLARED['version']}\n"
    f"Requires-Python: {DECLARED['requires-python']}\n"
    f"License-Expression: {DECLARED['license']}\n"
    "Provides-Extra: llm\n"
    'Requires-Dist: openai>=1.50; extra == "llm"\n'
    "\nThe readme, where a line may say anything:\nRequires-Dist: nothing-at-all\n"
)


def _wheel(tmp_path: Path, add=(), drop=(), metadata: str = METADATA, scripts: dict | None = None) -> Path:
    """A wheel with what the tree's wheel must hold, every file empty; then with the changes asked for."""
    scripts = DECLARED["scripts"] if scripts is None else scripts
    names = {
        *wheel_contents.modules(),
        *wheel_contents.package_data(),
        *(f"{DIST}.data/data/{name}" for name in wheel_contents.data_files()),
        f"{DIST}.dist-info/licenses/LICENSE",
        f"{DIST}.dist-info/WHEEL",
        *add,
    } - set(drop)
    wheel = tmp_path / f"{DIST}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in sorted(names):
            archive.writestr(name, "")
        archive.writestr(f"{DIST}.dist-info/METADATA", metadata)
        archive.writestr(
            f"{DIST}.dist-info/entry_points.txt",
            "[console_scripts]\n" + "".join(f"{name} = {target}\n" for name, target in scripts.items()),
        )
    return wheel


def test_a_wheel_with_what_the_tree_declares_has_no_problem(tmp_path):
    assert len(wheel_contents.modules()) > 100 and "hyperloom/cli.py" in wheel_contents.modules()
    assert not any("/tests/" in name for name in wheel_contents.modules())
    assert wheel_contents.problems(_wheel(tmp_path)) == []


def test_a_wheel_anyone_may_have_carries_no_engine(tmp_path):
    carried = [f"{wheel_contents.ENGINE}arbor/__main__.py", f"{wheel_contents.ENGINE}arbor/tests/test_it.py"]
    (wrong,) = wheel_contents.problems(_wheel(tmp_path, add=carried))
    assert "carries the engine (2 files" in wrong and "HYPERLOOM_WHEEL_ENGINE" in wrong
    # A wheel built to carry it is held to that instead; the engine's own tests come along and are its own matter.
    assert wheel_contents.problems(_wheel(tmp_path, add=carried), carries_engine=True) == []
    (wrong,) = wheel_contents.problems(_wheel(tmp_path), carries_engine=True)
    assert "was to carry the engine" in wrong


@pytest.mark.parametrize(
    ("add", "said"),
    [
        (["arbor/__main__.py"], "holds arbor/, which is no package"),
        (["tests/test_cli.py"], "holds tests/, which is no package"),
        (["hyperloom-1.0/src/hyperloom/cli.py"], "holds hyperloom-1.0/, which is no package"),
        (["hyperloom/frontdoor/tests/test_x.py"], "a test folder's file: hyperloom/frontdoor/tests/test_x.py"),
        (["kernelforge/testing/fakes.py"], "a test folder's file: kernelforge/testing/fakes.py"),
        (["hyperloom/__pycache__/cli.cpython-312.pyc"], "a compiled file"),
    ],
)
def test_what_is_no_part_of_the_distribution_is_named(tmp_path, add, said):
    wrong = wheel_contents.problems(_wheel(tmp_path, add=add))
    assert len(wrong) == 1 and said in wrong[0]


def test_a_module_or_a_data_file_the_wheel_lacks_is_named(tmp_path):
    skill = "hyperloom/skills/hyperloom-optimize/SKILL.md"
    beside = f"{DIST}.data/data/.claude/skills/hyperloom-optimize/SKILL.md"
    wrong = wheel_contents.problems(_wheel(tmp_path, drop=["hyperloom/frontdoor/optimize.py", skill, beside]))
    assert len(wrong) == 3
    assert "lacks the module hyperloom/frontdoor/optimize.py" in wrong[0] and "__init__.py" in wrong[0]
    assert f"lacks the data file {skill}" in wrong[1]
    assert "lacks the data file .claude/skills/hyperloom-optimize/SKILL.md" in wrong[2]


def test_the_metadata_is_the_packaging_file_s(tmp_path):
    assert wheel_contents.problems(_wheel(tmp_path, metadata=METADATA.replace(DECLARED["version"], "9.9"))) == [
        f"the wheel's metadata lacks the line `Version: {DECLARED['version']}`"
    ]
    (wrong,) = wheel_contents.problems(_wheel(tmp_path, drop=[f"{DIST}.dist-info/licenses/LICENSE"]))
    assert wrong == "the wheel has no licence file in its metadata"


def test_a_requirement_outside_an_extra_is_named(tmp_path):
    """The package installs with nothing else, and ``hyperloom`` starts there: a requirement would end that."""
    needs = METADATA.replace("Provides-Extra: llm\n", "Requires-Dist: PyYAML>=6.0\nProvides-Extra: llm\n")
    (wrong,) = wheel_contents.problems(_wheel(tmp_path, metadata=needs))
    assert wrong == "the wheel requires a package at install, outside an extra: `Requires-Dist: PyYAML>=6.0`"


def test_the_commands_are_the_packaging_file_s(tmp_path):
    fewer = {name: target for name, target in DECLARED["scripts"].items() if name != "hyperloom-multibranch"}
    (wrong,) = wheel_contents.problems(_wheel(tmp_path, scripts=fewer))
    assert "hyperloom-multibranch" in wrong and wrong.startswith("the wheel's commands are")
    moved = {**DECLARED["scripts"], "hyperloom": "hyperloom.elsewhere:main"}
    assert len(wheel_contents.problems(_wheel(tmp_path, scripts=moved))) == 1


def test_an_environment_without_the_installed_wheel_is_said_so(tmp_path):
    """Its Python is this one, which has the tree itself or nothing: either way, no installed wheel was started."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (bin_ / "python").chmod(0o755)
    (wrong,) = wheel_contents.started(tmp_path)
    assert "the tree's own package" in wrong or "does not import" in wrong


def test_the_script_s_exit_code_is_its_answer(tmp_path, capsys):
    assert wheel_contents.main([str(_wheel(tmp_path))]) == 0
    assert "holds what it should" in capsys.readouterr().out
    assert wheel_contents.main([str(_wheel(tmp_path, add=["tests/test_cli.py"]))]) == 1
    out = capsys.readouterr()
    assert "1 problem(s)" in out.out and "holds tests/" in out.err
    with pytest.raises(SystemExit) as exit_:
        wheel_contents.main([])
    assert exit_.value.code == 2
