# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for scripts/check_optimizer_references.py."""

from __future__ import annotations

import subprocess
from pathlib import Path

from check_optimizer_references import LISTS_DIR, PRODUCTION_LIST, TESTS_LIST, check, count_references, shrink


def _tree(root: Path, files: dict[str, str], production: str = "", tests: str = "") -> Path:
    files = {**files, f"{LISTS_DIR}/{PRODUCTION_LIST}": production, f"{LISTS_DIR}/{TESTS_LIST}": tests}
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    return root


def test_every_way_of_naming_the_packages_counts_and_their_namesakes_do_not(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "src/hyperloom/measure/a.py": (
                "from hyperloom.inference_optimizer.session import paths\n"
                "import hyperloom.orchestrator\n"
                'SCRIPT = HERE / "inference_optimizer" / "assets"\n'
                '_COMMAND = ("-m", "hyperloom.orchestrator.conc_sweep.cli")\n'
            ),
            "docs/page.md": "see `orchestrator/loop/coordinator.py` and src/hyperloom/inference_optimizer/SKILL.md\n",
            "docs/prose.md": "The orchestrator. It reads INFERENCE_OPTIMIZER_ASSET_ROOT; pip install hyperloom-inference_optimizer\n",
            "src/hyperloom/measure/tests/test_a.py": "from hyperloom.orchestrator.tests._fixtures import card\n",
            "src/hyperloom/orchestrator/loop.py": "import hyperloom.orchestrator.state\n",
            "src/hyperloom/inference_optimizer/cli.py": "import hyperloom.inference_optimizer.session\n",
            "docs/reference/upgrade.md": "`hyperloom.inference_optimizer.cli` is gone\n",
        },
    )

    assert count_references(root) == {
        PRODUCTION_LIST: {"src/hyperloom/measure/a.py": 4, "docs/page.md": 2},
        TESTS_LIST: {"src/hyperloom/measure/tests/test_a.py": 1},
    }


def test_a_tree_that_matches_its_lists_passes(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {"a.py": "import hyperloom.orchestrator\n", "tests/test_a.py": "import hyperloom.orchestrator\n"},
        production="a.py 1\n",
        tests="tests/test_a.py 1\n",
    )

    assert check(root) == ([], [])


def test_a_new_reference_is_refused_whether_or_not_its_file_is_listed(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "a.py": "import hyperloom.orchestrator\nimport hyperloom.inference_optimizer\n",
            "b.sh": "ls orchestrator/x\n",
        },
        production="a.py 1\n",
    )

    grown, stale = check(root)

    assert grown == [
        f"a.py: 2 references to the optimizer packages, 1 in {PRODUCTION_LIST}",
        f"b.sh: 1 references to the optimizer packages, 0 in {PRODUCTION_LIST}",
    ]
    assert stale == []


def test_a_cleared_reference_fails_until_the_lists_are_lowered(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {"a.py": "import hyperloom.orchestrator\n", "tests/test_a.py": "import os\n"},
        production="a.py 2\ngone.py 1\n",
        tests="tests/test_a.py 3\n",
    )

    assert check(root) == (
        [],
        [
            f"a.py: 1 references to the optimizer packages, 2 in {PRODUCTION_LIST}",
            f"gone.py: 0 references to the optimizer packages, 1 in {PRODUCTION_LIST}",
            f"tests/test_a.py: 0 references to the optimizer packages, 3 in {TESTS_LIST}",
        ],
    )

    shrink(root)

    assert check(root) == ([], [])
    assert (root / LISTS_DIR / PRODUCTION_LIST).read_text(encoding="utf-8") == "a.py 1\n"
    assert (root / LISTS_DIR / TESTS_LIST).read_text(encoding="utf-8") == ""
