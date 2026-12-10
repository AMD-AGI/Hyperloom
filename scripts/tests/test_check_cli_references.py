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
    (tmp_path / "src" / "hyperloom" / "agents" / "example" / "runtime").mkdir(parents=True)
    (tmp_path / "src" / "hyperloom" / "agents" / "example" / "runtime" / "cli.py").write_text(
        'if __name__ == "__main__":\n    main()\n', encoding="utf-8"
    )
    (tmp_path / "src" / "hyperloom" / "tool.py").write_text("def main(): ...\n", encoding="utf-8")
    return tmp_path


def _skill(root: Path, body: str) -> None:
    (root / "SKILL.md").write_text(body, encoding="utf-8")


def test_resolvable_references_pass(root: Path) -> None:
    for package in ("hyperloom_kb", "hyperloom_multibranch"):
        (root / "src" / package).mkdir(parents=True)
        (root / "src" / package / "__main__.py").write_text(
            'if __name__ == "__main__":\n    main()\n', encoding="utf-8"
        )
    _skill(
        root,
        "python3 -m hyperloom optimize --model m\n"
        'python -m hyperloom session events "$S"\n'
        '"$PYTHON" -m hyperloom check "$MODEL_PATH"\n'
        "python -m hyperloom.agents.example.runtime.cli prepare --request r\n"
        '"$PYTHON" -m pip install x\n'
        "python3 -m hyperloom_kb --host 0.0.0.0 --port 8787\n"
        'python3 -m hyperloom_multibranch review show --session "$S"\n'
        "python3 -m atom.entrypoints.openai_server --help\n"
        'python3 "$REPO_ROOT/src/hyperloom/tool.py" x\n'
        "run `python -m hyperloom <command>` for help\n"
        'git commit -m "msg"\n',
    )
    assert check(root) == []


def test_legacy_removed_module_reference_allowed(root: Path) -> None:
    _skill(root, "Do not run `python -m hyperloom.inference_optimizer.cli optimize` yourself.\n")
    assert check(root) == []


def test_unresolvable_references_are_reported(root: Path) -> None:
    _skill(
        root,
        "python -m runtime.cli prepare\n"
        "python -m hyperloom.agents.example.cli prepare\n"
        "python -m hyperloom recover-session --session-dir s\n"
        "python -m hyperloom session dump\n"
        "python3 src/hyperloom/tools/gone.py\n"
        "python -m hyperloom.tool\n",
    )
    assert check(root) == [
        "SKILL.md:1: module runtime.cli is not a hyperloom/kernelforge module",
        "SKILL.md:2: module hyperloom.agents.example.cli is not runnable with -m",
        "SKILL.md:3: `hyperloom recover-session` is not a hyperloom command",
        "SKILL.md:4: `hyperloom session dump` is not a session command",
        "SKILL.md:5: script src/hyperloom/tools/gone.py does not exist",
        "SKILL.md:6: module hyperloom.tool is not runnable with -m",
    ]
    assert main([str(root)]) == 1


def test_repository_references_resolve() -> None:
    assert check(REPO_ROOT) == []
