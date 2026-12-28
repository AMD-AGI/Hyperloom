# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What ``examples/`` holds: the quickstart page, and one folder a kind of example."""

from __future__ import annotations

import subprocess
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
#: KernelForge's three examples, at the places its own files name: the end-to-end check's workload starts
#: ``examples/triton-softmax-forge-loop/run_example.sh`` by that path, and two of the package's tests and its
#: knowledge pages name the two vector-add folders.
KERNELFORGE = {"flydsl2asm-vector-add", "triton2asm-vector-add", "triton-softmax-forge-loop"}
#: The top of ``examples/``: the quickstart page, one folder a kind, and KernelForge's three.
TOP = {"README.md", "agentx", "program", "skills", "workflow-defs"} | KERNELFORGE


def _tracked_below(folder: str) -> set[str]:
    """The names directly below ``folder`` that hold a tracked file."""
    listed = subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "ls-files", "--", folder], capture_output=True, text=True, check=True
    )
    depth = len(Path(folder).parts)
    return {Path(line).parts[depth] for line in listed.stdout.splitlines()}


def test_examples_holds_its_page_and_one_folder_a_kind() -> None:
    """An example added at the top of ``examples/`` belongs in one of its folders: in ``program`` when it is
    something a session of the program is started with."""
    assert _tracked_below("examples") == TOP


def test_the_program_folder_s_page_names_everything_the_folder_holds() -> None:
    held = _tracked_below("examples/program") - {"README.md"}
    page = (_REPO_ROOT / "examples" / "program" / "README.md").read_text(encoding="utf-8")

    assert held, "examples/program holds nothing"
    assert [name for name in sorted(held) if f"[`{name}/`]" not in page] == []
