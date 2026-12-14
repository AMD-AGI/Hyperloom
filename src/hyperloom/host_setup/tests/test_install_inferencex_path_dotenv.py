# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Installer-managed tool paths stay out of ``.env``, so a later install cannot read them back as operator overrides."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from .kernel_tools_harness import sourceable_kernel_tools


def _source_kernel_tools(tmp_path: Path, exports: dict[str, Path], then: str) -> str:
    repo_root = tmp_path / "repo"
    repo_root.mkdir(exist_ok=True)
    (tmp_path / "cache").mkdir(exist_ok=True)
    lines = [
        "set -euo pipefail",
        "export ANTHROPIC_API_KEY=sk-test ANTHROPIC_BASE_URL=https://api.anthropic.com",
        f"export REPO_ROOT={repo_root} USER_DATA_PATH={tmp_path} HYPERLOOM_CACHE_DIR={tmp_path / 'cache'}",
        f"export HYPERLOOM_RUNTIME_DIR={tmp_path / 'runtime'} KERNEL_AGENT_ENV={tmp_path / 'runtime' / 'env.sh'}",
        *(f"export {key}={value}" for key, value in exports.items()),
        f"source {sourceable_kernel_tools(tmp_path)}",
        then,
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE_"))}
    proc = subprocess.run(["bash", "-c", "\n".join(lines)], env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_the_inferencex_path_stays_out_of_dotenv(tmp_path: Path) -> None:
    dotenv = tmp_path / "repo" / ".env"
    dotenv.parent.mkdir()
    dotenv.write_text(f"INFERENCEX_PATH={tmp_path / 'old'}\n", encoding="utf-8")

    _source_kernel_tools(tmp_path, {"INFERENCEX_PATH": tmp_path / "InferenceX"}, "write_env_file")

    assert "INFERENCEX_PATH=" not in dotenv.read_text(encoding="utf-8")
