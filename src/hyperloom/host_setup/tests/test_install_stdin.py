# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""install.sh never reads its caller's stdin.

The run skill runs install.sh and the commands after it inside the container through one stdin
(``docker exec -i ... bash -s <<'LAUNCH'``). A child of install.sh that reads stdin -- apt-get, pip, git, the
interpreter -- would swallow the rest of that script, and the commands after install.sh would never run.
"""

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

INSTALL_SH = Path(__file__).resolve().parents[1] / "assets" / "install.sh"

# Stands in for every child of install.sh: it reads all of its stdin, as apt-get or pip may, then fails so the
# install stops at its first child.
_STDIN_READING_PYTHON = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    cat >> "$STDIN_LOG"
    exit 1
    """
)


def test_commands_after_install_in_the_same_stdin_still_run(tmp_path: Path) -> None:
    fake_python = tmp_path / "python"
    fake_python.write_text(_STDIN_READING_PYTHON, encoding="utf-8")
    fake_python.chmod(0o755)
    stdin_log = tmp_path / "stdin.log"
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "REPO_ROOT": str(repo_root),
        "USER_DATA_PATH": str(tmp_path / "data"),
        "PYTHON": str(fake_python),
        "INFERENCE_OPTIMIZER_FORCE_PYTHON": "1",
        "STDIN_LOG": str(stdin_log),
    }
    launch = f'bash "{INSTALL_SH}"\necho "after install rc=$?"\n'

    proc = subprocess.run(
        ["bash", "-s"], input=launch, env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120
    )

    assert "after install rc=1" in proc.stdout, proc.stdout + proc.stderr
    assert stdin_log.read_text(encoding="utf-8") == ""
