# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The installers and Python agree on the unset-USER_DATA_PATH default."""

from __future__ import annotations

import subprocess
from pathlib import Path

from hyperloom.common.workspace import default_workspace_root

from hyperloom.host_setup.tests._kernel_tools_harness import RUNTIME_ENV_SH


def test_the_installers_default_is_the_python_default(tmp_path, monkeypatch):
    """install.sh, install_baremetal.sh and local_setup.sh take the default from runtime_env.sh."""
    monkeypatch.chdir(tmp_path)
    shell = subprocess.run(
        ["bash", "-c", '. "$1" && runtime_env_default_workspace_root', "bash", str(RUNTIME_ENV_SH)],
        capture_output=True,
        text=True,
        check=True,
    )

    assert Path(shell.stdout) == default_workspace_root()
