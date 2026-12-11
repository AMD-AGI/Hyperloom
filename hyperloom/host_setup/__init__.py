# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a bare host needs before Hyperloom runs on it: Hyperloom 1.x's installer, carried as it is, and the file in
the workspace that holds what it found.

``assets/install_baremetal.sh`` and ``assets/runtime_env.sh`` are 1.x's own, with one switch added
(``HYPERLOOM_SETUP_HOST_ONLY=1``): run for 2.0 the installer does its host phases (the base preflight, a framework
install when asked, the ROCm profiler hotfix) and leaves credentials alone. ``hyperloom setup`` runs it only when a
flag asks for one of those. Its tests are carried with it, in ``tests/``.

``hostfile`` is the installer's memory: the file it reads its earlier choices from and writes the next ones to. In
1.x that was the workspace's ``.env``, beside credentials; here it is a file under the workspace that only setup
reads, and it never holds a credential.
"""

from pathlib import Path

#: The carried scripts, shipped as package data.
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
#: The installer for a bare-metal host.
INSTALLER = ASSETS_DIR / "install_baremetal.sh"
#: The variable that makes the installer leave credentials and its own closing words out.
ENV_HOST_ONLY = "HYPERLOOM_SETUP_HOST_ONLY"

__all__ = ["ASSETS_DIR", "ENV_HOST_ONLY", "INSTALLER"]
