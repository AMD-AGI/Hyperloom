# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``python -m hyperloom_multibranch``, the ``hyperloom-multibranch`` command: how ``hyperloom`` hands its multi-branch
commands (``run``, ``final-only``, ``review``, ``inspect``, ``hosted run``) over on the interpreter it runs on."""

from hyperloom_multibranch.cli import main

raise SystemExit(main())
