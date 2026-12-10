# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``python -m hyperloom_multibranch``, the ``hyperloom-multibranch`` command: how ``hyperloom run``, ``final-only`` and
``hosted run`` hand a session over on the interpreter they run on."""

from hyperloom_multibranch.cli import main

raise SystemExit(main())
