# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``python -m hyperloom``: the ``hyperloom`` command."""

from __future__ import annotations

import sys

from hyperloom.cli import main

sys.exit(main())
