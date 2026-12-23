# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where the recorded answers these tests read are.

The answers of the recipe sources and of two servers' ``--help``, and one smoke run's result, are files in
``examples/agentx/recorded`` of the checkout, one folder a source. They are read from a checkout alone: no
installed package carries them.
"""

from __future__ import annotations

from pathlib import Path

from hyperloom_common.checkout import checkout_of

#: ``examples/agentx/recorded`` of the checkout these tests run in, wherever that checkout keeps the package.
RECORDED = checkout_of(Path(__file__).resolve().parents[1]) / "examples" / "agentx" / "recorded"
