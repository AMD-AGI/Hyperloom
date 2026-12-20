# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""No module directly under ``arbor/`` takes a name the standard library already has. ``arbor/`` is ``sys.path[0]``
whenever one of its modules is run as a script, and from there an ``import platform`` inside Arbor read
``arbor/platform.py`` instead of the standard library's, so ``arbor/execute/preflight.py`` lost ``platform.uname()``.
A package deeper in the tree is only on the path when a script inside it is run that way, so the rule is the one
directory that is always there."""

from __future__ import annotations

import sys
from pathlib import Path

ARBOR = Path(__file__).resolve().parents[1]


def test_no_module_of_arbor_s_own_takes_a_standard_library_name():
    shadowed = sorted(p.name for p in ARBOR.glob("*.py") if p.stem in sys.stdlib_module_names)
    assert not shadowed, (f"these would be imported in place of the standard library's module of the same name, "
                          f"from anything run with arbor/ on the path: {shadowed}")
