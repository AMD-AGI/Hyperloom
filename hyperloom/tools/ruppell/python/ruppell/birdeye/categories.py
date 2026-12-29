# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The kernel classifier's old home. It is `ruppell.classify` now, the one place every reader asks; this
module keeps the old import path working and defines nothing."""

from ruppell.classify import ATEN_CATEGORY, CATEGORIES, RULES, categorize, categorize_many, op_category

__all__ = ["ATEN_CATEGORY", "CATEGORIES", "RULES", "categorize", "categorize_many", "op_category"]
