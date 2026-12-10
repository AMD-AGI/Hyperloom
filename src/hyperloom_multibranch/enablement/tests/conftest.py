# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A fake toolbox's submit log and blob store are kept below pytest's base temporary directory."""

from hyperloom.measure.tests.gpu_free_host import own_test_scratch  # noqa: F401  (autouse fixture)
