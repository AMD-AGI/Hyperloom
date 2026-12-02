# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Every test here runs the same on a GPU host and on a CPU host."""

from hyperloom.measure.tests.gpu_free_host import (  # noqa: F401
    machine_in_an_empty_container,
    machine_without_readable_gpus,
)
