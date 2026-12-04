# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Profile-trace analysis. This package finds, reads and self-certifies a profile's trace files; ``hl_trace`` is
Hyperloom's trace digest, the analysis every reader uses, and ``tracelens`` keeps TraceLens's analysis, run beside it as
optional reference material."""

from __future__ import annotations

from ._capture_shapes import discover_capture_folder, is_capture_fragment
from ._trace_inputs import count_gpu_kernel_events, discover_trace_inputs

__all__ = [
    "count_gpu_kernel_events",
    "discover_capture_folder",
    "discover_trace_inputs",
    "is_capture_fragment",
]
