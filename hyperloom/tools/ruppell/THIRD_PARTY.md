<!--
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
-->

# Third-party content

ruppell is MIT ([`LICENSE`](LICENSE)). One directory in it is not AMD's work. `REUSE.toml` carries the
machine-readable version of this table, and `reuse lint` checks it.

| Content | Origin | License | Why it is here |
| --- | --- | --- | --- |
| `runtime/third_party/nccl_profiler/*.h` | NCCL `v2.29.2-1`, `ext-profiler/example/nccl/`, unchanged | BSD-3-Clause, NVIDIA CORPORATION ([`LICENSE.txt`](runtime/third_party/nccl_profiler/LICENSE.txt)) | ruppell's NCCL profiler plugin (`runtime/src/nccl_profiler.cpp`) is built against NCCL's profiler-plugin interface |

ruppell links, at build or run time, against libraries it does not ship: the ROCm profiler SDK, HIP, PyTorch,
and for analysis numpy, DuckDB and pyarrow. Each is under its own license.
