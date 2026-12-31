# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Keep a process that faults the GPU from dumping its memory to disk, and from outliving the fault.

After a GPU fault ROCr writes the process's GPU memory into its working directory (``gpucore.<pid>.gpu``), one file per
process and as large as the memory it held: 35 GB for one generated tuner, 154 GiB for each rank of a large model's
server. ROCr reads ``HSA_DISABLE_COREDUMP_ON_EXCEPTION`` once at runtime load, and also skips the dump whenever
``RLIMIT_CORE``'s soft limit is 0 at fault time.

With that limit at 0 HIP also keeps the process from being aborted, unless ``HIP_SKIP_ABORT_ON_GPU_ERROR`` is 0. A fault
on a queue HIP made still fails the next HIP call; one on a queue made through HSA is reported to nobody, and a rank
that waits on that queue spins for ever.
"""

from __future__ import annotations

NO_GPU_COREDUMP_ENV = {"HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"}
ABORT_ON_GPU_FAULT_ENV = {"HIP_SKIP_ABORT_ON_GPU_ERROR": "0"}


def forbid_core_dumps(pid: int = 0) -> None:
    """Set the core file limit of ``pid`` (this process when 0) to 0, the hard limit too, so nothing it starts can raise
    it back."""
    import resource

    resource.prlimit(pid, resource.RLIMIT_CORE, (0, 0))


__all__ = ["ABORT_ON_GPU_FAULT_ENV", "NO_GPU_COREDUMP_ENV", "forbid_core_dumps"]
