# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What the framework adapters share."""

from __future__ import annotations

import json
import logging
import os
import socket
import sys
from typing import List

log = logging.getLogger(__name__)

#: The file an adapter that could not attach leaves in the run directory, one a process:
#: adapter_not_active-<host>-<pid>.json. `ruppell check` reads them (not_attached).
NOT_ACTIVE = "adapter_not_active"


def not_active(adapter: str, problems: List[str]) -> str:
    """An adapter that found its framework's methods changed does not attach: it wraps nothing, so the
    process has no steps and no scopes. The tool is loaded all the same, and it starts with kernel records
    on: left so, the server would run with every kernel recorded, at the tracer's full cost, for records no
    analysis can use. So the records are switched off for this process, and the run is told why.

    - **Kernel records:** through the tool when it is running here; else by RUPPELL_DISPATCH=0 in this
      process's environment, which the tool reads when it starts (the profiler starts it with the GPU
      runtime, often after the adapter is imported). The runtime's API calls are still recorded: they are a
      small part of the cost.
    - **The cause:** a file in the run directory (NOT_ACTIVE), which `ruppell check` reports and fails on.
      A file, not a record: the tool may not be running yet to take one.

    Returns what was done, for the adapter's own line on stderr. With RUPPELL_TORCH_PROFILER=1 it ends the process."""
    done = "its kernel records are switched off"
    try:
        from ruppell import _lib

        lib = _lib.tool()
        if lib is not None and lib.ruppell_active() == 1:
            lib.ruppell_detail(0)
        else:
            os.environ["RUPPELL_DISPATCH"] = "0"
    except Exception as e:
        # a tool that does not load traces nothing
        log.debug("the kernel records could not be switched off", exc_info=True)
        done = f"its kernel records could not be switched off ({type(e).__name__}: {e})"
    out = os.environ.get("RUPPELL_OUT")
    if out:
        try:
            os.makedirs(out, exist_ok=True)
            path = os.path.join(out, f"{NOT_ACTIVE}-{socket.gethostname()}-{os.getpid()}.json")
            with open(path, "w") as f:
                json.dump(
                    {
                        "adapter": adapter,
                        "pid": os.getpid(),
                        "host": socket.gethostname(),
                        "problems": list(problems),
                        "argv": sys.argv[:6],
                        "kernel_records": done,
                    },
                    f,
                )
        except OSError as e:
            done += f"; the run directory could not be told ({e})"
    if os.environ.get("RUPPELL_TORCH_PROFILER") == "1":  # the server's profile would be taken by nobody
        raise SystemExit(f"[ruppell] the {adapter} adapter does not match this {adapter}: {'; '.join(problems)}")
    return done


def not_attached(run_dir: str) -> List[dict]:
    """The adapters that did not attach in a run (not_active's files), for `ruppell check`."""
    out = []
    try:
        names = sorted(n for n in os.listdir(run_dir) if n.startswith(NOT_ACTIVE + "-") and n.endswith(".json"))
    except OSError:
        return out
    for n in names:
        try:
            with open(os.path.join(run_dir, n)) as f:
                out.append(json.load(f))
        except (OSError, ValueError):
            out.append({"file": n, "problems": ["unreadable"]})
    return out
