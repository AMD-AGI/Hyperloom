# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Start-up hook: the ROCm profiler SDK loaded before HIP, in every Python process (`ruppell run`).

`ruppell run` puts this directory first on PYTHONPATH on ROCm. At interpreter start, before any
framework imports torch and so before HIP and HSA load, it loads the tool (RUPPELL_TOOL_LIB),
which links the profiler SDK, into the process's global symbols, as a preload would. The SDK then
initializes when HIP registers with it, finding the tool already loaded. That is how SGLang's
schedulers ran in the configuration that worked: the tool preloaded, and
ROCPROFILER_LIBRARY_CTOR already reset to 0 by the parent's SDK.

Why: left to load when HSA does, the SDK's kernel dispatch tracing crashed SGLang 0.5.22 on ROCm
7.2.4 (MI350X): a decode graph replay, submitted by HIP as one batch of packets, faulted in ROCr's
InterceptQueue. The tool preloaded into every process fixed it, but traced 1042 processes of one
server, its start-up compiling a Rust extension. Loaded with dlopen under
ROCPROFILER_LIBRARY_CTOR=1 (the SDK initializing in its own constructor, before the tool's), from a
preloaded library's constructor or from here, the process crashed at once (SIGSEGV), so this hook
leaves that variable unset.
Python processes only, after the dynamic loader has finished: here. RUPPELL_ROCM_EARLY_INIT=0 turns
it off.

It shadows any other sitecustomize on the path, so it runs that one afterwards: the next one on
sys.path after its own directory. Another hook that chains the same way can then stand before or after
this one on PYTHONPATH, as a host's own may, and each runs once.
"""

import os
import sys


def _load_tool():
    tool = os.environ.get("RUPPELL_TOOL_LIB")
    if not tool or os.environ.get("RUPPELL_ROCM_EARLY_INIT", "1") == "0":
        return
    if os.environ.get("ROCPROFILER_LIBRARY_CTOR", "") not in ("", "0", "false", "False"):
        print(
            f"[ruppell] ROCPROFILER_LIBRARY_CTOR is set: not loading the tool early in pid {os.getpid()} "
            "(dlopen under it crashes)",
            file=sys.stderr,
            flush=True,
        )
        return
    try:
        import ctypes

        ctypes.CDLL(tool, mode=ctypes.RTLD_GLOBAL)
    except Exception as e:  # never break interpreter start-up
        print(f"[ruppell] early SDK initialization failed in pid {os.getpid()}: {e}", file=sys.stderr, flush=True)

        import logging

        logging.getLogger("ruppell._rocm_early").debug("early SDK initialization failed", exc_info=True)


def _chain():
    """Run the sitecustomize this one shadows, if any: the first after this directory on sys.path. One
    found before it has already run, and run again it would run this one again."""
    here = os.path.dirname(os.path.abspath(__file__))
    paths = [os.path.abspath(p) if p else "" for p in sys.path]
    start = paths.index(here) + 1 if here in paths else 0
    for p in sys.path[start:]:
        if not p or os.path.abspath(p) == here:
            continue
        f = os.path.join(p, "sitecustomize.py")
        if os.path.isfile(f):
            try:
                import importlib.util

                spec = importlib.util.spec_from_file_location("sitecustomize", f)  # a hook may act by this name only
                spec.loader.exec_module(importlib.util.module_from_spec(spec))
            except Exception as e:
                print(f"[ruppell] the shadowed sitecustomize ({f}) failed: {e}", file=sys.stderr, flush=True)

                import logging

                logging.getLogger("ruppell._rocm_early").debug("the shadowed sitecustomize failed", exc_info=True)
            return


_load_tool()
_chain()
