# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""ruppell behind a server's own profile control (RUPPELL_TORCH_PROFILER=1).

vLLM and SGLang open their profile window by making a `torch.profiler.profile`, starting it, stopping it and having it
export a trace. `Recording` takes that class's place, so the framework's own control decides which engine steps are
recorded and where the trace goes. The start-up, with every graph captured, is always recorded; a step outside the
window leaves nothing, and one that did not both begin and end in it is not in the trace. The trace holds this process
alone, in the PyTorch profiler's form, and is written before the framework goes on, as the PyTorch profiler's is.
"""

from __future__ import annotations

import os
import socket

from ruppell.adapters.detail_rule import RECORDING, closed


class Recording:
    profiler = None  # Kineto's own, which vLLM asks for before it adds metadata
    adapter: dict = {}  # the state of the framework's adapter in this process

    def __init__(self, *, on_trace_ready=None, **_kineto):
        self._ready = on_trace_ready

    def start(self) -> None:
        if self.adapter["mode"] != "active":
            raise RuntimeError("ruppell's adapter is not active in the process that runs the model")
        self.adapter[RECORDING] = []

    def stop(self) -> None:
        import torch

        import ruppell

        steps, self.adapter[RECORDING] = self.adapter[RECORDING], None
        torch.cuda.synchronize()
        closed(self.adapter)
        if not ruppell.flush():
            raise RuntimeError("ruppell has no record of some kernels of the window")
        self._steps = [step for step in steps if step != self.adapter["open"]]
        if self._ready is not None:
            self._ready(self)

    def export_chrome_trace(self, path: str, **_kineto) -> None:
        from ruppell.export.torch_profiler import export_steps

        process = f"{socket.gethostname().split('.')[0]}-{os.getpid()}"  # as the tool names its directory
        export_steps(os.path.join(os.environ["RUPPELL_OUT"], process), self._steps, path)


def install(adapter: dict) -> None:
    """Take the PyTorch profiler's place in the framework whose adapter keeps its state in ``adapter``."""
    if os.environ.get("RUPPELL_TORCH_PROFILER") != "1":
        return
    import torch.profiler

    adapter[RECORDING] = None
    Recording.adapter = adapter
    torch.profiler.profile = Recording
