# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of ruppell behind a server's own profile control (RUPPELL_TORCH_PROFILER; no GPU, no server).

    PYTHONPATH=python python3 tests/test_torch_profiler_offline.py

The adapters wrap a stand-in runner and a stand-in scheduler that open, close and export their window with
`torch.profiler` as vLLM and SGLang do: vLLM before a step, through PyTorch's own trace handler; SGLang inside the step's
launch, or between two steps. The records are a synthetic run's. Checks that:
- the start-up is recorded, no step outside the window is, and the trace the framework asked for holds the steps that
  began and ended in it, with their kernels;
- with RUPPELL_DETAIL and RUPPELL_DETAIL_KINDS it holds the sample of the window's steps, and says how long after each
  the GPU was not recorded;
- a window some of whose kernels left no record gives no trace;
- a framework whose methods changed ends the process and says which, and so does vLLM's v1 model runner once it is made:
  nothing here hooks it, and the v2 runner only borrows functions of its module;
- a window opened where no adapter runs is an error to the framework.
"""

import contextlib
import glob
import gzip
import json
import os
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = tempfile.mkdtemp(prefix="ruppell-window-")
os.environ.update(RUPPELL_TORCH_PROFILER="1", RUPPELL_VLLM="1", RUPPELL_SGLANG="1", RUPPELL_OUT=OUT)

import torch
import torch.profiler

import ruppell
from ruppell.adapters import sglang, torch_profiler, vllm
from ruppell.view import synth
from test_adapter_offline import RUNNER, fake_vllm
from test_sglang_adapter_offline import batch

STEPS, CPU = 40, [torch.profiler.ProfilerActivity.CPU]
log = []
ruppell.detail = lambda on: log.append(on)
ruppell.flush = lambda complete=False: True
ruppell.step_begin = lambda step, stream=None, **fields: log.append(step)
ruppell.step_end = lambda step, stream=None, **fields: None
torch.cuda.synchronize = lambda: None


class GPUModelRunner:
    def load_model(self): ...

    def profile_run(self): ...

    def capture_model(self): ...

    def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False): ...

    def sample_tokens(self, grammar_output): ...


class Scheduler:
    """Its window opens in the launch of step ``start``, or by ``open()`` between two steps, and holds ``steps`` launches."""

    def __init__(self, start, steps, path):
        self.launched, self.start, self.steps, self.path = 0, start, steps, path
        self.forward_stream, self.waiting_queue, self.running_batch = "forward", [], NS(reqs=[])

    def open(self):
        self.profiler, self.end = (
            torch.profiler.profile(activities=CPU, with_stack=True),
            self.launched + self.steps + 1,
        )
        self.profiler.start()

    def init_model_worker(self): ...

    def get_next_batch_to_run(self, running_batch, last_batch): ...

    def run_batch(self, batch, pp_proxy_tensors=None):
        self.launched += 1
        if self.launched == self.start:
            self.open()
            self.end = self.start + self.steps
        if self.launched == getattr(self, "end", None):
            self.profiler.stop()
            self.profiler.export_chrome_trace(self.path)

    def process_batch_result(self, batch, result): ...

    def on_idle(self): ...

    def release_host_resources(self): ...


def install(adapter, detail=None, kinds=None):
    log.clear()
    adapter._state.update(
        mode="active", open=None, step=0, named=0, draft_tokens=0, sampling=detail, detail_kinds=kinds or {}
    )
    adapter._state.update(detail=True, detail_skip=("prefill", "mixed", "empty"))
    torch_profiler.install(adapter._state)


def vllm_window(first, last, out, **sampling):
    """Steps 1 to STEPS of a vLLM worker whose window is steps ``first`` to ``last``."""
    install(vllm, **sampling)
    kinds = {s: f["kind"] for s, f in RUN_STEPS.items()}
    vllm.step_fields = lambda step: {"kind": kinds[step]}
    runner, handler = (
        GPUModelRunner(),
        torch.profiler.tensorboard_trace_handler(out, worker_name="rank0", use_gzip=True),
    )
    for step in range(1, STEPS + 1):
        if step == first:
            profiler = torch.profiler.profile(activities=CPU, record_shapes=True, on_trace_ready=handler)
            profiler.start()
        if step == last + 1:
            profiler.stop()
        runner.execute_model(step)
        runner.sample_tokens(None)
    return glob.glob(f"{out}/rank0.*.pt.trace.json.gz")


def sglang_window(start, steps, at=None):
    path = os.path.join(tempfile.mkdtemp(dir=OUT), "id-TP-0.trace.json.gz")
    install(sglang)
    scheduler = Scheduler(start, steps, path)
    for step in range(1, STEPS + 1):
        if step == at:
            scheduler.open()
        scheduler.run_batch(batch("DECODE", ["a"], seq=[10 + step]))
    return path


def held(path):
    """The trace's steps, by the ruppell step of their GPU annotation; every kernel of it is in one of them."""
    with gzip.open(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    steps = [e["args"]["ruppell_step"] for e in events if e.get("cat") == "gpu_user_annotation"]
    kernels = {e["args"]["ruppell_step"] for e in events if e.get("cat") == "kernel"}
    assert kernels == set(steps), (kernels, steps)
    return steps, events


def main():
    vllm._patch_breakable = lambda: None
    vllm._runner_scope = sglang._scope = lambda name: contextlib.nullcontext()
    vllm.patch_runner(NS(GPUModelRunner=GPUModelRunner))
    sglang.patch_scheduler(NS(Scheduler=Scheduler, GenerationBatchResult=object))

    # vLLM: exactly the window's steps, recording switched on once and off again
    (trace,) = vllm_window(11, 20, tempfile.mkdtemp(dir=OUT))
    assert held(trace)[0] == list(range(11, 21)), held(trace)[0]
    assert log == [False, True, *range(11, 21), False], log

    # SGLang: the step in whose launch the window opens has begun already; opened between two steps, none is lost
    # (and the idle time a step `prepare` ended, between 15 and 16, is not said to be unrecorded)
    steps, events = held(sglang_window(11, 10))
    assert steps == list(range(12, 21)) and not any("unrecorded_us" in e.get("args", {}) for e in events)
    assert held(sglang_window(None, 10, at=11))[0] == list(range(11, 21))

    # a sample of the window: every prompt step, one decode step in 8
    (trace,) = vllm_window(5, 36, tempfile.mkdtemp(dir=OUT), detail=(1, 8), kinds={"mixed": (1, 1), "prefill": (1, 1)})
    steps, events = held(trace)
    prompt = [s for s in range(5, 37) if RUN_STEPS[s]["kind"] in ("mixed", "prefill")]
    assert set(prompt) < set(steps) and len(steps) - len(prompt) == 5, (steps, prompt)
    gaps = [e["args"].get("unrecorded_us", 0) for e in events if e.get("cat") == "user_annotation"]
    assert sum(gap > 0 for gap in gaps) >= 4, gaps

    # a kernel of the window whose record never came: no trace, rather than one with holes
    whole, ruppell.flush = ruppell.flush, lambda: False
    try:
        vllm_window(11, 20, out := tempfile.mkdtemp(dir=OUT))
    except RuntimeError as e:
        assert "no record of some kernels" in str(e) and not os.listdir(out)
    else:
        raise AssertionError("a trace with holes was written")
    ruppell.flush = whole

    # changed methods end the process, before anything is served
    code = "import ruppell.adapters.vllm as a, types; a.patch_runner(types.SimpleNamespace(GPUModelRunner=type('R', (), {})))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 1 and "does not match this vllm: load_model: missing" in done.stderr, done
    assert glob.glob(f"{OUT}/adapter_not_active-*.json")

    root = tempfile.mkdtemp(dir=OUT)
    fake_vllm(root, RUNNER)
    with open(f"{root}/vllm/v1/worker/gpu_model_runner.py", "w") as f:
        f.write("class GPUModelRunner:\n    def update_config(self): print('v2 borrows')\n")
    code = "import ruppell.adapters.vllm as a; a.register(); import vllm.v1.worker.gpu_model_runner as v1; "
    code += "v1.GPUModelRunner.update_config(None); v1.GPUModelRunner(); print('v1 serves')"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([*sys.path[:2], os.environ.get("PYTHONPATH", ""), root])}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 1 and done.stdout == "v2 borrows\n", done
    assert "the v1 model runner has no hooks" in done.stderr, done

    vllm._state["mode"] = None
    torch_profiler.install(vllm._state)
    try:
        torch.profiler.profile(activities=CPU).start()
    except RuntimeError as e:
        assert "not active" in str(e)
    else:
        raise AssertionError("a window opened with no adapter")
    print("torch profiler offline tests: OK")


if __name__ == "__main__":
    run = tempfile.mkdtemp(prefix="ruppell-synth-")
    synth.make(run, ranks=1, steps=STEPS, layers=2, mixed_every=9, prefill_every=13, counters=False)
    (rank,) = [d for d in glob.glob(f"{run}/*") if os.path.isdir(d)]
    with open(f"{rank}/steps.tsv") as f:
        lines = f.readlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("16\t"))
    began = int(lines[at].split("\t")[1])
    lines[at:at] = [f'{sglang.NAMED_BASE + 1}\t{began - 20 + 10 * k}\t{{"_cpu": {k}}}\n' for k in (1, 2)]
    with open(f"{rank}/steps.tsv", "w") as f:
        f.writelines(lines)
    os.rename(rank, f"{OUT}/{socket.gethostname().split('.')[0]}-{os.getpid()}")
    from ruppell.engine import Proc, process_dirs

    RUN_STEPS = Proc(process_dirs(OUT)[0]).step_fields
    main()
