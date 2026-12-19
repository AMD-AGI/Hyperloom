# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the DLRMv4 training adapter, no GPU, no torch, no trainer.

    PYTHONPATH=python python3 tests/test_dlrm_adapter_offline.py

A fake `generative_recommenders` package with the trainer's signatures (the
DLRMv4 training the adapter was written against), a fake `torch` (grad mode and CUDAGraph only), and
ruppell's step API recorded instead of launched. Checks: the sitecustomize hook
installs the adapter only with RUPPELL_DLRM=1; the post-import patches find
their functions; the step sequence is startup, then one training step per
progress() under grad (each closed when the next opens), an eval named step from
the training pipeline's detach() to the next training step, eval progress()
under no_grad opening no step, a window boundary, and cleanup; the
targets-only paths run inside their module's scope; a trainer whose
signatures differ is left alone.
"""

import os
import subprocess
import sys
import tempfile
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.abspath(os.path.join(HERE, "..", "python"))
SITE = os.path.join(PY, "ruppell", "adapters", "dlrm", "site")

TORCH = """
_grad = [True]
def is_grad_enabled(): return _grad[0]
class _NoGrad:
    def __enter__(self): _grad[0] = False
    def __exit__(self, *a): _grad[0] = True
def no_grad(): return _NoGrad()
class _CUDAGraph:
    def capture_begin(self, *a, **k): return None
class _Cuda:
    CUDAGraph = _CUDAGraph
cuda = _Cuda()
"""

UTILS = """
def setup(rank, world_size, master_port, device, master_addr="localhost"): return "pg"
def make_optimizer_and_shard(model, device, world_size, local_world_size=None): return model, "opt"
class _Ctx:
    def __init__(self, i): self.index = i
class _Pipe:
    def __init__(self): self.contexts = []; self.n = 0; self.calls = []
    def progress(self, it):
        self.contexts = [_Ctx(self.n)]; self.n += 1; self.calls.append("progress"); return "out"
    def detach(self): self.calls.append("detach")
    def _optimizer_step(self): pass
    def copy_batch_to_gpu(self, it): return None, None
    def start_sparse_data_dist(self, batch, context): pass
    def wait_sparse_data_dist(self, context): pass
    def dequeue_batch(self): pass
def build_train_pipeline(model, optimizer, device, grad_clip_norm=1.0, defer_next_input_wait=False): return _Pipe()
def _window_boundary_barrier(*a, **k): pass
def cleanup(): pass
def seed_everything(seed=-1, rank=0): pass
def streaming_train_eval_loop(*a, **k): return "loop"
"""

UTILS_MOVED = UTILS.replace(
    "def setup(rank, world_size, master_port, device,", "def setup(world_size, rank, master_port, device,"
)

STU = """
class STULayer:
    def forward_targets_only(self, x, x_lengths=None, x_offsets=None, max_seq_len=0, num_targets=None): return "layer"
class STUStack:
    def forward_targets_only(self, x, x_lengths=None, x_offsets=None, max_seq_len=0, num_targets=None): return "stack"
"""

METRICS = """
class MetricsLogger:
    def update(self, **kw): return "upd"
    def compute_and_log(self, mode="train"): return "cl"
"""

MLPERF = """
def _barrier(): return "barrier"
class MLPerfLogger:
    def start(self, key, sync=False):
        if sync:
            _barrier()
"""

CHILD = """
import os, sys
import ruppell, ruppell.api as api
calls = []
M0 = os.environ.get("CHILD_MODE", "active")
api._mode = M0
ruppell.init = lambda schema=None: (calls.append(("init", schema)), M0)[1]
ruppell.context = lambda **f: calls.append(("context", sorted(f), f.get("detail_rule")))
ruppell.step_begin = lambda sid, **f: calls.append(("begin", sid, f.get("phase"), f.get("kind"), f.get("batch_index")))
ruppell.step_end = lambda sid, **f: calls.append(("end", sid))
ruppell.detail = lambda on: True
ruppell.flush = lambda: calls.append(("flush",))
# the adapter calls the scope API through ruppell.api (the package root does not export it)
def _sid(name, **a):
    if M0 != "active":
        raise RuntimeError("scope_id without the runtime (witness mode)")
    return name
api.scope_id = _sid
scopes = []
api.push_id = lambda sid, name: scopes.append(name)
api.pop_id = lambda: None
api.scope_pop = lambda: None
import torch
import generative_recommenders.dlrm_v4.train.utils as U
import generative_recommenders.modules.stu as S
import generative_recommenders.dlrm_v4.utils as M
import generative_recommenders.dlrm_v4.train.mlperf_logging_utils as ML
print("patched", getattr(U, "_ruppell_patched", False))
U.setup(0, 8, 1234, "cuda:0")
U.seed_everything(rank=0)
ML.MLPerfLogger().start("RUN_START", sync=True)
U.streaming_train_eval_loop()
U.make_optimizer_and_shard(object(), "cuda:0", 8)
pipe = U.build_train_pipeline(object(), "opt", "cuda:0")
for _ in range(3):
    pipe.progress(iter([]))
    M.MetricsLogger().update()
U._window_boundary_barrier()
pipe.progress(iter([]))
pipe.detach()                                   # eval begins (grad on)
evalp = U.build_train_pipeline(object(), "opt", "cuda:0")
with torch.no_grad():
    evalp.progress(iter([])); evalp.progress(iter([])); evalp.detach()
pipe.progress(iter([]))                         # training resumes
layer = S.STULayer(); layer._ruppell_scope = "model._hstu_transducer._stu_module._stu_layers.2"
layer.forward_targets_only(None)
U.cleanup()
for c in calls:
    print(repr(c))
print("scopes", sorted(set(scopes)))
"""


def run_child(root: str, extra_env: dict) -> str:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([SITE, PY, root]), **extra_env)
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(r.stdout + r.stderr)
    return r.stdout + r.stderr


def fake_tree(root: str, utils: str) -> None:
    files = {
        "torch/__init__.py": TORCH,
        "generative_recommenders/__init__.py": "",
        "generative_recommenders/dlrm_v4/__init__.py": "",
        "generative_recommenders/dlrm_v4/train/__init__.py": "",
        "generative_recommenders/dlrm_v4/train/utils.py": utils,
        "generative_recommenders/dlrm_v4/utils.py": METRICS,
        "generative_recommenders/modules/__init__.py": "",
        "generative_recommenders/modules/stu.py": STU,
        "generative_recommenders/dlrm_v4/train/mlperf_logging_utils.py": MLPERF,
    }
    for rel, text in files.items():
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(textwrap.dedent(text))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        fake_tree(tmp, UTILS)
        out = run_child(tmp, {"RUPPELL_DLRM": "1", "RUPPELL_DLRM_HOOKS": "0"})
        assert "patched True" in out, out
        lines = [eval(ln) for ln in out.splitlines() if ln.startswith("(")]
        steps = [c for c in lines if c[0] in ("begin", "end")]
        N = 1 << 40
        want = [
            ("begin", N + 1, "startup", None, None),
            ("end", N + 1),
            ("begin", 1, "engine", "train", -1),
            ("end", 1),
            ("begin", 2, "engine", "train", 0),
            ("end", 2),
            ("begin", 3, "engine", "train", 1),
            ("end", 3),
            ("begin", N + 2, "window_boundary", None, None),
            ("end", N + 2),
            ("begin", 4, "engine", "train", 2),
            ("end", 4),
            ("begin", N + 3, "eval", None, None),
            ("end", N + 3),
            ("begin", 5, "engine", "train", 3),
            ("end", 5),
            ("begin", N + 4, "cleanup", None, None),
            ("end", N + 4),
        ]
        assert steps == want, "\n".join(map(repr, steps))
        assert ("init", "training") in lines, lines
        assert ("flush",) in lines, lines
        # the detail rule the adapter applied, in the context it writes when it attaches
        rules = [c[2] for c in lines if c[0] == "context" and "detail_rule" in c[1]]
        assert rules == [{"detail": "all"}], lines
        out2 = run_child(tmp, {"RUPPELL_DLRM": "1", "RUPPELL_DLRM_HOOKS": "0", "RUPPELL_DLRM_DETAIL": "2:3"})
        rules = [
            c[2]
            for c in (eval(ln) for ln in out2.splitlines() if ln.startswith("("))
            if c[0] == "context" and "detail_rule" in c[1]
        ]
        assert rules == [{"detail": "steps", "steps": [2, 3]}], out2
        sc = out.split("scopes ", 1)[1]
        for name in (
            "pipeline.progress",
            "loop.metrics.update",
            "model._hstu_transducer._stu_module._stu_layers.2",
            "loop.make_optimizer_and_shard",
            "loop.build_train_pipeline",
            "loop.window_boundary_barrier",
            "loop.seed_everything",
            "loop.mlperf_barrier",
            "loop.streaming_train_eval_loop",
        ):
            assert name in sc, (name, sc)

        # witness mode (no runtime): the same steps and markers, no scope
        out = run_child(tmp, {"RUPPELL_DLRM": "1", "CHILD_MODE": "witness"})
        lines = [eval(ln) for ln in out.splitlines() if ln.startswith("(")]
        assert [c for c in lines if c[0] in ("begin", "end")] == want, out
        assert "scopes []" in out, out

        # without RUPPELL_DLRM=1 nothing is patched
        out = run_child(tmp, {"RUPPELL_DLRM": "0"})
        assert "patched False" in out, out

    with tempfile.TemporaryDirectory() as tmp:
        fake_tree(tmp, UTILS_MOVED)
        out = run_child(tmp, {"RUPPELL_DLRM": "1", "RUPPELL_DLRM_HOOKS": "0"})
        assert "patched False" in out and "hooks do not match the trainer" in out, out
    print("dlrm adapter offline: OK")


if __name__ == "__main__":
    main()
