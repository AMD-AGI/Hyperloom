# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Module hooks inside a torch.compile region.

vLLM 0.28.0 compiles a model's backbone with Dynamo in fullgraph mode; ruppell's hooks on its
submodules were traced into the graph, and their first call (a scope definition, which serializes
its attributes with json) made Dynamo refuse the whole compile. The hooks now do nothing while
Dynamo traces. This compiles a backbone the way vLLM does (its forward, fullgraph, the module's own
__call__ outside the region), with the hooks on, and checks:
- the compile succeeds;
- an eager forward pushes a scope per module, and pops as many;
- a compiled forward pushes only the scopes around the region (the root and the backbone).

Needs torch (CPU is enough: the eager backend, no Inductor). No ruppell runtime: scope definitions
run as in a traced process (their attributes serialized) into a stand-in for the runtime, and the
pushes and pops are recorded.

    PYTHONPATH=python python3 tests/test_hooks_compiled.py
"""

import sys

try:
    import torch
except ImportError:
    print("SKIP: no torch")
    sys.exit(0)

from ruppell import _lib, api
from ruppell.torch_hooks import instrument


class Runtime:
    def ruppell_define(self, *a):
        return 0


_lib.tool = lambda: Runtime()
pushes, pops = [], []
api._mode = "active"
api.push_id = lambda sid, name: pushes.append(name)
api.pop_id = lambda: pops.append(1)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(16)
        self.mlp = torch.nn.Linear(16, 16)

    def forward(self, x):
        return x + self.mlp(self.norm(x))


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Block() for _ in range(3)])

    def forward(self, x):
        for b in self.layers:
            x = b(x)
        return x


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Backbone()
        self.head = torch.nn.Linear(16, 4)

    def forward(self, x):
        return self.head(self.model(x))


fails = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        fails.append(name)


x = torch.randn(2, 16)

# vLLM's way: the backbone's forward is compiled, fullgraph, and its first call is the compile, so
# the hooks inside meet Dynamo before any scope is defined; the backbone's own __call__ (and hooks)
# stay outside
m = Model()
instrument(m, "model")
m.model.forward = torch.compile(m.model.forward, fullgraph=True, backend="eager")
try:
    m(x)
    m(x)
    ok = True
except Exception as e:  # noqa: BLE001 - whatever the compiled call raises is what this check reports
    ok = False
    print(f"  {type(e).__name__}: {str(e).splitlines()[0][:200]}")
check("compiled: fullgraph compile with hooks on", ok)
if ok:
    check(
        "compiled: only the scopes around the region",
        sorted(set(pushes)) == ["model", "model.head", "model.model"],
        str(sorted(set(pushes))),
    )
    check("compiled: pops match pushes", len(pops) == len(pushes), f"{len(pushes)} / {len(pops)}")

# eager: every module that runs (a ModuleList never does) pushes its scope and pops it
pushes.clear()
pops.clear()
e = Model()
instrument(e, "model")
e(x)
want = sorted(
    n for n in (".".join(p for p in ("model", k) if p) for k, _ in e.named_modules()) if n != "model.model.layers"
)
check("eager: a push per module that runs", sorted(pushes) == want, f"{len(pushes)} pushes, {len(want)} modules")
check("eager: pops match pushes", len(pops) == len(pushes))

print("FAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
