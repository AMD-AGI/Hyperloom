# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Inductor adapter's region wrappers under real Dynamo (adapters/inductor/regions.py). Needs torch
(CPU is enough); skips without it. On a host with a GPU the tensors are on it, so Inductor's programs are GPU
programs, with launch sites.

A function shaped as a compiled model's graph (regions entered and left through torch.ops.profiler's ops,
as some models' forward calls them, nested) is compiled twice through a backend that records each graph
Dynamo hands it: first as it is, then with the wrappers installed. The graphs must be the same, node for
node: the wrappers change no graph and so no Inductor cache key. Then the wrapped run's scopes, through a
stand-in api.

    PYTHONPATH=python python3 tests/test_inductor_dynamo.py
"""

import sys

checks = []


def check(name, ok, detail=""):
    checks.append(ok)
    print(("PASS" if ok else "FAIL"), name, detail)


def main():
    try:
        import torch
        import torch._dynamo
    except ImportError:
        print("SKIP: no torch")
        return 0
    from ruppell import api
    from ruppell.adapters.inductor import regions as R

    def forward(x):
        p = torch.ops.profiler
        a = x * 2
        h0 = p._record_function_enter_new.default("region_C28")
        b = a.sin()
        h1 = p._record_function_enter_new.default("region_C30")
        c = b + a
        p._record_function_exit._RecordFunction(h1)
        d = c.relu()
        p._record_function_exit._RecordFunction(h0)
        return d * 3

    def graphs_of(fn, x):
        seen = []

        def backend(gm, example_inputs):
            seen.append([(n.op, str(n.target)) for n in gm.graph.nodes])
            return gm.forward

        torch._dynamo.reset()
        out = torch.compile(fn, backend=backend, fullgraph=False)(x)
        return seen, out

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__}, tensors on {device}")
    x = torch.randn(8, device=device)
    before, out0 = graphs_of(forward, x)
    check("untraced: one graph per segment between region calls", len(before) >= 3, str(len(before)))

    stack, log = [], []
    api._mode = "active"
    ids = {}
    api.scope_id = lambda name, **attrs: ids.setdefault(name, len(ids) + 1)
    api.push_id = lambda sid, name: (stack.append(name), log.append(("push", name)))
    api.pop_id = lambda: log.append(("pop", stack.pop()))
    check("wrappers installed", R.install("net"))
    after, out1 = graphs_of(forward, x)
    check(
        "the same graphs, node for node",
        before == after,
        f"{len(before)} before, {len(after)} after" + ("" if before == after else f": {before} / {after}"),
    )
    check("the same result", torch.equal(out0, out1))
    check(
        "the regions became scopes, nested and closed",
        [e for e in log if e[0] == "push"] == [("push", "net.region_C28"), ("push", "net.region_C28.region_C30")]
        and stack == [],
        str(log),
    )
    log.clear()
    torch.compile(forward, backend="eager", fullgraph=False)(x)
    check(
        "a second call: the same scopes again",
        [e[1] for e in log if e[0] == "push"] == ["net.region_C28", "net.region_C28.region_C30"],
        str(log),
    )

    # Inductor (CPU): its programs loaded through the code cache and parsed. Where they carry launch sites,
    # their calls are scoped under the regions; a CPU program has none (the second case below)
    from ruppell.adapters import inductor as I

    tables = []
    api._define = lambda kind, name, attrs: (tables.append((kind, name, attrs)), ids.setdefault(name, len(ids) + 1))[1]
    try:
        I.install("net")
        torch._dynamo.reset()
        fn = torch.compile(forward, backend="inductor", fullgraph=False)
        out2 = fn(x)
        log.clear()
        fn(x)
    except Exception as e:  # noqa: BLE001 - no C++ compiler for Inductor's CPU code, say
        print(f"SKIP Inductor on CPU: {e!r}"[:300])
    else:
        s = I.summary()
        pushes = [e[1] for e in log if e[0] == "push"]
        if s["programs"] == 0:
            # Inductor's CPU programs call C++ kernels, which launch nothing on a GPU: the programs carry no
            # launch site, and the adapter leaves each as it is
            check(
                "Inductor's CPU programs, which have no launch site, are seen and left as they are",
                s["skipped"] >= 1 and s["sites"] == 0 and not any(t[0] == "program" for t in tables),
                str(s),
            )
            check(
                "and the regions' scopes are the same around them",
                pushes == ["net.region_C28", "net.region_C28.region_C30"] and stack == [],
                str(pushes),
            )
        else:
            check("Inductor's programs installed, with their sites", s["sites"] >= 1, str(s))
            check("their tables written", sum(1 for t in tables if t[0] == "program") == s["programs"])
            check(
                "program calls scoped inside the regions they run in",
                any(p.startswith("net.region_C28.g") for p in pushes)
                and any(p.startswith("net.region_C28.region_C30.g") for p in pushes)
                and stack == [],
                str(pushes),
            )
        check("Inductor's result unchanged", torch.allclose(out2, out0))
    print(f"inductor dynamo: {sum(checks)} checks passed, {len(checks) - sum(checks)} failed")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
