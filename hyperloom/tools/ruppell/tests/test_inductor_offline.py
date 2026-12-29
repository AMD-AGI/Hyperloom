# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the Inductor adapter (adapters/inductor). No GPU, no torch, no vLLM:

- a program shaped as Inductor's generated code for a compiled model's graph (torch 2.13, MI350X:
  `Runner.call`, a source comment before every launch; an Inductor kernel, an extern GEMM, a user Triton
  kernel Inductor captured whose comment names its inputs' nodes, an op) is parsed into its sites and what
  each launches;
- loaded through a stand-in for Inductor's code cache, its call is wrapped: one scope per call, named by the
  regions open around it, and its site table written once;
- regions through a stand-in for torch.ops.profiler: the op's overloads and its packet call, nesting, a region
  left open by an inner one;
- the join: a call's kernels against its table, an extern site launching two kernels, two calls in a row, a
  kernel the table does not name;
- the levels (RUPPELL_INDUCTOR, or install's): parsed, and each choice in a fresh process (installs are once
  per process): every level, regions only, program calls only, none, a second install adding one, a typo.

    PYTHONPATH=python python3 tests/test_inductor_offline.py
"""

import os
import sys
import tempfile
import types
from pathlib import Path

from ruppell import api

PROGRAM = """
launches = []

class K:
    def __init__(self, name):
        self.name = name
    def run(self, *a, **k):
        launches.append(self.name)

class _Any:
    def __getattr__(self, k):
        return self
    def __call__(self, *a, **k):
        launches.append("op")

torch = _Any()
triton_poi_fused_clone_transpose_0 = K("triton_poi_fused_clone_transpose_0")
jagged_dense_bmm_broadcast_add_kernel_0 = K("jagged_dense_bmm_broadcast_add_kernel")

class extern_kernels:
    @staticmethod
    def addmm(*a, **k):
        launches.append("extern:addmm")

def get_raw_stream(i):
    return 0

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def call(self, args):
        arg0_1, = args
        args.clear()
        # Topologically Sorted Source Nodes: [V2, V3], Original ATen: [aten.transpose, aten.clone]
        raw_stream0 = get_raw_stream(0)
        triton_poi_fused_clone_transpose_0.run(arg0_1, stream=raw_stream0)
        # Topologically Sorted Source Nodes: [V4, V6], Original ATen: [aten.t, aten.addmm]
        extern_kernels.addmm(arg0_1, arg0_1, arg0_1, out=None)
        # Topologically Sorted Source Nodes: [native_layer_norm_default, V75, ], Original ATen: [aten.native_layer_norm, aten.view]
        raw_stream0 = get_raw_stream(0)
        jagged_dense_bmm_broadcast_add_kernel_0.run(-1, arg0_1, stream=raw_stream0)
        # Topologically Sorted Source Nodes: [V80], Original ATen: [mylib.jagged_attention]
        buf9 = torch.ops.mylib.jagged_attention.default(arg0_1)
        return (arg0_1, )

runner = Runner(partitions=[])
call = runner.call
"""

checks = []


def check(name, ok, detail=""):
    checks.append(ok)
    print(("PASS" if ok else "FAIL"), name, detail)


def stub_api():
    defs, stack, log = {}, [], []
    api._mode = "active"

    def define(kind, name, attrs):
        key = (kind, name, repr(sorted(attrs.items())))
        if key not in defs:
            defs[key] = len(defs) + 1
            log.append(("define", kind, name, attrs))
        return defs[key]

    api._define = define
    api.scope_id = lambda name, **attrs: define("scope", name, attrs)
    api.push_id = lambda sid, name: (stack.append(name), log.append(("push", name)))
    api.pop_id = lambda: log.append(("pop", stack.pop()))
    return stack, log


def stub_torch():
    calls = []

    class Handle:
        pass

    class Enter:
        def __init__(self):
            self.default = self._enter

        def _enter(self, name, args=None):
            calls.append(("enter", name))
            return Handle()

        def __call__(self, name, args=None):
            return self._enter(name, args)

    class Exit:
        def __init__(self):
            self.default = self._exit
            self._RecordFunction = self._exit

        def _exit(self, handle):
            calls.append(("exit",))

        def __call__(self, handle):
            return self._exit(handle)

    torch = types.ModuleType("torch")
    torch.ops = types.SimpleNamespace(
        profiler=types.SimpleNamespace(_record_function_enter_new=Enter(), _record_function_exit=Exit())
    )
    dynamo = types.ModuleType("torch._dynamo")
    dynamo.disable = lambda fn, recursive=True: fn
    torch._dynamo = dynamo
    saved = {k: sys.modules.get(k) for k in ("torch", "torch._dynamo")}
    sys.modules.update({"torch": torch, "torch._dynamo": dynamo})
    return torch, calls, saved


def main():
    stack, log = stub_api()
    from ruppell.adapters import inductor as I
    from ruppell.adapters.inductor import join as J
    from ruppell.adapters.inductor import program as P
    from ruppell.adapters.inductor import regions as R

    # the sites and what each launches
    owner, sites = P.parse(PROGRAM)
    kernels = [s.kernel for s in sites]
    check("parsed: Runner.call's four sites", owner == "Runner" and len(sites) == 4, str(kernels))
    check("an Inductor kernel by its name", kernels[0] == "triton_poi_fused_clone_transpose_0")
    check("an extern kernel", kernels[1] == "extern:addmm")
    check(
        "a user Triton kernel by its own name, its comment's inputs aside",
        kernels[2] == "user:jagged_dense_bmm_broadcast_add_kernel"
        and sites[2].aten == ["aten.native_layer_norm", "aten.view"],
    )
    check("an op", kernels[3] == "op:mylib.jagged_attention.default")

    # regions, through the stand-in torch.ops.profiler
    torch, calls, saved = stub_torch()
    try:
        check("regions installed", R.install("net") is True)
        ns = torch.ops.profiler
        h28 = ns._record_function_enter_new.default("region_C28")
        h30 = ns._record_function_enter_new("region_C30", None)  # record_function's call: the packet
        check(
            "nested regions: scopes named by the open regions",
            stack == ["net.region_C28", "net.region_C28.region_C30"],
            str(stack),
        )
        check("the ops still run", [c[0] for c in calls] == ["enter", "enter"], str(calls))

        # a program loaded inside them, through a stand-in for Inductor's code cache
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cprogram.py")
            Path(path).write_text(PROGRAM)

            class PyCodeCache:
                @classmethod
                def load_by_key_path(cls, key, path_):
                    m = types.ModuleType("cprogram")
                    m.__file__ = path_
                    exec(compile(Path(path_).read_text(), path_, "exec"), m.__dict__)
                    return m

            cc = types.SimpleNamespace(PyCodeCache=PyCodeCache)
            check("code cache patched", I.patch_codecache(cc) and I.patch_codecache(cc))
            mod = cc.PyCodeCache.load_by_key_path("k", path)
            check("program installed once", mod._ruppell_program == 0 and I.install_program(mod) is False)
            tables = [e for e in log if e[0] == "define" and e[1] == "program"]
            check(
                "its site table written once",
                len(tables) == 1 and tables[0][3]["sites"][2][0] == "user:jagged_dense_bmm_broadcast_add_kernel",
                str(tables[0][3]["sites"][:1]),
            )
            check("the file unchanged", Path(path).read_text() == PROGRAM)
            del log[:]
            mod.call([1])
            mod.call([1])
            pushes = [e[1] for e in log if e[0] == "push"]
            check(
                "each call one scope, under the open regions",
                pushes == ["net.region_C28.region_C30.g0"] * 2
                and stack == ["net.region_C28", "net.region_C28.region_C30"],
                str(pushes),
            )
            check(
                "the program's launches all ran",
                mod.launches
                == ["triton_poi_fused_clone_transpose_0", "extern:addmm", "jagged_dense_bmm_broadcast_add_kernel", "op"]
                * 2,
            )
            scope = [e for e in log if e[0] == "define" and e[1] == "scope"]
            check(
                "the call's scope points at its table",
                scope
                and scope[0][3]["kind"] == "program_call"
                and scope[0][3]["table"] == I._tables[0]
                and scope[0][3]["sites"] == 4,
                str(scope[0][3] if scope else None),
            )

            # a call that raises leaves no scope open
            def boom(self, args):
                raise RuntimeError("x")

            mod.Runner.call = I._wrap_call(boom, 0)
            try:
                mod.Runner.call(None, [1])
            except RuntimeError:  # boom's own error; the check is of the scopes it leaves
                pass
            check("a raising call pops its scope", stack == ["net.region_C28", "net.region_C28.region_C30"], str(stack))

        ns._record_function_exit._RecordFunction(h30)
        ns._record_function_exit.default(h28)
        check(
            "regions close in order",
            stack == [] and [c[0] for c in calls] == ["enter", "enter", "exit", "exit"],
            str(stack),
        )
        ha = ns._record_function_enter_new.default("region_A")
        ns._record_function_enter_new.default("region_B")
        ns._record_function_exit._RecordFunction(ha)
        check("closing an outer region closes the one left open inside it", stack == [], str(stack))
        check(
            "other attributes are the packet's",
            ns._record_function_exit.__class__.__name__ == "_Op" and callable(ns._record_function_exit._exit),
        )

        # the compiler's own regions (older torch opens them through the same ops): no scope, inside a program's
        # region or outside one, and their exits pop nothing
        hp = ns._record_function_enter_new.default("region_P")
        hc = ns._record_function_enter_new("_compile.compile_inner (dynamo_timed)", None)
        hg = ns._record_function_enter_new("## Call CompiledFxGraph fa7u33v66sucezd ##", None)
        check("the compiler's regions get no scope", stack == ["net.region_P"], str(stack))
        ns._record_function_exit._RecordFunction(hg)
        ns._record_function_exit._RecordFunction(hc)
        check("and their exits pop nothing", stack == ["net.region_P"], str(stack))
        ns._record_function_exit._RecordFunction(hp)
        check("the program's region around them closes", stack == [], str(stack))
        check(
            "which regions are the compiler's",
            R.compiler_region("bytecode_tracing (dynamo_timed)")
            and R.compiler_region("## Call CompiledFxGraph k ##")
            and not R.compiler_region("region_C28")
            and not R.compiler_region("dynamo_timed")
            and not R.compiler_region("my ## Call CompiledFxGraph"),
        )

        # a wrapped overload carries what the Python dispatcher reads from the overload it wraps: the dispatcher
        # finds the wrapper by name in torch.ops while Inductor compiles
        class Overload:
            def __init__(self):
                self._dispatch_cache = {}

            def _get_dispatch(self, key):
                return ("kernel for", key)

            def __call__(self, *args):
                return "handle"

        class Packet:
            def __init__(self):
                self.default = Overload()

            def __call__(self, *args):
                return "handle"

        packet = Packet()

        def wrap(target):
            def wrapped(*args, **kwargs):
                return target(*args, **kwargs)

            return wrapped

        op = R._Op(packet, wrap)
        check(
            "a wrapped overload has the overload's dispatch cache, the same object",
            op.default is not packet.default and op.default._dispatch_cache is packet.default._dispatch_cache,
        )
        check("and its dispatch lookup", op.default._get_dispatch("Python") == ("kernel for", "Python"))
        check(
            "an overload the packet lacks is not invented, and the call still goes through",
            not hasattr(op, "_RecordFunction") and op("x") == "handle" and op.default("x") == "handle",
        )
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    # the join
    table = [
        ["triton_a_0", [], ["aten.add"]],
        ["extern:addmm", [], ["aten.t", "aten.addmm"]],
        ["user:jagged_dense_bmm_broadcast_add_kernel", [], ["aten.view"]],
        ["triton_b_1", [], ["aten.relu"]],
    ]
    m = J.match(["triton_a_0", "Cijk_gemm", "jagged_dense_bmm_broadcast_add_kernel", "triton_b_1"], table)
    check("a call's kernels walk its table", m == [(0, "name"), (1, "position"), (2, "name"), (3, "name")], str(m))
    m = J.match(
        ["triton_a_0", "Cijk_gemm", "Cijk_reduce", "jagged_dense_bmm_broadcast_add_kernel", "triton_b_1"], table
    )
    check("an extern site takes the kernels up to the next named one", [x[0] for x in m] == [0, 1, 1, 2, 3], str(m))
    m = J.match(["triton_a_0", "Cijk", "jagged_dense_bmm_broadcast_add_kernel", "triton_b_1"] * 2, table)
    check("two calls in a row", [x[0] for x in m] == [0, 1, 2, 3] * 2, str(m))
    m = J.match(["triton_a_0", "Cijk", "triton_b_1"], table)
    check("a site that launched nothing is passed over", [x[0] for x in m] == [0, 1, 3], str(m))
    m = J.match(["triton_a_0", "triton_zzz_9"], [table[0], table[3]])
    check("a kernel the table does not name is unplaced", m[1] == (-1, "none"), str(m))
    check(
        "site ops: a user kernel, an extern, an op, a Triton site's last real op",
        [J.site_op(t) for t in table] + [J.site_op(["op:mylib.jagged_attention.default", [], []])]
        == ["aten.add", "aten.addmm", "jagged_dense_bmm_broadcast_add_kernel", "aten.relu", "mylib.jagged_attention"],
        str([J.site_op(t) for t in table]),
    )

    levels_checks(I)
    print(f"inductor offline: {sum(checks)} checks passed, {len(checks) - sum(checks)} failed")
    return 0 if all(checks) else 1


def levels_child(spec, then):
    """In a fresh process: install(levels=spec, or RUPPELL_INDUCTOR when spec is "-"), then `then` if given;
    a region opened, a program loaded and called in it; what was pushed and wrapped, as JSON."""
    import json

    stack, log = stub_api()
    torch, calls, _ = stub_torch()
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cprogram.py")
        Path(path).write_text(PROGRAM)

        class PyCodeCache:
            @classmethod
            def load_by_key_path(cls, key, path_):
                m = types.ModuleType("cprogram")
                m.__file__ = path_
                exec(compile(Path(path_).read_text(), path_, "exec"), m.__dict__)
                return m

        inductor = types.ModuleType("torch._inductor")
        codecache = types.ModuleType("torch._inductor.codecache")
        codecache.PyCodeCache = PyCodeCache
        inductor.codecache = codecache
        torch._inductor = inductor
        sys.modules.update({"torch._inductor": inductor, "torch._inductor.codecache": codecache})
        from ruppell.adapters import inductor as I

        try:
            I.install("net", levels=None if spec == "-" else spec)
            if then:
                I.install("net", levels=then)
        except ValueError as e:
            print(json.dumps({"error": str(e)}))
            return 0
        ns = torch.ops.profiler
        h = ns._record_function_enter_new.default("region_C28")
        mod = PyCodeCache.load_by_key_path("k", path)
        mod.call([1])
        ns._record_function_exit._RecordFunction(h)
        out = {
            "summary": I.summary(),
            "pushes": [e[1] for e in log if e[0] == "push"],
            "open": stack,
            "regions_wrapped": type(ns._record_function_enter_new).__name__ == "_Op",
            "tables": sum(1 for e in log if e[0] == "define" and e[1] == "program"),
            "ran": mod.launches
            == ["triton_poi_fused_clone_transpose_0", "extern:addmm", "jagged_dense_bmm_broadcast_add_kernel", "op"],
            "ops": [c[0] for c in calls],
        }
    print(json.dumps(out))
    return 0


def levels_checks(I):
    """The levels (RUPPELL_INDUCTOR, or install's levels): parsed, then each choice in a fresh process."""
    import json
    import subprocess

    P = I.parse_levels
    check(
        "levels: unset, empty, 1 and all are every level",
        all(P(s) == ("regions", "programs") for s in ("", "1", "all", " ALL ")) and I.LEVELS == ("regions", "programs"),
    )
    check("levels: 0, off and none are none", all(P(s) == () for s in ("0", "off", "none")))
    check(
        "levels: a list, in LEVELS' order, whatever its own",
        P("programs, regions") == ("regions", "programs")
        and P("Regions") == ("regions",)
        and P(["programs"]) == ("programs",),
    )
    try:
        P("regions,sites")
        bad = None
    except ValueError as e:
        bad = str(e)
    check("levels: a name LEVELS lacks is an error, naming it", bool(bad) and "sites" in bad, str(bad))

    def child(env_value, spec="-", then=""):
        env = dict(os.environ)
        env.pop("RUPPELL_INDUCTOR", None)
        if env_value is not None:
            env["RUPPELL_INDUCTOR"] = env_value
        r = subprocess.run(
            [sys.executable, __file__, "--levels-child", spec, then],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"stdout": r.stdout[-500:], "stderr": r.stderr[-500:]}

    every = child(None)
    check(
        "unset: regions and program calls, the call under the region",
        every.get("summary", {}).get("levels") == ["regions", "programs"]
        and every.get("pushes") == ["net.region_C28", "net.region_C28.g0"]
        and every.get("tables") == 1
        and every.get("open") == []
        and every.get("ran"),
        str(every),
    )
    reg = child("regions")
    check(
        "regions: the region's scope, no program-call scope and no site table, the program as it was",
        reg.get("summary", {}).get("levels") == ["regions"]
        and reg.get("pushes") == ["net.region_C28"]
        and reg.get("tables") == 0
        and reg.get("regions_wrapped")
        and reg.get("ran"),
        str(reg),
    )
    prog = child("programs")
    check(
        "programs: the call's scope without regions, its site table, the region ops left as they were",
        prog.get("summary", {}).get("levels") == ["programs"]
        and prog.get("pushes") == ["net.g0"]
        and prog.get("tables") == 1
        and not prog.get("regions_wrapped")
        and prog.get("ops") == ["enter", "exit"]
        and prog.get("ran"),
        str(prog),
    )
    off = child("0")
    check(
        "0: nothing installed, nothing pushed",
        off.get("summary", {}).get("levels") == []
        and off.get("pushes") == []
        and off.get("tables") == 0
        and not off.get("regions_wrapped")
        and off.get("ran"),
        str(off),
    )
    arg = child("regions", spec="programs", then="regions")
    check(
        "install's levels over RUPPELL_INDUCTOR; installing again adds a level",
        arg.get("summary", {}).get("levels") == ["regions", "programs"]
        and arg.get("pushes") == ["net.region_C28", "net.region_C28.g0"],
        str(arg),
    )
    typo = child("region")
    check(
        "a misspelt RUPPELL_INDUCTOR stops install, naming the levels",
        "no level region;" in typo.get("error", "") and "regions, programs" in typo.get("error", ""),
        str(typo),
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--levels-child":
        sys.exit(levels_child(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ""))
    sys.exit(main())
