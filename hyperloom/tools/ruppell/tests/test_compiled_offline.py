# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the vLLM adapter's compiled-region scopes (adapters/vllm/compiled.py). No GPU, no
torch, no vLLM:

- a program shaped as Inductor's generated code for vLLM's middle Qwen3 piece (torch 2.13:
  `Runner.call`, a source comment and a provenance handle before every launch site, vLLM
  IR norms with no source nodes, a fused kernel with neither) is loaded as a module and
  rewritten in place;
- two pieces share the program, each with its own FX nodes (layers 0-1 and 1-2), as vLLM's
  identical pieces share one compiled program;
- the call runs inside each piece: every launch is recorded with the scope open at the time.

    PYTHONPATH=python python3 tests/test_compiled_offline.py
"""

import os
import sys
import tempfile
import types
from pathlib import Path

from ruppell import api
from ruppell.adapters.vllm import compiled as C

PROGRAM = """
import torch_stub
launches = []

class K:
    def __init__(self, name):
        self.name = name
    def run(self, *a, **k):
        launches.append(self.name)

triton_red_fused_fused_add_rms_norm_0 = K("triton_red_fused_fused_add_rms_norm_0")
triton_poi_fused_mul_silu_slice_1 = K("triton_poi_fused_mul_silu_slice_1")
triton_red_fused_fused_add_rms_norm_2 = K("triton_red_fused_fused_add_rms_norm_2")
triton_red_fused_3 = K("triton_red_fused_3")

class extern_kernels:
    @staticmethod
    def mm(*a, **k):
        launches.append("cijk_gemm")
        launches.append("splitKreduce_kernel")

def copy_if_misaligned(x):
    return x

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def call(self, args):
        arg0_1, = args
        with torch_stub.guard():
            arg0_1 = copy_if_misaligned(arg0_1)
            # Topologically Sorted Source Nodes: [view, linear], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:1
            extern_kernels.mm(arg0_1)
            # Topologically Sorted Source Nodes: [], Original ATen: [vllm_ir.fused_add_rms_norm]
            # [Provenance debug handles] triton_red_fused_fused_add_rms_norm_0:2
            raw_stream0 = 0
            triton_red_fused_fused_add_rms_norm_0.run(arg0_1, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [, linear_1], Original ATen: [vllm_ir.fused_add_rms_norm, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:3
            extern_kernels.mm(arg0_1)
            # Topologically Sorted Source Nodes: [getitem_2, silu, getitem_3, mul], Original ATen: [aten.slice, aten.silu, aten.mul]
            # [Provenance debug handles] triton_poi_fused_mul_silu_slice_1:4
            triton_poi_fused_mul_silu_slice_1.run(arg0_1)
            # Topologically Sorted Source Nodes: [getitem_2, silu, getitem_3, mul, linear_2], Original ATen: [aten.slice, aten.silu, aten.mul, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:5
            extern_kernels.mm(arg0_1)
            # Topologically Sorted Source Nodes: [], Original ATen: [vllm_ir.fused_add_rms_norm]
            # [Provenance debug handles] triton_red_fused_fused_add_rms_norm_2:6
            triton_red_fused_fused_add_rms_norm_2.run(arg0_1)
            # Topologically Sorted Source Nodes: [, linear_3], Original ATen: [vllm_ir.fused_add_rms_norm, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:7
            extern_kernels.mm(arg0_1)
            # Unsorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] triton_red_fused_3:8
            triton_red_fused_3.run(arg0_1)
        return (arg0_1, )

runner = Runner(partitions=[])
call = runner.call
"""


class Node:
    def __init__(self, name, op, module=None):
        self.name, self.op, self.target = name, op, name
        self.meta = {"nn_module_stack": {"k": (f"L['self'].{module}", object)}} if module else {}


def piece_graph(a, b):
    """the FX nodes of a middle piece: the end of layer a, the start of layer b (vLLM's submod_2)"""
    L = f"layers[{a}]"
    M = f"layers[{b}]"
    spec = [
        ("output_3", "placeholder", f"{L}.self_attn.attn"),
        ("l_positions_", "placeholder", "layers[0].self_attn.rotary_emb"),  # a shared module's buffer
        ("view", "call_method", f"{L}.self_attn.attn"),
        ("linear", "call_function", f"{L}.self_attn.o_proj"),
        ("fused_add_rms_norm_maybe_inplace", "call_function", f"{L}.post_attention_layernorm"),
        ("getitem", "call_function", f"{L}.post_attention_layernorm"),
        ("linear_1", "call_function", f"{L}.mlp.gate_up_proj"),
        ("getitem_2", "call_function", f"{L}.mlp.act_fn"),
        ("silu", "call_function", f"{L}.mlp.act_fn"),
        ("getitem_3", "call_function", f"{L}.mlp.act_fn"),
        ("mul", "call_function", f"{L}.mlp.act_fn"),
        ("linear_2", "call_function", f"{L}.mlp.down_proj"),
        ("fused_add_rms_norm_maybe_inplace_1", "call_function", f"{M}.input_layernorm"),
        ("getitem_4", "call_function", f"{M}.input_layernorm"),
        ("linear_3", "call_function", f"{M}.self_attn.qkv_proj"),
        ("split", "call_method", f"{M}.self_attn"),
        ("rms_norm_default", "call_function", f"{M}.self_attn.q_norm"),
        ("rms_norm_default_1", "call_function", f"{M}.self_attn.k_norm"),
        ("index_select", "call_function", f"{M}.self_attn.rotary_emb"),
        ("mul_1", "call_function", f"{M}.self_attn.rotary_emb"),
        ("output", "output", None),
    ]
    g = types.SimpleNamespace(nodes=[Node(n, op, m) for n, op, m in spec])
    return types.SimpleNamespace(graph=g)


class Piece:
    def __init__(self, index, graph):
        self.piecewise_compile_index, self.graph = index, graph


class Module:
    """named_modules of a Qwen3ForCausalLM-shaped model, three layers"""

    def __init__(self, layers):
        self.layers = layers

    def named_modules(self):
        yield "", self
        yield "model", self
        yield "model.embed_tokens", self
        for i in range(self.layers):
            p = f"model.layers.{i}"
            for n in (
                "",
                ".input_layernorm",
                ".self_attn",
                ".self_attn.qkv_proj",
                ".self_attn.o_proj",
                ".self_attn.q_norm",
                ".self_attn.k_norm",
                ".self_attn.rotary_emb",
                ".self_attn.attn",
                ".post_attention_layernorm",
                ".mlp",
                ".mlp.gate_up_proj",
                ".mlp.down_proj",
                ".mlp.act_fn",
            ):
                yield p + n, self
        yield "lm_head", self


checks = []


def check(name, ok, detail=""):
    checks.append(ok)
    print(("PASS" if ok else "FAIL"), name, detail)


def main():
    # a stand-in for the runtime: scope definitions, pushes and pops recorded
    defs, stack = {}, []
    api._mode = "active"
    api.scope_id = lambda name, **attrs: defs.setdefault((name, repr(sorted(attrs.items()))), (len(defs) + 1, attrs))[0]
    api.push_id = lambda sid, name: stack.append(name)
    api.pop_id = lambda: stack.pop()
    sys.modules["torch_stub"] = types.SimpleNamespace(guard=lambda: open(os.devnull))

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cprogram.py")
        Path(path).write_text(PROGRAM)
        mod = types.ModuleType("cprogram")
        mod.__file__ = path
        exec(compile(PROGRAM, path, "exec"), mod.__dict__)

        # the rewrite: once per module, sites found in order, the file left as it was
        check("program rewritten", C.install(mod) is True)
        check("rewritten once", C.install(mod) is False)
        check("file unchanged", Path(path).read_text() == PROGRAM)
        sites = C._programs[mod._ruppell_program]
        check(
            "8 launch sites, handles in order",
            [s.handle.split(":")[-1] for s in sites] == [str(i) for i in range(1, 9)],
            str([s.handle for s in sites]),
        )

        # a launch inside a piece records the scope open at the time
        seen = []

        def run(piece, nested=None):
            """the program's call inside a piece; nested: a call made inside its second GEMM (a
            custom op running its own compiled program)"""
            mod.launches.clear()
            seen.clear()
            orig_mm = mod.extern_kernels.mm
            n_mm = [0]
            C._tls.piece, C._tls.base = piece, len(C._frames())

            def mm(*a, **k):
                n_mm[0] += 1
                seen.append(("cijk_gemm", stack[-1] if stack else None))
                if nested is not None and n_mm[0] == 2:
                    nested()
                seen.append(("splitKreduce_kernel", stack[-1] if stack else None))

            try:
                for name in (
                    "triton_red_fused_fused_add_rms_norm_0",
                    "triton_poi_fused_mul_silu_slice_1",
                    "triton_red_fused_fused_add_rms_norm_2",
                    "triton_red_fused_3",
                ):
                    getattr(mod, name).run = (lambda n: lambda *a, **k: seen.append((n, stack[-1] if stack else None)))(
                        name
                    )
                mod.extern_kernels.mm = staticmethod(mm)
                mod.call([object()])
            finally:
                C._unwind(C._tls.base)
                C._tls.piece = None
                mod.extern_kernels.mm = orig_mm
            return list(seen)

        # outside a piece, nothing is pushed
        out = run(None)
        check("outside a piece: no scope", all(s is None for _, s in out) and not stack, str(out[:2]))

        C.set_root(Module(3), "model")
        a = run(Piece(1, piece_graph(0, 1)))
        b = run(Piece(2, piece_graph(1, 2)))
        check("stack balanced after each call", not stack)
        want = {
            "cijk_gemm#0": "model.model.layers.{a}.self_attn.o_proj",
            "splitKreduce_kernel#0": "model.model.layers.{a}.self_attn.o_proj",
            "triton_red_fused_fused_add_rms_norm_0": "model.model.layers.{a}.post_attention_layernorm",
            "cijk_gemm#1": "model.model.layers.{a}.mlp.gate_up_proj",
            "triton_poi_fused_mul_silu_slice_1": "model.model.layers.{a}.mlp.act_fn",
            "cijk_gemm#2": "model.model.layers.{a}.mlp.down_proj",
            "triton_red_fused_fused_add_rms_norm_2": "model.model.layers.{b}.input_layernorm",
            "cijk_gemm#3": "model.model.layers.{b}.self_attn.qkv_proj",
            "triton_red_fused_3": "model.model.layers.{b}.self_attn",
        }

        def keyed(out):
            n, res = {}, {}
            for k, s in out:
                if k in ("cijk_gemm", "splitKreduce_kernel"):
                    i = n.get(k, 0)
                    n[k] = i + 1
                    k = f"{k}#{i}"
                res[k] = s
            return res

        for label, out, (la, lb) in (("piece 1 (layers 0-1)", a, (0, 1)), ("piece 2 (layers 1-2)", b, (1, 2))):
            got = keyed(out)
            bad = {k: (got.get(k), v.format(a=la, b=lb)) for k, v in want.items() if got.get(k) != v.format(a=la, b=lb)}
            check(f"{label}: every launch in its module's scope", not bad, str(bad))
        # how each site was placed
        attrs = [v[1] for v in defs.values() if v[1].get("compiled")]
        hows = {a["compiled"]: a["how"] for a in attrs}
        check(
            "placed by source, op and between",
            hows.get("extern_kernels.mm:1") == "source"
            and hows.get("triton_red_fused_fused_add_rms_norm_0:2") == "op"
            and hows.get("triton_red_fused_fused_add_rms_norm_2:6") == "op"
            and hows.get("triton_red_fused_3:8") == "between",
            str(hows),
        )
        check("ops named by the module's type", all(a["op"] == "Module" for a in attrs))
        cov = {a["compiled"]: a.get("covers") for a in attrs if a.get("covers")}
        check(
            "a site over several modules lists them",
            cov.get("extern_kernels.mm:5") == ["model.model.layers.1.mlp.act_fn", "model.model.layers.1.mlp.down_proj"],
            str(cov),
        )

        # a piece without its FX graph (a compile-cache hit): nothing pushed, no failure
        c = run(Piece(3, None))
        check("no FX graph: launches keep the piece's scope", all(s is None for _, s in c) and not stack)

        # a program called from inside a site (an MoE model's moe_forward_shared runs its shared experts
        # through a compiled program of its own): it is no piece's, so it pushes nothing, and the
        # site around it stays open for the rest of its launches
        inner_src = PROGRAM.replace("triton_red_fused_3", "triton_inner_kernel")
        inner_path = os.path.join(tmp, "cinner.py")
        Path(inner_path).write_text(inner_src)
        inner = types.ModuleType("cinner")
        inner.__file__ = inner_path
        exec(compile(inner_src, inner_path, "exec"), inner.__dict__)
        check("inner program rewritten", C.install(inner) is True)
        inner_seen = []
        for name in (
            "triton_red_fused_fused_add_rms_norm_0",
            "triton_poi_fused_mul_silu_slice_1",
            "triton_red_fused_fused_add_rms_norm_2",
            "triton_inner_kernel",
        ):
            getattr(inner, name).run = (lambda n: lambda *a, **k: inner_seen.append((n, stack[-1] if stack else None)))(
                name
            )
        inner.extern_kernels.mm = staticmethod(
            lambda *a, **k: inner_seen.append(("inner_gemm", stack[-1] if stack else None))
        )
        d = keyed(run(Piece(1, piece_graph(0, 1)), nested=lambda: inner.call([object()])))
        up = "model.model.layers.0.mlp.gate_up_proj"
        check(
            "nested: the inner program's launches keep the outer site's scope",
            inner_seen and all(s == up for _, s in inner_seen),
            str(inner_seen[:3]),
        )
        check(
            "nested: the outer site stays open after the inner call",
            d.get("splitKreduce_kernel#1") == up
            and d.get("triton_poi_fused_mul_silu_slice_1") == "model.model.layers.0.mlp.act_fn",
            str({k: d.get(k) for k in ("splitKreduce_kernel#1", "triton_poi_fused_mul_silu_slice_1")}),
        )
        check("nested: stack and frames balanced", not stack and not C._frames())

        # a splitting submodule (the attention op between pieces), called as a module by vLLM's
        # stitching code: its forward hooks enter the op's module's scope
        class Splitting:
            def __init__(self, nodes):
                self.graph = types.SimpleNamespace(nodes=nodes)
                self.pre, self.post = [], []

            def register_forward_pre_hook(self, f):
                self.pre.append(f)

            def register_forward_hook(self, f):
                self.post.append(f)

            def __call__(self, *args):
                for f in self.pre:
                    f(self, args)
                seen_in = stack[-1] if stack else None
                for f in self.post:
                    f(self, args, None)
                return seen_in

        sub = Splitting(
            [
                Node("unified_kv_cache_update", "call_function", "layers[2].self_attn.attn"),
                Node("unified_attention_with_output", "call_function", "layers[2].self_attn.attn"),
            ]
        )
        compiled_piece = Splitting([Node("linear", "call_function", "layers[2].mlp")])
        backend = types.SimpleNamespace(
            split_gm=types.SimpleNamespace(_modules={"submod_4": compiled_piece, "submod_5": sub}),
            piecewise_graphs=[
                types.SimpleNamespace(submod_name="submod_4", is_splitting_graph=False),
                types.SimpleNamespace(submod_name="submod_5", is_splitting_graph=True),
            ],
        )
        check("one splitting op scoped", C._scope_splitting(backend) == 1 and not compiled_piece.pre)
        check("a splitting op runs in its module's scope", sub() == "model.model.layers.2.self_attn.attn" and not stack)
        check("scoped once", C._scope_splitting(backend) == 0)

        # vLLM's stitching code inlines a splitting submodule as a function of its own and calls
        # that (codegen.py): the function, bound where compile_execution_fn returns, is wrapped
        import functools

        g = {"probe": lambda: stack[-1] if stack else None}
        exec(
            "def __vllm_inlined_submods__1(x):\n    return probe()\n"
            "def execution_fn(x, *, __vllm_submods__):\n    return __vllm_inlined_submods__1(x)\n",
            g,
        )
        fn = functools.partial(g["execution_fn"], __vllm_submods__=[None, None])
        n = C._scope_inlined(fn, {"submod_4": compiled_piece, "submod_5": sub}, ["submod_4", "submod_5"])
        check(
            "an inlined splitting op runs in its module's scope",
            n == 1 and fn(0) == "model.model.layers.2.self_attn.attn" and not stack,
            f"{n}",
        )
        check("inlined, wrapped once", C._scope_inlined(fn, {"submod_5": sub}, ["submod_4", "submod_5"]) == 0)

    # the resolver alone: a fused kernel's sources span two modules -> the last one's, both listed
    nodes = [("a", "t", "layers.3.mlp.gate_up_proj"), ("b", "t", "layers.3.mlp.act_fn")]
    r = C.resolve([C.Site("k:1", ["b", "a"], [])], nodes)
    check(
        "fused over two modules: the last node's, both listed",
        r == [("layers.3.mlp.act_fn", "source", ("layers.3.mlp.act_fn", "layers.3.mlp.gate_up_proj"))],
        str(r),
    )
    # unclaimed nodes spanning two layers: the first one's module
    nodes = [
        ("x", "t", "layers.3.mlp.down_proj"),
        ("ar", "t", "layers.3.mlp"),
        ("n", "t", "layers.4.input_layernorm"),
        ("y", "t", "layers.4.self_attn.qkv_proj"),
    ]
    r = C.resolve(
        [C.Site("mm:1", ["x"], []), C.Site("fused_allreduce_norm:2", [], []), C.Site("mm:3", ["y"], [])], nodes
    )
    check(
        "between, spanning layers: the first node's module",
        r[1] == ("layers.3.mlp", "between", ("layers.3.mlp", "layers.4.input_layernorm")),
        str(r),
    )
    # MI350X Qwen3-30B-A3B TP2's MoE piece: the MoE call's comment lists the norm feeding it
    # first; the call's own op (its handle) is matched first, and the next norm stays the norm's
    nodes = [
        ("linear", "t", "layers.5.self_attn.o_proj"),
        ("all_reduce", "t", "layers.5.self_attn.o_proj"),
        ("fused_add_rms_norm_maybe_inplace", "t", "layers.5.post_attention_layernorm"),
        ("moe_forward", "t", "layers.5.mlp.experts"),
        ("all_reduce_1", "t", "layers.5.mlp.experts"),
        ("fused_add_rms_norm_maybe_inplace_1", "t", "layers.6.input_layernorm"),
    ]
    sites = [
        C.Site("torch.ops.vllm.rocm_unquantized_gemm.default:1", ["linear"], []),
        C.Site("torch.ops.vllm.all_reduce.default:2", ["all_reduce"], []),
        C.Site(
            "triton_red_fused_fused_add_rms_norm_moe_forward_0:3",
            [],
            ["vllm_ir.fused_add_rms_norm", "vllm.moe_forward"],
        ),
        C.Site("torch.ops.vllm.moe_forward.default:4", [], ["vllm_ir.fused_add_rms_norm", "vllm.moe_forward"]),
        C.Site("torch.ops.vllm.all_reduce.default:5", ["all_reduce_1"], []),
        C.Site("triton_red_fused_fused_add_rms_norm_1:6", [], ["vllm_ir.fused_add_rms_norm"]),
    ]
    r = [x[0] for x in C.resolve(sites, nodes)]
    check(
        "a custom-op site matches its own op first",
        r
        == [
            "layers.5.self_attn.o_proj",
            "layers.5.self_attn.o_proj",
            "layers.5.post_attention_layernorm",
            "layers.5.mlp.experts",
            "layers.5.mlp.experts",
            "layers.6.input_layernorm",
        ],
        str(r),
    )
    # a module the model does not register (a linear's quant_method.fp8_linear.quant_fp8) takes
    # its nearest enclosing module the model has
    check(
        "unregistered module: its nearest registered parent",
        C.scope_name("layers.2.self_attn.o_proj.quant_method.fp8_linear.quant_fp8")
        == ("model.model.layers.2.self_attn.o_proj", "Module")
        and C.scope_name("nowhere.at_all")[0] == "compiled.nowhere.at_all",
        str(C.scope_name("layers.2.self_attn.o_proj.quant_method.x")),
    )
    # a program without sites is left alone
    check("no sites: not rewritten", C.rewrite("def call(args):\n    return args\n", 99) is None)

    # Triton's cache: set where Inductor would (its cache dir, the current device) when unset, and
    # left alone when vLLM or the user set it
    stubs = {
        "torch": types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_initialized=lambda: True, current_device=lambda: 1)
        ),
        "torch._inductor": types.ModuleType("torch._inductor"),
        "torch._inductor.runtime": types.ModuleType("torch._inductor.runtime"),
        "torch._inductor.runtime.cache_dir_utils": types.SimpleNamespace(triton_cache_dir=lambda d: f"/ind/triton/{d}"),
    }
    saved = {k: sys.modules.get(k) for k in stubs}
    env = os.environ.pop("TRITON_CACHE_DIR", None)
    try:
        sys.modules.update(stubs)
        first = C.pin_triton_cache()
        check(
            "Triton's cache set where Inductor would",
            first == "/ind/triton/1" and os.environ.get("TRITON_CACHE_DIR") == first,
            str(first),
        )
        os.environ["TRITON_CACHE_DIR"] = "/vllm/triton_cache"
        check(
            "Triton's cache left as set",
            C.pin_triton_cache() is None and os.environ["TRITON_CACHE_DIR"] == "/vllm/triton_cache",
        )
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        os.environ.pop("TRITON_CACHE_DIR", None)
        if env is not None:
            os.environ["TRITON_CACHE_DIR"] = env

    print(f"compiled offline: {sum(checks)} checks passed, {len(checks) - sum(checks)} failed")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
