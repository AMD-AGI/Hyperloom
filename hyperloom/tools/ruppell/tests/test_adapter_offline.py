# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the vLLM adapter's plumbing (no GPU, no vLLM).

    PYTHONPATH=python python3 tests/test_adapter_offline.py

A fake `vllm` package with the runner's method signatures at the pin: the
post-import hook patches the runner when the worker imports it, and a runner
whose signatures differ is left alone. Step fields from a fake scheduler
output: kinds, context lengths, and a fingerprint that does not depend on
dict order.
"""

import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "..", "python")

RUNNER = """
class GPUModelRunner:
    def load_model(self, load_dummy_weights=False, *args, **kwargs): pass
    def profile_run(self): pass
    def capture_model(self, *, profile_only=False): return 0
    def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False, skip_attn_for_dummy_run=False): pass
    def sample_tokens(self, grammar_output): pass
    def initialize_kv_cache(self, kv_cache_config, is_profiling=False, kv_cache_allocation_context=None): pass
"""

BREAKABLE = """
class BreakableCUDAGraphCapture:
    _num_eager_breaks = 0
    def add_eager(self, fn): return fn()
"""

WARMUP = """
def _warmup_kernels(model_runner, worker_execute_model, worker_sample_tokens): pass
def warmup_kernels(model_runner, worker_execute_model, worker_sample_tokens):
    _warmup_kernels(model_runner, worker_execute_model, worker_sample_tokens)
"""

WORKER_SRC = """
class Worker:
    def compile_or_warm_up_model(self): return 0
"""

CHILD = """
import os, sys
import ruppell.adapters.vllm as a
a.register()
import vllm.v1.worker.gpu.model_runner as m
print("patched", getattr(m.GPUModelRunner, "_ruppell_patched", False))
print("kv_named", m.GPUModelRunner.initialize_kv_cache.__qualname__.startswith("_named."))
from vllm.compilation import breakable_cudagraph as bc
print("breakable", getattr(bc.BreakableCUDAGraphCapture, "_ruppell_patched", False))
from vllm.v1.worker.gpu.warmup import warmup_kernels
import vllm.v1.worker.gpu.warmup as w
print("warmup", getattr(w._warmup_kernels, "_ruppell_wrapped", False))
import vllm.v1.worker.gpu_worker as gw
print("worker", getattr(gw.Worker.compile_or_warm_up_model, "_ruppell_wrapped", False))
"""


def fake_vllm(root, runner_src):
    for d in ["vllm", "vllm/v1", "vllm/v1/worker", "vllm/v1/worker/gpu", "vllm/compilation"]:
        os.makedirs(os.path.join(root, d), exist_ok=True)
        open(os.path.join(root, d, "__init__.py"), "w").close()
    with open(os.path.join(root, "vllm/v1/worker/gpu/model_runner.py"), "w") as f:
        f.write(textwrap.dedent(runner_src))
    with open(os.path.join(root, "vllm/v1/worker/gpu_worker.py"), "w") as f:
        f.write(textwrap.dedent(WORKER_SRC))
    with open(os.path.join(root, "vllm/v1/worker/gpu/warmup.py"), "w") as f:
        f.write(textwrap.dedent(WARMUP))
    with open(os.path.join(root, "vllm/compilation/breakable_cudagraph.py"), "w") as f:
        f.write(textwrap.dedent(BREAKABLE))


def run_child(root, flag="1"):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([PY, root]), RUPPELL_VLLM=flag)
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout, r.stderr


class NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        good = os.path.join(tmp, "good")
        fake_vllm(good, RUNNER)
        out, err = run_child(good)
        assert "patched True" in out and "breakable True" in out and "warmup True" in out and "worker True" in out, (
            out,
            err,
        )
        assert "kv_named True" in out, (out, err)
        out, _ = run_child(good, flag="0")
        assert "patched False" in out, out

        bad = os.path.join(tmp, "bad")
        fake_vllm(
            bad,
            RUNNER.replace(
                "scheduler_output, intermediate_tensors=None, dummy_run=False",
                "scheduler_output, dummy_run=False, intermediate_tensors=None",
            ),
        )
        out_dir = os.path.join(tmp, "run")
        os.environ["RUPPELL_OUT"] = out_dir
        out, err = run_child(bad)
        assert "patched False" in out and "NOT active" in err and "execute_model" in err, (out, err)

        # an adapter that does not attach switches the process's kernel records off and tells the run why
        notes = [n for n in os.listdir(out_dir) if n.startswith("adapter_not_active-")]
        assert len(notes) == 1 and "kernel records are switched off" in err, (notes, err)
        import json as _json

        note = _json.loads(Path(out_dir, notes[0]).read_text())
        assert note["adapter"] == "vllm" and any("execute_model" in p for p in note["problems"]), note
        del os.environ["RUPPELL_OUT"]

    sys.path.insert(0, PY)
    import ruppell
    from ruppell.adapters.vllm import _as_warmup, _named, _state, step_fields

    # a named step inside another (initialize_kv_cache inside capture's profiling) is a scope, not a
    # second step: steps do not nest
    begun, ended = [], []
    real_begin, real_end = ruppell.step_begin, ruppell.step_end
    ruppell.step_begin = lambda sid, **f: begun.append(f.get("phase"))
    ruppell.step_end = lambda sid, **f: ended.append(sid)
    try:
        inner = _named("initialize_kv_cache", lambda: "kv")
        outer = _named("capture_model_profile", lambda: inner())
        assert outer() == "kv" and begun == ["capture_model_profile"] and len(ended) == 1, (begun, ended)
        assert inner() == "kv" and begun == ["capture_model_profile", "initialize_kv_cache"], begun
        assert _state.get("in_named") is False, _state.get("in_named")
    finally:
        ruppell.step_begin, ruppell.step_end = real_begin, real_end

    # nested warmup (a worker's startup around _warmup_kernels) restores the flag
    seen = []
    inner = _as_warmup(lambda: seen.append(_state["warmup"]))
    outer = _as_warmup(lambda: (inner(), seen.append(_state["warmup"])))
    outer()
    assert seen == [True, True] and _state["warmup"] is False, (seen, _state["warmup"])

    def so(sched, spec, new, cached):
        return NS(
            num_scheduled_tokens=sched,
            total_num_scheduled_tokens=sum(sched.values()),
            scheduled_spec_decode_tokens=spec,
            scheduled_new_reqs=[NS(req_id=r, num_computed_tokens=n) for r, n in new.items()],
            scheduled_cached_reqs=NS(req_ids=list(cached), num_computed_tokens=list(cached.values())),
        )

    dec = step_fields(so({"a": 6, "b": 6}, {"a": [0] * 5, "b": [0] * 5}, {}, {"a": 100, "b": 200}))
    assert dec["kind"] == "decode" and dec["rows"] == 12 and dec["spec_rows"] == 10, dec
    assert dec["context_lengths"] == [106, 206] and dec["running_requests"] == 2, dec
    mix = step_fields(so({"a": 6, "c": 500}, {"a": [0] * 5}, {"c": 0}, {"a": 100}))
    assert mix["kind"] == "mixed" and mix["context_lengths"] == [106, 500], mix
    pre = step_fields(so({"c": 500}, {}, {"c": 0}, {}))
    assert pre["kind"] == "prefill", pre
    cached = step_fields(so({"c": 1}, {}, {"c": 499}, {}))  # all but one token of the prompt was cached
    assert cached["kind"] == "prefill", cached
    empty = step_fields(so({}, {}, {}, {}))
    assert empty["kind"] == "empty" and empty["running_requests"] == 0, empty
    swapped = step_fields(so({"b": 6, "a": 6}, {"b": [0] * 5, "a": [0] * 5}, {}, {"b": 200, "a": 100}))
    assert swapped["fingerprint"] == dec["fingerprint"], (swapped, dec)
    assert (
        step_fields(so({"a": 6, "b": 5}, {"a": [0] * 5, "b": [0] * 4}, {}, {"a": 100, "b": 200}))["fingerprint"]
        != dec["fingerprint"]
    )
    assert "annotation" not in dec  # this cached-request data has no num_output_tokens: no phase rule

    # vLLM's own step annotation: the same string as
    # Worker.annotate_profile's detailed form, on vLLM's phase rule, parsed by TraceLens's pattern
    import re
    from ruppell.adapters.vllm import step_annotation

    class Cached(NS):
        def is_context_phase(self, rid):  # vLLM's CachedRequestData.is_context_phase
            n = dict(zip(self.req_ids, self.num_output_tokens)).get(rid)
            return n is not None and n == 0

    def so2(sched, new, cached, outs, ctx_phase=True, spec=None):
        c = (Cached if ctx_phase else NS)(
            req_ids=list(cached), num_computed_tokens=list(cached.values()), num_output_tokens=[outs[r] for r in cached]
        )
        return NS(
            num_scheduled_tokens=sched,
            total_num_scheduled_tokens=sum(sched.values()),
            scheduled_spec_decode_tokens=spec or {},
            scheduled_new_reqs=[NS(req_id=r, num_computed_tokens=n) for r, n in new.items()],
            scheduled_cached_reqs=c,
        )

    def vllm_annotate(
        so,
    ):  # vLLM's gpu_worker.py (annotate_profile) and utils.py (compute_iteration_details), the detailed branch
        new_ids = {r.req_id for r in so.scheduled_new_reqs}
        nct = {r.req_id: r.num_computed_tokens for r in so.scheduled_new_reqs}
        for rid, n in zip(so.scheduled_cached_reqs.req_ids, so.scheduled_cached_reqs.num_computed_tokens):
            nct[rid] = n
        c = [0] * 5
        g = [0] * 5
        tot = 0
        for rid, q in so.num_scheduled_tokens.items():
            tot += q
            sl = nct.get(rid, 0) + q
            a = c if (so.scheduled_cached_reqs.is_context_phase(rid) or rid in new_ids) else g
            a[0] += 1
            a[1] += q
            a[2] += sl
            a[3] += q * q
            a[4] += q * sl
        return (
            f"execute_{tot}_context_{c[0]}(sq{c[1]}sk{c[2]}sqsq{c[3]}sqsk{c[4]})_generation_{g[0]}"
            f"(sq{g[1]}sk{g[2]}sqsq{g[3]}sqsk{g[4]})"
        )

    tl = re.compile(r"execute_\d+_context_\d+\(sq\d+sk\d+sqsq\d+sqsk\d+\)_generation_\d+\(sq\d+sk\d+sqsq\d+sqsk\d+\)")
    # a new request with 20 tokens computed (a prefix-cache hit), a chunked-prefill continuation
    # (cached, no output yet: context) and two speculative decodes (cached, with output: generation)
    case = so2(
        {"n": 500, "k": 256, "a": 6, "b": 6},
        {"n": 20},
        {"k": 512, "a": 100, "b": 200},
        {"k": 0, "a": 3, "b": 9},
        spec={"a": [0] * 5, "b": [0] * 5},
    )
    got = step_fields(case)["annotation"]
    assert got == vllm_annotate(case), (got, vllm_annotate(case))
    assert got == ("execute_768_context_2(sq756sk1288sqsq315536sqsk456608)_generation_2(sq12sk312sqsq72sqsk1872)"), got
    assert tl.fullmatch(got), got
    # ruppell's kind is its own rule (decode when a request schedules 1 + its spec tokens); the phase is vLLM's
    assert step_fields(case)["kind"] == "mixed"
    # an older vLLM without is_context_phase: the same rule from num_output_tokens
    assert (
        step_annotation(
            so2(
                {"n": 500, "k": 256, "a": 6, "b": 6},
                {"n": 20},
                {"k": 512, "a": 100, "b": 200},
                {"k": 0, "a": 3, "b": 9},
                ctx_phase=False,
            )
        )
        == got
    )
    empty2 = step_annotation(so2({}, {}, {}, {}))
    assert empty2 == "execute_0_context_0(sq0sk0sqsq0sqsk0)_generation_0(sq0sk0sqsq0sqsk0)" and tl.fullmatch(empty2)
    print("adapter offline tests: OK")


if __name__ == "__main__":
    main()
