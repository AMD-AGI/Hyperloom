# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The vLLM adapter: steps, scopes and graph keys
from inside vLLM's v2 GPU model runner, with no change to vLLM.

vLLM loads it as a general plugin in every process (entry point
`vllm.general_plugins`); it does nothing unless RUPPELL_VLLM=1. When the
worker imports `vllm.v1.worker.gpu.model_runner`, the adapter wraps:

- `GPUModelRunner.load_model`: initializes ruppell (HIP is up by then),
  hooks every module of the target model (scopes `model.*`) and of the
  drafter (`drafter.*`, modules shared with the target keep their target
  scope), and records the run fields (model, tp, rank, role, cudagraph_mode).
- `profile_run`, `initialize_kv_cache` (the KV cache allocated and zeroed) and
  `capture_model`: named steps (ids from 2**40), so startup work is bounded and
  labelled. A named-step method called inside another (vLLM initializes a minimal
  KV cache inside capture's profiling) gets a scope only: steps do not nest.
- `execute_model` / `sample_tokens`: one engine step per non-dummy
  `execute_model` call, numbered by a per-worker counter from 1. The
  step opens before the runner updates its state and closes when
  `sample_tokens` returns (or at once when `execute_model` returns output
  itself). Its fields come from the scheduler output, which every rank
  receives identically, and its fingerprint hashes the request ids and
  token counts, so a merge can check the ranks agree.
- `Worker.compile_or_warm_up_model` (all of startup warmup: `kernel_warmup`
  and `warmup_kernels`) and `vllm.v1.worker.gpu.warmup._warmup_kernels`:
  vLLM's startup warmup drives
  execute_model and sample_tokens with made-up batches (an empty one, one of
  max_num_seqs requests); their steps are named `warmup` steps, so engine
  steps are the served workload's, numbered from its first.
- every wrapped method runs inside a scope `runner.<method>`, so the runner's
  own work (input preparation, copies, sampling) is attributed; module
  scopes nest inside it.
- `shutdown`: flushes the records, since a worker can be killed before the
  profiler finalizes.
- `torch.cuda.CUDAGraph.capture_begin`: every graph captured, directly, as
  a breakable segment, or by the speculator, is registered under
  `role|passN|gM`: role is `target` inside the model's capture and
  `drafter` inside the speculator's, N counts `capture_model` calls, M counts
  graphs within the pass. The key is only a name; the join is by graph.
  No scope is opened here: breakable segments begin and end inside module
  forwards, and a scope opened at one and closed at the other would break
  the stack.
- `BreakableCUDAGraphCapture.add_eager`: the eager function between two
  segments runs again at every replay, outside any module hook; it is
  wrapped in the scope that was innermost when it was added (op
  `eager_break`, one id per capture), so its kernels stay attributed. With
  the CPU op tree, the scope's first push (add_eager's capture-time call)
  sits inside the op that added it (`vllm::unified_attention_with_output`),
  which the export puts back around every replay of it.
- vLLM's compiled path (-O2), where module hooks do not run: each compiled
  piece, each launch site in a piece's generated program, and each attention
  layer get a scope, named as the module's hook would name it (`compiled.py`;
  RUPPELL_VLLM_COMPILED=0 turns it off).

- with RUPPELL_TUNING=FILE, in witness mode too: kernels vLLM tunes at run
  time by timing (Inductor's, `@triton.autotune`) take their choice from
  FILE, so a traced and an untraced server run the same program
  (`ruppell/adapters/tuning.py`).

Before patching, every wrapped method's signature is checked; a mismatch
leaves the process untraced and says which hook and why, rather than
tracing half the points. With RUPPELL_VLLM=1 and no runtime loaded, the
worker fails at load (ruppell.init refuses).
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import os
import sys
import threading
from typing import Any, List, Optional

log = logging.getLogger(__name__)

PATCHED_MARK = "_ruppell_patched"
ACTIVE = "active"
SELF_ARG = "self"
MODEL = "model"
DRAFTER = "drafter"
SPECULATOR = "speculator"

TARGET = "vllm.v1.worker.gpu.model_runner"
V1_RUNNER = "vllm.v1.worker.gpu_model_runner"
WARMUP = "vllm.v1.worker.gpu.warmup"
WORKER = "vllm.v1.worker.gpu_worker"
NAMED_BASE = 1 << 40

_tls = threading.local()
_state = {"patched": False, "mode": None, "pass": 0, "graph": 0, "named": 0, "step": 0, "open": None, "warmup": False}


def _log(msg: str) -> None:
    print(f"[ruppell] pid {os.getpid()}: {msg}", file=sys.stderr, flush=True)


def _device_rate_for_ranks(ranks: int) -> None:
    """One of several ranks: the device service (RUPPELL_DEVICE_COUNTERS, its rate not given) reads at
    ruppell.api.DEVICE_RANKS_RATE_HZ from now on, its reads otherwise holding up the other ranks at each collective."""
    from ruppell.api import lower_device_rate_for_ranks

    hz = lower_device_rate_for_ranks(ranks)
    if hz:
        _log(
            f"device service: {ranks} ranks, reading at {hz:g} Hz from now on (a rate given in "
            f"RUPPELL_DEVICE_COUNTERS=SET@RATE is kept)"
        )


# ---- fields ---------------------------------------------------------------------------------------


def step_fields(so: Any) -> dict:
    """Serving-schema fields of one engine step, from vLLM's SchedulerOutput."""
    sched = dict(so.num_scheduled_tokens)
    spec = {k: len(v) for k, v in (so.scheduled_spec_decode_tokens or {}).items()}
    computed = {}
    for r in so.scheduled_new_reqs:
        computed[r.req_id] = int(r.num_computed_tokens)
    cached = so.scheduled_cached_reqs
    for rid, n in zip(getattr(cached, "req_ids", []), getattr(cached, "num_computed_tokens", [])):
        computed[rid] = int(n)
    order = sorted(sched)
    new = {r.req_id for r in so.scheduled_new_reqs}  # may have one token left of its prompt, and decodes nothing
    decoding = [r not in new and sched[r] == 1 + spec.get(r, 0) for r in order]
    if not order:
        kind = "empty"
    elif all(decoding):
        kind = "decode"
    elif not any(decoding):
        kind = "prefill"
    else:
        kind = "mixed"
    fp = hashlib.blake2b(json.dumps([[r, sched[r], spec.get(r, 0)] for r in order]).encode(), digest_size=8).hexdigest()
    f = {
        "phase": "engine",
        "running_requests": len(order),
        "rows": int(so.total_num_scheduled_tokens),
        "spec_rows": int(sum(spec.values())),
        "context_lengths": [computed.get(r, 0) + int(sched[r]) for r in order],
        "kind": kind,
        "fingerprint": fp,
    }
    ann = step_annotation(so, computed)
    if ann:
        f["annotation"] = ann
    return f


def step_annotation(so: Any, computed: Optional[dict] = None) -> Optional[str]:
    """vLLM's detailed step annotation (``Worker.annotate_profile`` with
    ``detailed_trace_annotation``), computed as vLLM computes it, for the
    exported trace's step events: TraceLens reads a step's phase and attention
    shape from it. A request is context when it is new or vLLM's own
    ``is_context_phase`` says so (no output token yet: a chunked-prefill
    continuation is context), not by ruppell's ``kind`` rule. None when this
    vLLM cannot tell (no ``is_context_phase``, no ``num_output_tokens``)."""
    cached = so.scheduled_cached_reqs
    is_ctx = getattr(cached, "is_context_phase", None)
    if is_ctx is None:
        outs = getattr(cached, "num_output_tokens", None)
        if outs is None:
            return None
        n_out = dict(zip(cached.req_ids, outs))
        is_ctx = lambda r: n_out.get(r) == 0  # noqa: E731
    new = {r.req_id for r in so.scheduled_new_reqs}
    if computed is None:
        computed = {r.req_id: int(r.num_computed_tokens) for r in so.scheduled_new_reqs}
        computed.update(zip(cached.req_ids, (int(n) for n in cached.num_computed_tokens)))
    acc = {True: [0, 0, 0, 0, 0], False: [0, 0, 0, 0, 0]}  # requests, sq, sk, sqsq, sqsk
    total = 0
    for rid, q in so.num_scheduled_tokens.items():
        q = int(q)
        s = computed.get(rid, 0) + q
        a = acc[rid in new or bool(is_ctx(rid))]
        a[0] += 1
        a[1] += q
        a[2] += s
        a[3] += q * q
        a[4] += q * s
        total += q
    c, g = acc[True], acc[False]
    return (
        f"execute_{total}_context_{c[0]}(sq{c[1]}sk{c[2]}sqsq{c[3]}sqsk{c[4]})"
        f"_generation_{g[0]}(sq{g[1]}sk{g[2]}sqsq{g[3]}sqsk{g[4]})"
    )


# ---- graph keys -----------------------------------------------------------------------------------


def _patch_graph_capture() -> None:
    import torch

    import ruppell._lib as _lib
    from ruppell.api import _define

    cls = torch.cuda.CUDAGraph
    if getattr(cls, PATCHED_MARK, False):
        return
    orig = cls.capture_begin

    def capture_begin(self, *args, **kwargs):
        if _state["mode"] == ACTIVE:
            role = getattr(_tls, "role", None) or "other"
            _state["graph"] += 1
            key = f"{role}|pass{_state['pass']}|g{_state['graph']:04d}"
            attrs = {"role": role, "pass": _state["pass"], "seq": _state["graph"]}
            _lib.tool().ruppell_capture_key(_define("graph", key, attrs))
        return orig(self, *args, **kwargs)

    cls.capture_begin = capture_begin
    cls._ruppell_patched = True


def _with_role(fn, role: str):
    if getattr(fn, "_ruppell_role", None):
        return fn

    def wrapped(*args, **kwargs):
        prev = getattr(_tls, "role", None)
        _tls.role = role
        try:
            return fn(*args, **kwargs)
        finally:
            _tls.role = prev

    wrapped._ruppell_role = role
    return wrapped


def _with_scope(fn, name: str):
    """Scope `name` around a speculator's propose, so the eager work it does
    outside the drafter's modules (input preparation, a DFlash drafter's
    context-K/V precompute) is the drafter's, not runner.sample_tokens'."""
    if getattr(fn, "_ruppell_scope", None):
        return fn
    from ruppell.api import scope

    def wrapped(*args, **kwargs):
        with scope(name, op=DRAFTER):
            return fn(*args, **kwargs)

    wrapped._ruppell_scope = name
    return wrapped


# ---- steps ----------------------------------------------------------------------------------------


def _runner_scope(method: str):
    """Scope `runner.<method>` around a runner method, so its own work (input
    preparation, copies, sampling) is attributed; module scopes nest inside."""
    if _state["mode"] != ACTIVE:
        return contextlib.nullcontext()
    from ruppell.api import scope

    return scope(f"runner.{method}", op="runner")


def _named(phase: str, fn):
    """fn runs as a named step `phase`; called inside another named step, as a scope
    `runner.<phase>` only, since steps do not nest (vLLM calls initialize_kv_cache again,
    is_profiling=True, from inside capture's profiling)."""
    import ruppell

    def run(*args, **kwargs):
        if _state.get("in_named"):
            with _runner_scope(phase):
                return fn(*args, **kwargs)
        _close_open()
        _state["named"] += 1
        sid = NAMED_BASE + _state["named"]
        ruppell.step_begin(sid, phase=phase)
        _state["in_named"] = True
        try:
            with _runner_scope(phase):
                return fn(*args, **kwargs)
        finally:
            _state["in_named"] = False
            ruppell.step_end(sid)

    return run


def _sampling():
    """RUPPELL_DETAIL: "all" (default), or "K/N": kernel detail for K of every N
    engine steps (steps whose id mod N < K, the same on every rank). Kernel
    dispatch tracing is the tracer's main host cost on a served model;
    startup, capture and warmup are always traced."""
    from ruppell.switches import detail_rate

    return detail_rate(os.environ.get("RUPPELL_DETAIL"))


def _detail_kinds() -> dict:
    """RUPPELL_DETAIL_KINDS: step kinds (decode, prefill, mixed) traced at a rate
    of their own, whatever RUPPELL_DETAIL samples: "mixed" (every mixed step)
    or "mixed:K/N" (K of every N mixed steps, counted per kind; every rank sees
    the same sequence of kinds, so ranks agree). Sampling by step count starves
    kinds that are few steps and much time: on AgentX at C32 (DeepSeek V4.1
    Flash served at TP4), mixed steps were
    55% of engine time after 300 s and 3 of 40 samples. Tracing every mixed
    step moved the operating point (C32 throughput -2.5%, C8 in flight +0.7%
    over the bound; MI350X)."""
    v = os.environ.get("RUPPELL_DETAIL_KINDS", "")
    out = {}
    for item in (x.strip() for x in v.split(",")):
        if not item:
            continue
        kind, _, rate = item.partition(":")
        kind = kind.strip()
        if kind not in ("decode", "prefill", "mixed", "empty"):
            raise ValueError(f"RUPPELL_DETAIL_KINDS={v}: unknown kind {kind!r}")
        k, n = 1, 1
        if rate:
            a, _, b = rate.partition("/")
            k, n = int(a), int(b)
            if not 0 < k <= n:
                raise ValueError(f"RUPPELL_DETAIL_KINDS={v}: want kind:K/N with 0 < K <= N")
        out[kind] = (k, n)
    return out


def _detail_rule(state: Optional[dict] = None) -> dict:
    """The detail rule this process applies, for its context (detail_rule.applied). ``state``: an adapter's
    state, this one's by default (the SGLang adapter passes its own)."""
    from ruppell.adapters import detail_rule

    st = _state if state is None else state
    return detail_rule.applied(st.get("sampling"), st.get("detail_kinds", {}), st.get("detail_skip", ()))


def _sample(sid: int, kind: Optional[str] = None) -> Optional[bool]:
    """Detail for engine step ``sid``, by this adapter's state; returns whether the step is a sampled detail
    step (None: full detail, every step traced)."""
    from ruppell.adapters import detail_rule

    return detail_rule.sample(_state, sid, kind)


def _counter_step(sid: int, detail_step: Optional[bool], kind: Optional[str] = None) -> Optional[int]:
    """Hardware counters (gray-parrot) for engine step ``sid`` of ``kind`` when the counter rule
    picks it (ruppell.counter_rule: on ROCm, by kind) and it is not a sampled detail step
    (RUPPELL_DETAIL_KINDS' steps included): every rank picks the same steps and groups. Counting
    goes on before the step's begin marker and off after its end marker (_close_open). Returns the
    group counted, or None."""
    import ruppell

    if not _state.get("counter_steps") or detail_step or not ruppell.is_counter_step(sid, kind):
        return None
    g = ruppell.counters(True, step=sid)
    if g < 0:
        return None
    _state["counting"] = True
    return g


def _close_open() -> None:
    import ruppell

    sid = _state["open"]
    if sid is not None:
        _state["open"] = None
        ruppell.step_end(sid)
        if _state.get("counting"):
            _state["counting"] = False
            ruppell.counters(False)


# ---- the runner -----------------------------------------------------------------------------------


def _context(runner: Any) -> dict:
    cfg = runner.vllm_config
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        rank = int(get_tensor_model_parallel_rank())
    except Exception:  # not initialized: single process
        log.debug("the tensor-parallel rank was not read", exc_info=True)
        rank = 0
    spec = cfg.speculative_config
    return {
        "model": str(cfg.model_config.model),
        "tp": int(cfg.parallel_config.tensor_parallel_size),
        "rank": rank,
        "role": "worker",
        "cudagraph_mode": str(cfg.compilation_config.cudagraph_mode),
        "breakable_cudagraph": os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH"),
        "speculative_method": getattr(spec, "method", None) if spec is not None else None,
        "num_speculative_tokens": getattr(spec, "num_speculative_tokens", None) if spec is not None else None,
        "vllm_runner": f"{type(runner).__module__}.{type(runner).__qualname__}",
    }


def _instrument(module: Any, prefix: str) -> int:
    from ruppell.torch_hooks import instrument

    return len(instrument(module, prefix)) // 2


# leading parameters, in order (execute_model reads dummy_run by position too)
EXPECTED = {
    "load_model": [SELF_ARG],
    "profile_run": [SELF_ARG],
    # profile_only names the profiling capture; builds without it (vLLM in
    # some vLLM development builds) capture only for serving
    "capture_model": [SELF_ARG],
    "execute_model": [SELF_ARG, "scheduler_output", "intermediate_tensors", "dummy_run"],
    "sample_tokens": [SELF_ARG, "grammar_output"],
}


def check_signatures(R: Any) -> List[str]:
    """Problems with the methods the adapter wraps (empty when all match)."""
    problems = []
    for name, want in EXPECTED.items():
        fn = getattr(R, name, None)
        if fn is None:
            problems.append(f"{name}: missing")
            continue
        params = list(inspect.signature(fn).parameters)
        if params[: len(want)] != want:
            problems.append(f"{name}: parameters {params[: len(want) + 2]}, expected to start with {want}")
    return problems


def _patch_breakable() -> Optional[str]:
    try:
        from vllm.compilation import breakable_cudagraph as bc
    except Exception as e:
        log.debug("breakable_cudagraph is not importable", exc_info=True)
        return f"breakable_cudagraph not importable ({e})"
    C = bc.BreakableCUDAGraphCapture
    if getattr(C, PATCHED_MARK, False):
        return None
    params = list(inspect.signature(C.add_eager).parameters)
    if params != [SELF_ARG, "fn"]:
        return f"BreakableCUDAGraphCapture.add_eager: parameters {params}, expected ['self', 'fn']"
    orig = C.add_eager

    def add_eager(self, fn):
        from ruppell.api import current_scope, pop_id, push_id, scope_id

        if _state["mode"] != ACTIVE:
            return orig(self, fn)
        name = current_scope() or "eager_break"
        # one id per capture (graph size), its first push the capture-time call of fn, which
        # add_eager makes inside the op that added it: the engine finds that op there, since
        # vLLM replays the Python implementation, not torch.ops
        cap = self.__dict__.get("_ruppell_cap")
        if cap is None:
            cap = self._ruppell_cap = _state["eager_caps"] = _state.get("eager_caps", 0) + 1
        # defined now; at every replay only the push (this runs per layer per step)
        sid = scope_id(name, op="eager_break", seq=self._num_eager_breaks, capture=cap)

        def scoped():
            push_id(sid, name)
            try:
                return fn()
            finally:
                pop_id()

        return orig(self, scoped)

    C.add_eager = add_eager
    C._ruppell_patched = True
    return None


def _start_once() -> None:
    """The first model load of a process starts the tool and reads the switches."""
    import ruppell

    if _state["mode"] is not None:
        return
    _state["mode"] = ruppell.init(schema="serving")
    _state["sampling"] = _sampling()
    _state["detail_kinds"] = _detail_kinds()
    from ruppell.adapters import detail_rule

    _state["detail_skip"] = detail_rule.skip_kinds()
    _state["counter_steps"] = _state["mode"] == ACTIVE and ruppell.counter_steps() is not None
    _patch_graph_capture()


def _hook_modules(runner: Any) -> dict:
    """Hook the target's and the drafter's modules; how many of each. RUPPELL_VLLM_HOOKS=0: no module hooks
    (a diagnostic of their cost: kernels lose their module scopes)."""
    hooks = os.environ.get("RUPPELL_VLLM_HOOKS") != "0"
    n_t = _instrument(runner.model, MODEL) if hooks else 0
    drafter = getattr(getattr(runner, SPECULATOR, None), MODEL, None)
    n_d = _instrument(drafter, DRAFTER) if hooks and drafter is not None and hasattr(drafter, "named_modules") else 0
    spec = getattr(runner, SPECULATOR, None)
    if hooks and spec is not None and callable(getattr(spec, "propose", None)):
        spec.propose = _with_scope(spec.propose, "drafter.propose")
    return {"target": n_t, "drafter": n_d}


def _describe_run(runner: Any) -> None:
    """Once the model is loaded in a process that traces: hook its modules and write the run's context."""
    import ruppell

    ctx = _context(runner)
    hooked = _hook_modules(runner)
    ctx["hooked_modules"] = hooked
    ctx["detail_rule"] = _detail_rule()
    if _state.get("compiled"):  # compiled regions' scopes take the hooks' names
        from ruppell.adapters.vllm import compiled

        compiled.set_root(runner.model, MODEL)
    ruppell.context(**ctx)
    _log(
        f"vllm adapter active: rank {ctx['rank']}/{ctx['tp']}, {hooked['target']} target and "
        f"{hooked['drafter']} drafter modules hooked, cudagraph_mode {ctx['cudagraph_mode']}"
    )
    _device_rate_for_ranks(int(ctx["tp"]))
    if getattr(runner.vllm_config, "shutdown_timeout", None) == 0:
        # vLLM then SIGKILLs the engine core's process tree at once on
        # SIGINT/SIGTERM (kill_process_tree), workers included, mid-flush
        _log(
            "vllm shutdown_timeout is 0: at shutdown the workers are killed before their last flush and "
            "lose their last seconds of records; serve with --shutdown-timeout 60"
        )


def _log_compiled() -> None:
    """One line on the compiled regions found, once a capture pass has ended."""
    if not (_state.get("compiled") and _state["mode"] == ACTIVE):
        return
    from ruppell.adapters.vllm import compiled

    s = compiled.summary()
    if s["programs"]:
        _log(
            f"compiled regions: {s['programs']} programs, {s['sites']} launch sites, "
            f"{s['pieces']} pieces scoped, sites placed by {s['resolved']}, splitting ops scoped: "
            f"{s['inlined']} inlined, {s['splitting']} as modules"
        )


def _begin_step(scheduler_output: Any) -> None:
    """Open the step of one execute_model call."""
    import ruppell
    from ruppell.adapters import detail_rule

    if not _state["warmup"] and detail_rule.closed(_state):
        _state["step"] += 1
        return
    fields = step_fields(scheduler_output)
    if _state["warmup"]:
        # vLLM's startup warmup drives execute_model with made-up batches:
        # a named step, not an engine step of the served workload
        _state["named"] += 1
        sid = NAMED_BASE + _state["named"]
        fields["phase"] = "warmup"
    else:
        _state["step"] += 1
        sid = _state["step"]
        g = _counter_step(sid, _sample(sid, fields.get("kind")), fields.get("kind"))
        if g is not None:
            fields["counters"] = g
    ruppell.step_begin(sid, **fields)
    _state["open"] = sid


def patch_runner(mod: Any) -> None:
    import ruppell

    R = mod.GPUModelRunner
    if getattr(R, PATCHED_MARK, False):
        return
    problems = check_signatures(R)
    if problems:
        from ruppell.adapters import not_active

        _log(
            "vllm adapter NOT active in this process; hooks do not match the runner: "
            + "; ".join(problems)
            + ". The process runs without steps or scopes, and "
            + not_active("vllm", problems)
        )
        return
    problem = _patch_breakable()
    if problem:
        _log(f"eager breaks will not be scoped: {problem}")
    orig_load, orig_profile = R.load_model, R.profile_run
    orig_capture, orig_exec, orig_sample = R.capture_model, R.execute_model, R.sample_tokens
    orig_shutdown = getattr(R, "shutdown", None)

    def load_model(self, *args, **kwargs):
        _start_once()
        sid = NAMED_BASE + 0
        ruppell.step_begin(sid, phase="load_model")
        try:
            with _runner_scope("load_model"):
                out = orig_load(self, *args, **kwargs)
        finally:
            ruppell.step_end(sid)
        if _state["mode"] == ACTIVE:
            _describe_run(self)
        return out

    def capture_model(self, *args, **kwargs):
        _state["pass"] += 1
        _state["graph"] = 0
        mgr = getattr(self, "cudagraph_manager", None)
        if mgr is not None:
            mgr.capture = _with_role(mgr.capture, "target")
        spec = getattr(self, SPECULATOR, None)
        if spec is not None and hasattr(spec, "capture"):
            spec.capture = _with_role(spec.capture, DRAFTER)
        profile_only = kwargs.get("profile_only", False)
        out = _named("capture_model_profile" if profile_only else "capture_model", orig_capture)(self, *args, **kwargs)
        _log_compiled()
        return out

    def execute_model(self, scheduler_output, *args, **kwargs):
        dummy = kwargs.get("dummy_run", args[1] if len(args) > 1 else False)
        if dummy:
            return orig_exec(self, scheduler_output, *args, **kwargs)
        _close_open()
        _begin_step(scheduler_output)
        with _runner_scope("execute_model"):
            out = orig_exec(self, scheduler_output, *args, **kwargs)
        if out is not None:
            _close_open()
        return out

    def sample_tokens(self, *args, **kwargs):
        try:
            with _runner_scope("sample_tokens"):
                return orig_sample(self, *args, **kwargs)
        finally:
            _close_open()

    def shutdown(self, *args, **kwargs):
        if _state["mode"] == ACTIVE:
            _close_open()
            # the worker's last flush, marked complete once it returns: a worker
            # killed before then reads as incomplete rather than as 0 dropped
            from ruppell.adapters.vllm import collectives

            collectives.flush_timing()
            ruppell.flush(complete=True)
        return orig_shutdown(self, *args, **kwargs)

    R.load_model = load_model
    if orig_shutdown is not None:
        R.shutdown = shutdown
    R.profile_run = _named("profile_run", orig_profile)
    # the KV cache is allocated zeroed here (allocate_kv_cache: one torch.zeros int8 buffer), 2.2% of
    # a small run's GPU time with no scope before; optional: older runners lack it
    kv = getattr(R, "initialize_kv_cache", None)
    if kv is not None:
        params = list(inspect.signature(kv).parameters)
        if params[:2] == [SELF_ARG, "kv_cache_config"]:
            R.initialize_kv_cache = _named("initialize_kv_cache", kv)
        else:
            _log(
                f"initialize_kv_cache: parameters {params[:4]}, expected to start with ['self', 'kv_cache_config']; "
                "the KV cache's zero-fill stays unscoped"
            )
    R.capture_model = capture_model
    R.execute_model = execute_model
    R.sample_tokens = sample_tokens
    R._ruppell_patched = True
    _log(f"patched {TARGET}.GPUModelRunner")


def refuse_v1_runner(mod: Any) -> None:
    """The v1 runner (vLLM up to 0.27) has no hooks here. Said when one is made: the v2 runner borrows its functions."""
    init = mod.GPUModelRunner.__init__

    def __init__(self, *args, **kwargs):
        from ruppell.adapters import not_active

        _log("vllm adapter NOT active in this process: " + not_active("vllm", ["the v1 model runner has no hooks"]))
        init(self, *args, **kwargs)

    mod.GPUModelRunner.__init__ = __init__


def patch_warmup(mod: Any) -> None:
    """Flag vLLM's startup warmup (`_warmup_kernels`, which drives
    execute_model and sample_tokens with made-up batches), so its steps are
    named `warmup` rather than counted as engine steps."""
    # `_warmup_kernels`, or `warmup_kernels` in later builds (which the worker
    # imports by name: there Worker.compile_or_warm_up_model, wrapped as a
    # whole by patch_worker, is what names these steps)
    attr = "_warmup_kernels" if hasattr(mod, "_warmup_kernels") else "warmup_kernels"
    fn = getattr(mod, attr, None)
    if fn is None or getattr(fn, "_ruppell_wrapped", False):
        if fn is None:
            _log(f"{WARMUP}: no _warmup_kernels or warmup_kernels; startup warmup is named only through the worker")
        return
    params = list(inspect.signature(fn).parameters)
    if params[:3] != ["model_runner", "worker_execute_model", "worker_sample_tokens"]:
        _log(f"{WARMUP}.{attr}: parameters {params}; startup warmup is named only through the worker")
        return

    setattr(mod, attr, _as_warmup(fn))


def _as_warmup(fn):
    """fn runs as startup warmup: execute_model inside it opens named warmup steps."""

    def wrapped(*args, **kwargs):
        prev = _state["warmup"]
        _state["warmup"] = True
        try:
            return fn(*args, **kwargs)
        finally:
            _close_open()
            _state["warmup"] = prev

    wrapped._ruppell_wrapped = True
    return wrapped


def patch_worker(mod: Any) -> None:
    """All of the worker's `compile_or_warm_up_model` is startup: besides
    `_warmup_kernels` it runs `kernel_warmup`, which also drives
    execute_model (without this, three such steps counted as engine steps 1-3)."""
    W = getattr(mod, "Worker", None)
    fn = getattr(W, "compile_or_warm_up_model", None) if W is not None else None
    if fn is None:
        _log(f"{WORKER}.Worker.compile_or_warm_up_model not found: startup steps may count as engine steps")
        return
    if not getattr(fn, "_ruppell_wrapped", False):
        W.compile_or_warm_up_model = _as_warmup(fn)


# ---- installation ---------------------------------------------------------------------------------

PATCHES = {TARGET: patch_runner, V1_RUNNER: refuse_v1_runner, WARMUP: patch_warmup, WORKER: patch_worker}


def register() -> None:
    """vLLM general-plugin entry point."""
    if os.environ.get("RUPPELL_VLLM") != "1" or _state["patched"]:
        return
    _state["patched"] = True
    from ruppell.adapters import torch_profiler, tuning

    torch_profiler.install(_state)
    if tuning.enabled():  # RUPPELL_TUNING: run-time tuning pinned across processes and servers
        PATCHES.update(tuning.PATCHES)
    from ruppell.adapters.vllm import collectives

    if collectives.enabled():  # each collective call beside the kernels' scope
        PATCHES.update(collectives.patches())
        collectives.patch_torch_distributed()
        collectives.patch_capture_count()
    from ruppell.adapters.vllm import compiled

    if compiled.enabled():  # scopes inside vLLM's compiled regions
        _state["compiled"] = True
        PATCHES.update(compiled.patches())
    pending = False
    for name, patch in PATCHES.items():
        mod = sys.modules.get(name)
        if mod is not None:
            patch(mod)
        else:
            pending = True
    if pending:  # patched right after their import: the API server and the engine core never import them
        from ruppell.adapters.post_import import PostImport

        sys.meta_path.insert(0, PostImport(PATCHES))
