# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The SGLang adapter: steps, scopes and graph keys from inside SGLang's scheduler and model
runner, with no change to SGLang. For SGLang v0.5.22 to v1.0.1; the facts below were observed on v0.5.22.

SGLang loads it as a general plugin (entry point `sglang.srt.plugins`) in every process
that calls `load_plugins()`: the main (HTTP) process, one scheduler per TP rank, the
detokenizer. It does nothing unless RUPPELL_SGLANG=1. Only schedulers run the model; in
a scheduler the plugin loads before the model, with `sglang.srt.managers.scheduler`
already imported. There it wraps:

- `Scheduler.init_model_worker`: imports the model runner and its graph runners (the
  scheduler imports them moments later anyway) and wraps them, below.
- `ModelRunner.load_model`: initializes ruppell (HIP is up by then), hooks every
  module of the target model (scopes `model.*`; a draft worker's model gets `drafter.*`)
  and records the run fields. `load_model`, `alloc_memory_pool`,
  `init_attention_backends` and `init_cuda_graphs` (runner warmup and every capture)
  are named steps (ids from 2**40), so startup work is bounded and labelled.
- `torch.cuda.CUDAGraph.capture_begin`: every graph captured, a whole decode graph or a
  breakable prefill segment, is registered under `role|kind|passN|gM`: role `target` or
  `drafter` (the capturing runner's model runner), kind `decode` or `prefill` (the graph
  runner), N counts `init_cuda_graphs` calls, M counts graphs within the pass; the
  captured shape is an attribute. The key is only a name; the join is by graph.
- `BreakableCUDAGraphCapture._begin_new_segment`: SGLang's breakable graphs
  keep the eager function between two segments in the graph's `_break_fns`,
  appended just before this call. Each runs again at every replay, outside any module
  hook, so it is wrapped in the scope that was
  innermost when it was added (op `eager_break`), as the vLLM adapter's `add_eager`.
- `Scheduler.run_batch`: one engine step per batch, numbered by a per-scheduler counter
  from 1. Every TP rank runs the same batches in the same order (observed: identical
  step sequences on both ranks at TP2), and the fingerprint hashes the request ids and
  token counts, so a merge can check. Under data-parallel attention each rank has its own
  scheduler and schedules its own batch: the ranks step together (a rank with nothing to
  run runs an idle batch, an engine step of kind `empty`), on different requests, so their
  fingerprints differ by design. The run field `rank_batches` says which (`own` there,
  `shared` otherwise), and a merge then holds the ranks to their number of steps alone.
  Fields come from the `ScheduleBatch`, and two from the scheduler: the requests waiting in
  its queue, and those in its running batch that this step does not run (a prefill batch
  runs alone, and the requests already decoding wait for it). With the step's own they
  are the requests in flight on this scheduler, which is what a load client counts. A step stays
  open until the next batch's `run_batch`, the loop's `on_idle`, or a named step: under
  the overlap loop (the default) batch N's sampling can be launched after `run_batch`
  returns (up to v1.0.0), and the last batch before idle has its result processed in an iteration that
  runs no batch, so closing any earlier would leave that work between steps. Batch N-1's
  result processing lands in step N, in its own scope. The overlap loop runs the forward
  on the scheduler's `forward_stream`, so the step's markers go there.
- startup requests: SGLang's HTTP warmup is a real request, so the main process tags it
  (`rid` `ruppell-warmup-<n>`), and a batch of only warmup or health-check requests is a
  named step (`server_warmup`, `health_check`), not an engine step.
- `sglang.srt.utils.custom_op`: SGLang's own ops (`sglang::outplace_all_reduce`) go through
  PyTorch's dispatcher, as under the PyTorch profiler, so the CPU op tree has them.
- every wrapped scheduler method runs in a scope `scheduler.<method>`, so the
  framework's own work (input preparation, copies, sampling) is attributed; module
  scopes nest inside it.
- collectives, as in the vLLM adapter (`ruppell/adapters/vllm/collectives.py`,
  `SGLANG_TARGETS`): each call to one of SGLang's communicators (custom all-reduce v1 and
  v2, quick all-reduce, PyNCCL, MSCCL++, symmetric memory, PCIe IPC; AITER's custom
  all-reduce on ROCm) and to torch.distributed pushes its kind beside the kernels' scope.
  RUPPELL_COLLECTIVES=0 turns this off.
- `Scheduler.release_host_resources`, on the scheduler's graceful exit: flushes the
  records, marked complete. SGLang reaches it on SIGTERM to the server; on SIGINT the
  schedulers are killed first, so stop servers with SIGTERM.
- A SIGTERM sent to a scheduler itself, as a host's SIGTERM to the server's whole process
  group sends one: SGLang's scheduler sets no handler and dies of it before its graceful
  exit, so its records read incomplete. Each traced scheduler handles SIGTERM: the same last
  flush, marked complete, then the signal's own action, so it ends as it would have.
  RUPPELL_SGLANG_SIGTERM_FLUSH=0 leaves SIGTERM to SGLang.

Before patching, every wrapped method's signature is checked; a mismatch leaves the
process untraced and says which hook and why, rather than tracing half the points.
With RUPPELL_SGLANG=1 and no runtime loaded, the scheduler fails at load (ruppell.init
refuses), unless RUPPELL_FAIL_OPEN=1: then it runs untraced and says so once (ruppell.init
returns "off").

What must be set before HIP initializes is not done here, since the plugin loads inside
each process: `ruppell run` asks the adapter's launch module (`launch.py`) when
RUPPELL_SGLANG=1. It turns HIP graph packet capture off on ROCm 7.2.4 (workaround
sglang_graph_packet_capture, docs/workarounds.md).
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import os
import signal
import sys
import threading
from typing import Any, List, Optional

log = logging.getLogger(__name__)

REQS = "reqs"
PATCHED_MARK = "_ruppell_patched"
IS_DRAFT_WORKER = "is_draft_worker"
ACTIVE = "active"
SELF_ARG = "self"

SCHEDULER = "sglang.srt.managers.scheduler"
HTTP_SERVER = "sglang.srt.entrypoints.http_server"
MODEL_RUNNER = "sglang.srt.model_executor.model_runner"
DECODE_RUNNER = "sglang.srt.model_executor.runner.decode_cuda_graph_runner"
PREFILL_RUNNER = "sglang.srt.model_executor.runner.prefill_cuda_graph_runner"
BREAKABLE = "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph"
CUSTOM_OP = "sglang.srt.utils.custom_op"
NAMED_BASE = 1 << 40
WARMUP_RID = "ruppell-warmup-"
HEALTH_RID = "HEALTH_CHECK"  # sglang.srt.constants.HEALTH_CHECK_RID_PREFIX

_tls = threading.local()
_state = {
    "patched": False,
    "mode": None,
    "pass": 0,
    "graph": 0,
    "named": 0,
    "step": 0,
    "open": None,
    "open_stream": None,
    "model_side": False,
    "warmups": 0,
    "captured": {},
}


def _log(msg: str) -> None:
    print(f"[ruppell] pid {os.getpid()}: {msg}", file=sys.stderr, flush=True)


# ---- the scheduler's last flush -------------------------------------------------------------------


def _final_flush() -> None:
    """The scheduler's last flush, marked complete, once: from its graceful exit or a SIGTERM of its own.
    A scheduler killed before it (SIGINT to the server, or SIGKILL) reads as incomplete."""
    if _state["mode"] != ACTIVE or _state.get("flushed"):
        return
    _state["flushed"] = True
    import ruppell
    from ruppell.adapters.vllm import collectives

    _close_open()
    collectives.flush_timing()
    ruppell.flush(complete=True)


def _on_sigterm(signum, frame) -> None:
    """SIGTERM sent to this scheduler itself: the last flush, then the signal's action before ours, so the
    process ends as it would have (a Python handler called, else the default action taken again)."""
    _log("SIGTERM: the last flush")
    try:
        _final_flush()
        _log("SIGTERM: flushed, records complete")
    finally:
        before = _state.get("sigterm_before")
        if callable(before):
            before(signum, frame)
        else:
            signal.signal(signal.SIGTERM, before if before is not None else signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)


def _handle_sigterm() -> None:
    """Install _on_sigterm in this scheduler (RUPPELL_SGLANG_SIGTERM_FLUSH=0: not); only the main thread can."""
    if os.environ.get("RUPPELL_SGLANG_SIGTERM_FLUSH") == "0" or "sigterm_before" in _state:
        return
    try:
        _state["sigterm_before"] = signal.signal(signal.SIGTERM, _on_sigterm)
    except ValueError as e:  # not the main thread
        _log(f"SIGTERM not handled, its records may end incomplete under a SIGTERM of its own: {e}")
        return
    _log(f"SIGTERM handled: the last flush first (before it: {_state['sigterm_before']!r})")


def _keep_sigterm() -> None:
    """Take SIGTERM back if code run after load_model replaced our handler, chaining to what replaced it: on
    MI350X a traced scheduler still died of a group SIGTERM with no flush, the handler set
    at load_model gone. Called from the scheduler's loop, on its main thread; a lookup when nothing changed."""
    if "sigterm_before" not in _state:
        return
    current = signal.getsignal(signal.SIGTERM)
    if current is _on_sigterm:
        return
    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except ValueError:  # not the main thread: leave it, and do not look again
        _state.pop("sigterm_before", None)
        _log(f"SIGTERM: our handler was replaced by {current!r} and cannot be taken back off the main thread")
        return
    _log(f"SIGTERM: our handler was replaced by {current!r}; taken back, chained to it")
    _state["sigterm_before"] = current


# ---- fields ---------------------------------------------------------------------------------------


def _ints(x: Any) -> Optional[List[int]]:
    if x is None:
        return None
    if hasattr(x, "tolist"):
        x = x.tolist()
    return [int(v) for v in x]


def _tokens_and_context(batch: Any, reqs: list, mode: Any, spec: int) -> tuple:
    """Per request of a batch: the tokens scheduled and the context length; and whether the batch extends."""
    ext = _ints(getattr(batch, "extend_lens", None))
    pre = _ints(getattr(batch, "prefix_lens", None))
    extending = (mode.is_extend() or mode.is_mixed()) and ext is not None and len(ext) == len(reqs)
    if extending:
        ctx = [p + e for p, e in zip(pre, ext)] if pre is not None and len(pre) == len(ext) else list(ext)
        return ext, ctx, extending
    seq = _ints(getattr(batch, "seq_lens_cpu", None))
    if seq is None or len(seq) != len(reqs):  # spec-v2 overlap leaves it unset until the forward
        seq = [len(r.origin_input_ids or []) + len(r.output_ids or []) for r in reqs]
    return [1 + spec] * len(reqs), seq, extending


def _step_kind(decoding: List[bool]) -> str:
    """A step's kind, from which of its requests decode."""
    if not decoding:
        return "empty"
    if all(decoding):
        return "decode"
    return "mixed" if any(decoding) else "prefill"


def step_fields(batch: Any, draft_tokens: int = 0) -> dict:
    """Serving-schema fields of one engine step, from SGLang's ScheduleBatch.

    Per request: tokens scheduled (its extend length when the batch extends, else 1 plus
    its draft tokens) and its context length (prefix plus extend, or the sequence length
    the decode computes)."""
    reqs = list(getattr(batch, REQS, None) or [])
    mode = batch.forward_mode
    rids = [str(r.rid) for r in reqs]
    spec = draft_tokens if not batch.spec_algorithm.is_none() else 0
    tokens, ctx, extending = _tokens_and_context(batch, reqs, mode, spec)
    order = sorted(range(len(reqs)), key=lambda i: rids[i])
    # a batch that only extends decodes nothing: one token is what the prefix cache left of a prompt
    decoding = [tokens[i] == 1 + spec and (mode.is_mixed() or not extending) for i in order]
    kind = _step_kind(decoding)
    spec_rows = spec * sum(1 for d in decoding if d)
    fp = hashlib.blake2b(
        json.dumps([[rids[i], tokens[i], spec if decoding[k] else 0] for k, i in enumerate(order)]).encode(),
        digest_size=8,
    ).hexdigest()
    f = {
        "phase": "engine",
        "running_requests": len(order),
        "rows": int(sum(tokens)),
        "spec_rows": int(spec_rows),
        "context_lengths": [ctx[i] for i in order],
        "kind": kind,
        "fingerprint": fp,
        "forward_mode": getattr(mode, "name", str(mode)),
    }
    ann = step_annotation(mode, extending, tokens, ctx, spec)
    if ann:
        f["annotation"] = ann
    return f


def held_fields(scheduler: Any, batch: Any) -> dict:
    """The requests the scheduler holds beside the batch it runs, as step fields: `queued_requests`,
    waiting in its queue, and `paused_requests`, in its running batch and not in this step. Empty when
    this SGLang's scheduler does not have the two attributes read here."""
    try:
        in_step = {id(r) for r in (getattr(batch, REQS, None) or [])}
        return {
            "queued_requests": len(scheduler.waiting_queue),
            "paused_requests": sum(1 for r in scheduler.running_batch.reqs if id(r) not in in_step),
        }
    except Exception:  # an attribute this SGLang lacks
        log.debug("the scheduler's queues were not read", exc_info=True)
        return {}


def _agg(nqs: List[int], nkvs: List[int]) -> tuple:
    """(Σ N_Q, Σ N_KV, Σ N_Q², Σ N_Q·N_KV), as SGLang's step_span_utils._agg."""
    return (sum(nqs), sum(nkvs), sum(q * q for q in nqs), sum(q * k for q, k in zip(nqs, nkvs)))


def step_annotation(mode: Any, extending: bool, tokens: List[int], ctx: List[int], spec: int) -> Optional[str]:
    """SGLang's detailed step label (``build_step_span_name`` with
    ``build_detailed_annotation_suffix``), for the exported trace's step
    events. SGLang labels each ``ModelRunner.forward`` from its ForwardBatch;
    ruppell's step is one ``run_batch``, so the label is the target model's
    forward in it, from the ScheduleBatch's lengths: EXTEND, MIXED, DECODE, or
    VERIFY for a decode under speculative decoding (whose draft forwards fall
    inside the same step). None for any other mode (IDLE, ...)."""
    bs = len(tokens)
    if extending and mode.is_mixed():
        # a running decode is a length-1 extend; the rest are context chunks
        c = [(q, k) for q, k in zip(tokens, ctx) if q != 1]
        g = [(q, k) for q, k in zip(tokens, ctx) if q == 1]
        cs = _agg([q for q, _ in c], [k for _, k in c])
        gs = _agg([q for q, _ in g], [k for _, k in g])
        return (
            f"step[MIXED bs={bs} c={len(c)} g={len(g)} c_sq={cs[0]} c_sk={cs[1]} c_sqsq={cs[2]} c_sqsk={cs[3]} "
            f"g_sq={gs[0]} g_sk={gs[1]} g_sqsq={gs[2]} g_sqsk={gs[3]}]"
        )
    if extending and getattr(mode, "name", "") == "EXTEND":
        sq, sk, sqsq, sqsk = _agg(tokens, ctx)
        return f"step[EXTEND bs={bs} toks={sq} c_sq={sq} c_sqsq={sqsq} c_sqsk={sqsk} c_sk={sk}]"
    if bs and mode.is_decode():
        sq, sk, sqsq, sqsk = _agg(tokens, ctx)
        return f"step[{'VERIFY' if spec else 'DECODE'} bs={bs} g_sq={sq} g_sqsq={sqsq} g_sqsk={sqsk} g_sk={sk}]"
    return None


def startup_kind(batch: Any) -> Optional[str]:
    """`server_warmup` or `health_check` when every request of the batch is one."""
    rids = [str(r.rid) for r in (getattr(batch, REQS, None) or [])]
    if rids and all(r.startswith(WARMUP_RID) for r in rids):
        return "server_warmup"
    if rids and all(r.startswith(HEALTH_RID) for r in rids):
        return "health_check"
    return None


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
            kind = getattr(_tls, "kind", None) or "other"
            _state["graph"] += 1
            c = _state["captured"].get((role, kind))
            if c is not None:
                c["graphs"] += 1
            key = f"{role}|{kind}|pass{_state['pass']}|g{_state['graph']:04d}"
            attrs = {
                "role": role,
                "kind": kind,
                "pass": _state["pass"],
                "seq": _state["graph"],
                "shape": getattr(_tls, "shape", None),
            }
            _lib.tool().ruppell_capture_key(_define("graph", key, attrs))
        return orig(self, *args, **kwargs)

    cls.capture_begin = capture_begin
    cls._ruppell_patched = True


def _patch_graph_runner(C: Any, kind: str) -> Optional[str]:
    """Role and kind around the runner's capture, its shape around each capture_one_shape."""
    if getattr(C, PATCHED_MARK, False):
        return None
    problems = _check(C, {"capture": [SELF_ARG], "capture_one_shape": [SELF_ARG, "size"]})
    if problems:
        return "; ".join(problems)
    orig_capture, orig_shape = C.capture, C.capture_one_shape

    def capture(self, *args, **kwargs):
        prev = getattr(_tls, "role", None), getattr(_tls, "kind", None)
        mr = getattr(self, "model_runner", None)
        _tls.role = "drafter" if getattr(mr, IS_DRAFT_WORKER, False) else "target"
        _tls.kind = kind
        _state["captured"].setdefault((_tls.role, kind), {"runner": type(self).__name__, "shapes": 0, "graphs": 0})
        try:
            return orig_capture(self, *args, **kwargs)
        finally:
            _tls.role, _tls.kind = prev

    def capture_one_shape(self, size, *args, **kwargs):
        prev = getattr(_tls, "shape", None)
        _tls.shape = int(size)
        c = _state["captured"].get((getattr(_tls, "role", None), kind))
        if c is not None:
            c["shapes"] += 1
        try:
            return orig_shape(self, size, *args, **kwargs)
        finally:
            _tls.shape = prev

    C.capture = capture
    C.capture_one_shape = capture_one_shape
    C._ruppell_patched = True
    return None


def _patch_breakable(mod: Any) -> Optional[str]:
    C = getattr(mod, "BreakableCUDAGraphCapture", None)
    if C is None:
        return "BreakableCUDAGraphCapture missing"
    if getattr(C, PATCHED_MARK, False):
        return None
    problems = _check(C, {"_begin_new_segment": [SELF_ARG]})
    if problems:
        return "; ".join(problems)
    orig = C._begin_new_segment

    def _begin_new_segment(self):
        fns = getattr(getattr(self, "cuda_graph", None), "_break_fns", None)
        if _state["mode"] == ACTIVE and fns is not None:
            from ruppell.api import current_scope, pop_id, push_id, scope_id

            done = getattr(self, "_ruppell_scoped", 0)
            for i in range(done, len(fns)):
                name = current_scope() or "eager_break"
                # defined now; at every replay only the push (this runs per layer per step)
                sid = scope_id(name, op="eager_break", seq=i)
                fn = fns[i]

                def scoped(_fn=fn, _sid=sid, _name=name):
                    push_id(_sid, _name)
                    try:
                        return _fn()
                    finally:
                        pop_id()

                fns[i] = scoped
            self._ruppell_scoped = len(fns)
        return orig(self)

    C._begin_new_segment = _begin_new_segment
    C._ruppell_patched = True
    return None


# ---- steps ----------------------------------------------------------------------------------------


def _scope(name: str):
    """Scope `name` around a framework method, so its own work is attributed; module scopes
    nest inside it."""
    if _state["mode"] != ACTIVE:
        return contextlib.nullcontext()
    from ruppell.api import scope

    return scope(name, op="runner")


def _named(phase: str, fn, scope_name: Optional[str] = None):
    import ruppell

    def run(*args, **kwargs):
        if _state["mode"] is None:
            return fn(*args, **kwargs)
        _close_open()
        _state["named"] += 1
        sid = NAMED_BASE + _state["named"]
        ruppell.step_begin(sid, phase=phase)
        try:
            with _scope(scope_name or f"runner.{phase}"):
                return fn(*args, **kwargs)
        finally:
            ruppell.step_end(sid)

    return run


def _sample(sid: int, kind: Optional[str] = None) -> Optional[bool]:
    """RUPPELL_DETAIL / RUPPELL_DETAIL_KINDS, as in the vLLM adapter: detail for engine step
    ``sid``, by this adapter's state; returns whether it is a sampled detail step (None: every step traced)."""
    from ruppell.adapters import detail_rule

    return detail_rule.sample(_state, sid, kind)


def _counter_step(sid: int, detail_step: Optional[bool], kind: Optional[str] = None) -> Optional[int]:
    """gray-parrot counters for engine step ``sid`` of ``kind``, as in the vLLM adapter."""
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
        stream, _state["open_stream"] = _state.get("open_stream"), None
        ruppell.step_end(sid, stream=stream)
        if _state.get("counting"):
            _state["counting"] = False
            ruppell.counters(False)


# ---- the model runner -----------------------------------------------------------------------------


def attention_dp(par: Any) -> int:
    """The width of data-parallel attention in SGLang's parallel context (1: off, or not a name this
    SGLang has)."""
    try:
        return max(int(par.attn_dp_size), 1)
    except Exception:  # the context raises on a name it does not hold
        log.debug("the attention data-parallel size was not read", exc_info=True)
        return 1


def _context(mr: Any) -> dict:
    dp = 1
    try:
        from sglang.srt.runtime_context import get_parallel

        par = get_parallel()
        tp, rank = int(par.tp_size), int(par.tp_rank)
        dp = attention_dp(par)
    except Exception:  # not initialized: single process
        log.debug("the parallel context is not initialized", exc_info=True)
        tp, rank = 1, 0
    sa = getattr(mr, "server_args", None)
    try:
        from sglang.srt.runtime_context import get_spec

        spec = str(get_spec().speculative_algorithm)
    except Exception:
        log.debug("the speculative algorithm was not read", exc_info=True)
        spec = None
    return {
        "model": str(getattr(getattr(mr, "model_config", None), "model_path", None)),
        "tp": tp,
        "rank": rank,
        "role": "worker",
        # under data-parallel attention each rank schedules its own batch (engine.merge_report)
        "rank_batches": "own" if dp > 1 else "shared",
        "attention_dp": dp,
        "overlap_schedule": None if sa is None else not getattr(sa, "disable_overlap_schedule", False),
        "speculative_algorithm": spec,
        "sglang_runner": f"{type(mr).__module__}.{type(mr).__qualname__}",
    }


def _graph_mode(role: str = "target") -> str:
    """What the role's graph runners captured, e.g. 'decode:52 shapes/52 graphs,
    prefill:74 shapes/2146 graphs' (a prefill with more graphs than shapes is breakable:
    one segment per eager break, plus one); 'none' when nothing was captured (eager)."""
    out = [
        f"{kind}:{c['shapes']} shapes/{c['graphs']} graphs"
        for (r, kind), c in sorted(_state["captured"].items())
        if r == role and c["graphs"]
    ]
    return ",".join(out) or "none"


def _instrument(module: Any, prefix: str) -> int:
    from ruppell.torch_hooks import instrument

    return len(instrument(module, prefix)) // 2


def _check(C: Any, expected: dict) -> List[str]:
    """Problems with the methods to wrap (empty when all match): missing, or leading
    parameters other than expected."""
    problems = []
    for name, want in expected.items():
        fn = getattr(C, name, None)
        if fn is None:
            problems.append(f"{C.__qualname__}.{name}: missing")
            continue
        params = list(inspect.signature(fn).parameters)
        if params[: len(want)] != want:
            problems.append(
                f"{C.__qualname__}.{name}: parameters {params[: len(want) + 2]}, expected to start with {want}"
            )
    return problems


RUNNER_EXPECTED = {
    "load_model": [SELF_ARG],
    "alloc_memory_pool": [SELF_ARG],
    "init_attention_backends": [SELF_ARG],
    "init_cuda_graphs": [SELF_ARG],
}


def _patch_graph_side() -> List[str]:
    """Wrap the two graph runners and breakable capture. Returns the problem that leaves the
    process untraced (empty: wrapped; breakable capture is done without when it is not there)."""
    import importlib

    runners = []
    for modname, cls, kind in (
        (DECODE_RUNNER, "DecodeCudaGraphRunner", "decode"),
        (PREFILL_RUNNER, "PrefillCudaGraphRunner", "prefill"),
    ):
        try:
            runners.append((getattr(importlib.import_module(modname), cls), kind))
        except Exception as e:
            log.debug("a runner class is not importable", exc_info=True)
            return [f"{modname}.{cls}: {e}"]
    for C, kind in runners:
        p = _patch_graph_runner(C, kind)
        if p:
            return [p]
    try:
        p = _patch_breakable(importlib.import_module(BREAKABLE))
    except Exception as e:
        log.debug("the breakable graph module was not patched", exc_info=True)
        p = f"{BREAKABLE}: {e}"
    if p:
        _log(f"eager breaks will not be scoped: {p}")
    return []


def patch_model_side() -> List[str]:
    """Wrap the model runner, the graph runners and breakable capture. Returns problems
    that leave the process untraced (empty: all wrapped)."""
    import importlib

    import ruppell

    if _state["model_side"]:
        return []
    mrm = importlib.import_module(MODEL_RUNNER)
    R = mrm.ModelRunner
    problems = _check(R, RUNNER_EXPECTED) or _patch_graph_side()
    if problems:
        return problems
    # from v0.5.23 on SGLang calls its own ops past PyTorch's dispatcher, where the CPU op tree sees them, unless
    # it is profiled
    importlib.import_module(CUSTOM_OP)._profiling = lambda: True

    orig_load = R.load_model
    orig_cg = R.init_cuda_graphs

    def load_model(self, *args, **kwargs):
        from ruppell.adapters.vllm import _detail_kinds, _sampling

        if _state["mode"] is None:
            _state["mode"] = ruppell.init(schema="serving")
            _state["sampling"] = _sampling()
            _state["detail_kinds"] = _detail_kinds()
            from ruppell.adapters import detail_rule

            _state["detail_skip"] = detail_rule.skip_kinds()
            _state["counter_steps"] = _state["mode"] == ACTIVE and ruppell.counter_steps() is not None
            _patch_graph_capture()
            if _state["mode"] == ACTIVE:
                _handle_sigterm()  # a scheduler's own SIGTERM still ends with its last flush
        draft = bool(getattr(self, IS_DRAFT_WORKER, False))
        out = _named("load_model_drafter" if draft else "load_model", orig_load)(self, *args, **kwargs)
        if _state["mode"] == ACTIVE:
            # RUPPELL_SGLANG_HOOKS=0: no module hooks (a diagnostic of their cost)
            hooks = os.environ.get("RUPPELL_SGLANG_HOOKS") != "0"
            model = getattr(self, "model", None)
            n = _instrument(model, "drafter" if draft else "model") if hooks and model is not None else 0
            if draft:
                _log(f"sglang adapter: {n} drafter modules hooked")
            else:
                ctx = _context(self)
                ctx["hooked_modules"] = n
                from ruppell.adapters.vllm import _detail_rule

                ctx["detail_rule"] = _detail_rule(_state)
                ruppell.context(**ctx)
                _log(f"sglang adapter active: rank {ctx['rank']}/{ctx['tp']}, {n} target modules hooked")
                from ruppell.adapters.vllm import _device_rate_for_ranks

                _device_rate_for_ranks(int(ctx["tp"]))
        return out

    def init_cuda_graphs(self, *args, **kwargs):
        _state["pass"] += 1
        _state["graph"] = 0
        out = _named("init_cuda_graphs", orig_cg)(self, *args, **kwargs)
        if _state["mode"] == ACTIVE and not getattr(self, IS_DRAFT_WORKER, False):
            mode = _graph_mode()
            ruppell.context(cudagraph_mode=mode)  # the run field, once the captures are known
            _log(f"graphs: {mode}, pass {_state['pass']}")
        return out

    R.load_model = load_model
    R.alloc_memory_pool = _named("alloc_memory_pool", R.alloc_memory_pool)
    R.init_attention_backends = _named("init_attention_backends", R.init_attention_backends)
    R.init_cuda_graphs = init_cuda_graphs
    _state["model_side"] = True
    return []


# ---- the scheduler --------------------------------------------------------------------------------

SCHEDULER_EXPECTED = {
    "init_model_worker": [SELF_ARG],
    "get_next_batch_to_run": [SELF_ARG, "running_batch", "last_batch"],
    "run_batch": [SELF_ARG, "batch"],
    "process_batch_result": [SELF_ARG, "batch", "result"],
    "on_idle": [SELF_ARG],
    "release_host_resources": [SELF_ARG],
}


def _forward_stream(scheduler: Any) -> Any:
    """The stream the batch's forward runs on: the scheduler's forward_stream, but the current stream (None)
    without overlap up to v1.0.0. A later scheduler has no `enable_overlap`: both its loops run on forward_stream."""
    return scheduler.forward_stream if getattr(scheduler, "enable_overlap", True) else None


def _draft_tokens() -> int:
    try:
        from sglang.srt.runtime_context import get_spec

        n = get_spec().speculative_num_draft_tokens
        return max(int(n) - 1, 0) if n else 0
    except Exception:
        log.debug("the number of draft tokens was not read", exc_info=True)
        return 0


def patch_scheduler(mod: Any) -> None:
    import ruppell
    from ruppell.adapters import detail_rule

    S = getattr(mod, "Scheduler", None)
    if S is None or getattr(S, PATCHED_MARK, False):
        return
    problems = _check(S, SCHEDULER_EXPECTED)
    if problems:
        from ruppell.adapters import not_active

        _log(
            "sglang adapter NOT active in this process; hooks do not match the scheduler: "
            + "; ".join(problems)
            + ". The process runs without steps or scopes, and "
            + not_active("sglang", problems)
        )
        return
    orig = {name: getattr(S, name) for name in SCHEDULER_EXPECTED}

    def init_model_worker(self, *args, **kwargs):
        problems = patch_model_side()
        if problems:
            from ruppell.adapters import not_active

            _log(
                "sglang adapter NOT active in this process; hooks do not match the model runner: "
                + "; ".join(problems)
                + ". The process runs without steps or scopes, and "
                + not_active("sglang", problems)
            )
        return orig["init_model_worker"](self, *args, **kwargs)

    def get_next_batch_to_run(self, *args, **kwargs):
        # The next batch is prepared here, before run_batch: KV slots allocated, request-to-token
        # rows written, sequence lengths advanced (kernels on the scheduler's stream). While
        # serving, that lands in the open step (batch N-1's). After idle no step is open, so
        # requests waiting get a named step `prepare`, closed when the batch runs; an idle loop
        # with nothing waiting opens none.
        _keep_sigterm()
        if _state["mode"] == ACTIVE and _state["open"] is None and getattr(self, "waiting_queue", None):
            _state["named"] += 1
            sid = NAMED_BASE + _state["named"]
            # markers on the engine steps' stream: a marker on the scheduler's own stream would
            # make the engine place that stream's kernels (this preparation) by GPU time, where
            # under overlap they run across step boundaries; owned by launch time, they do not
            stream = _forward_stream(self)
            ruppell.step_begin(sid, stream=stream, phase="prepare")
            _state["open"], _state["open_stream"] = sid, stream
        with _scope("scheduler.get_next_batch_to_run"):
            return orig["get_next_batch_to_run"](self, *args, **kwargs)

    def run_batch(self, batch, *args, **kwargs):
        if _state["mode"] != ACTIVE or batch.forward_mode.is_prebuilt():
            return orig["run_batch"](self, batch, *args, **kwargs)
        _close_open()
        if detail_rule.closed(_state):
            _state["step"] += 1
            return orig["run_batch"](self, batch, *args, **kwargs)
        fields = step_fields(batch, _state.setdefault("draft_tokens", _draft_tokens()))
        held = held_fields(self, batch)
        if not held and not _state.get("held_missing"):
            _state["held_missing"] = True
            _log(
                "the scheduler's queue and running batch were not found: steps record their own requests only, "
                "so a load check counts fewer than the client where requests wait"
            )
        fields.update(held)
        named = startup_kind(batch)
        if named:
            _state["named"] += 1
            sid = NAMED_BASE + _state["named"]
            fields["phase"] = named
        else:
            _state["step"] += 1
            sid = _state["step"]
            g = _counter_step(sid, _sample(sid, fields.get("kind")), fields.get("kind"))
            if g is not None:
                fields["counters"] = g
        stream = _forward_stream(self)
        ruppell.step_begin(sid, stream=stream, **fields)
        _state["open"], _state["open_stream"] = sid, stream
        with _scope("scheduler.run_batch"):
            return orig["run_batch"](self, batch, *args, **kwargs)

    def process_batch_result(self, batch, result, *args, **kwargs):
        with _scope("scheduler.process_batch_result"):
            return orig["process_batch_result"](self, batch, result, *args, **kwargs)

    def on_idle(self, *args, **kwargs):
        _close_open()
        return orig["on_idle"](self, *args, **kwargs)

    def release_host_resources(self, *args, **kwargs):
        _final_flush()
        return orig["release_host_resources"](self, *args, **kwargs)

    S.init_model_worker = init_model_worker
    S.get_next_batch_to_run = get_next_batch_to_run
    S.run_batch = run_batch
    S.process_batch_result = process_batch_result
    S.on_idle = on_idle
    S.release_host_resources = release_host_resources
    delayed_sample = getattr(S, "launch_batch_sample_if_needed", None)
    if delayed_sample is not None:  # up to v1.0.0; later ones sample inside run_batch

        def launch_batch_sample_if_needed(self, *args, **kwargs):
            with _scope("scheduler.launch_batch_sample"):
                return delayed_sample(self, *args, **kwargs)

        S.launch_batch_sample_if_needed = launch_batch_sample_if_needed
    S._ruppell_patched = True
    _log(f"patched {SCHEDULER}.Scheduler")


# ---- the main process: tag the server warmup ------------------------------------------------------


def patch_http_server(mod: Any) -> None:
    """SGLang's HTTP warmup is a real request with no id. Give it one (`ruppell-warmup-<n>`),
    so the schedulers name its steps `server_warmup` instead of counting them as served load.
    Only the warmup thread's own POSTs to /generate are touched. The thread's target,
    `_wait_and_warmup`, is looked up by name when the server starts it; the function that
    posts, `_execute_server_warmup`, is bound as a default argument at import, so it is the
    thread's target that is wrapped."""
    fn = getattr(mod, "_wait_and_warmup", None)
    if fn is None or getattr(fn, "_ruppell_wrapped", False):
        if fn is None:
            _log(f"{HTTP_SERVER}._wait_and_warmup not found: the server warmup will count as engine steps")
        return
    try:
        import requests
    except Exception as e:
        log.debug("requests is not importable", exc_info=True)
        _log(f"requests not importable ({e}): the server warmup will count as engine steps")
        return
    if not getattr(requests.post, "_ruppell_wrapped", False):
        orig_post = requests.post

        def post(url, *args, **kwargs):
            body = kwargs.get("json")
            if (
                getattr(_tls, "warmup", False)
                and isinstance(body, dict)
                and "rid" not in body
                and str(url).endswith("/generate")
                and isinstance(body.get("text", body.get("input_ids")), (str, list))
            ):
                _state["warmups"] += 1
                kwargs["json"] = dict(body, rid=f"{WARMUP_RID}{os.getpid()}-{_state['warmups']}")
            return orig_post(url, *args, **kwargs)

        post._ruppell_wrapped = True
        requests.post = post

    def warmup(*args, **kwargs):
        _tls.warmup = True
        try:
            return fn(*args, **kwargs)
        finally:
            _tls.warmup = False

    warmup._ruppell_wrapped = True
    mod._wait_and_warmup = warmup


# ---- installation ---------------------------------------------------------------------------------

PATCHES = {SCHEDULER: patch_scheduler, HTTP_SERVER: patch_http_server}


def register() -> None:
    """SGLang general-plugin entry point (`sglang.srt.plugins`)."""
    if os.environ.get("RUPPELL_SGLANG") != "1" or _state["patched"]:
        return
    _state["patched"] = True
    from ruppell.adapters import torch_profiler
    from ruppell.adapters.vllm import collectives

    torch_profiler.install(_state)
    if collectives.enabled():  # each collective call beside the kernels' scope, as for vLLM
        PATCHES.update(collectives.patches(collectives.SGLANG_TARGETS))
        collectives.patch_torch_distributed()
        collectives.patch_capture_count()
    pending = False
    for name, patch in PATCHES.items():
        mod = sys.modules.get(name)
        if mod is not None:
            patch(mod)
        else:
            pending = True
    if pending:  # patched right after their import, so processes that never import them are left alone
        from ruppell.adapters.post_import import PostImport

        sys.meta_path.insert(0, PostImport(PATCHES))
