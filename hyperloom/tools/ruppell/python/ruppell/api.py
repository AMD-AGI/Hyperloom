# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The API a program or framework adapter calls.

Start the program with `python -m ruppell run --out DIR -- <command>`, which
loads the runtime into the process. Then:

    ruppell.init()
    with ruppell.scope("model.layers.0.mlp.fc1", op="linear", shape=[16, 1024]):
        ...                                   # kernels launched here carry the scope
    with ruppell.capture("decode.b16"):
        ...                                   # a graph captured here is registered under the key
    ruppell.step_begin(n); ...; ruppell.step_end(n)   # marker kernels bound step n on the GPU

Modes:
- "active": the runtime is loaded and tracing;
- "witness": RUPPELL_MODE=witness, for running the same program under an
  independent collector: markers are still launched (so the kernel sequence
  is identical), scopes and captures do nothing;
- "off": only with RUPPELL_FAIL_OPEN=1, when init finds no runtime loaded: the
  process runs untraced, every call doing nothing, and says so once on stderr
  (for a host that would rather profile without ruppell than fail).
Anything else refuses: a tracer that silently does nothing produces traces
that look complete and are empty.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional, Tuple

from ruppell import _lib, switches

MARKER_BIT = 1 << 63
# The modes (the module's own words, above, say what each is): init() returns one, and _mode holds it from then on.
ACTIVE = "active"
WITNESS = "witness"
OFF = "off"
_mode: Optional[str] = None
_lock = threading.Lock()
_ids: Dict[Tuple[str, str, str], int] = {}
_next_id = 1
# Definitions made before init() (an adapter installed at import defines its scopes while a program compiles and
# warms up, before the program calls init()): written when init() finds the runtime active, dropped in witness or
# off mode, and never written before, so a process that fails open never calls a runtime it does not have.
_pending: list = []  # (id, kind, name, attributes), each encoded
_tls = threading.local()  # the scope names open on this thread, innermost last
# _tls's attribute for those names: a thread has none before its first scope, so the attribute is asked for by name
_OPEN_NAMES_ATTR = "stack"


def _clean(s: str) -> str:
    return str(s).replace("\t", " ").replace("\n", " ")


def _require() -> str:
    if _mode is None:
        raise RuntimeError("ruppell.init() has not been called")
    return _mode


def init(schema: Optional[str] = None, out_dir: Optional[str] = None, *, detail_sample_rate: float = 0.0) -> str:
    """Check the runtime is loaded and return the mode ("active" or "witness").

    ``schema`` and ``detail_sample_rate`` are accepted for compatibility and not
    used yet; ``out_dir`` is set by `ruppell run` (RUPPELL_OUT). Refuses
    without a runtime, unless RUPPELL_FAIL_OPEN=1: then "off", said once on
    stderr.
    """
    global _mode
    del detail_sample_rate  # accepted for compatibility, not used yet
    if _mode == OFF:
        return _mode
    try:
        return _init(schema)
    except Exception as e:
        if os.environ.get("RUPPELL_FAIL_OPEN") != "1":
            raise
        _mode = OFF
        _pending.clear()
        print(f"[ruppell] RUPPELL_FAIL_OPEN=1: pid {os.getpid()} runs untraced: {e}", file=sys.stderr, flush=True)
        return _mode


def _init(schema: Optional[str]) -> str:
    global _mode
    if os.environ.get("RUPPELL_MODE") == "witness":
        _mode = WITNESS
        _pending.clear()  # nothing is recorded in witness mode
        _lib.marker()
        return _mode
    lib = _lib.tool()
    if lib is None or lib.ruppell_active() != 1:
        raise RuntimeError(
            "ruppell runtime is not loaded in this process: start it with "
            "`python -m ruppell run --out DIR -- <command>` (or set RUPPELL_MODE=witness)"
        )
    _lib.marker()
    with _lock:
        _mode = ACTIVE
        pending = list(_pending)
        _pending.clear()
    for d in pending:  # the definitions made before init(), now that the runtime records them
        lib.ruppell_define(*d)
    if schema:
        context(schema=schema)
    from ruppell import versions

    # what this process really loaded, beside the versions `ruppell run` found on disk (run.json):
    # a torch wheel's own HIP or RCCL, for one, is not the system's (docs/workarounds.md)
    context(platform_loaded=versions.loaded())
    from ruppell import cpu_ops

    cpu_ops.start()  # RUPPELL_CPU_OPS: the CPU op tree, on by default
    return _mode


def _define(kind: str, name: str, attrs: Dict[str, Any]) -> int:
    global _next_id
    blob = json.dumps(attrs, sort_keys=True, default=str)
    key = (kind, name, blob)
    with _lock:
        sid = _ids.get(key)
        if sid is None:
            sid = _next_id
            _next_id += 1
            _ids[key] = sid
            # Witness mode loads no tool: the id still exists (callers cache it for
            # push_id, which does nothing in witness mode), but nothing is recorded.
            if _mode == ACTIVE:
                _lib.tool().ruppell_define(sid, kind.encode(), _clean(name).encode(), _clean(blob).encode())
            elif _mode is None:
                # before init(): kept for it, or the id, cached by its caller, would never be defined
                _pending.append((sid, kind.encode(), _clean(name).encode(), _clean(blob).encode()))
    return sid


def scope_push(name: str, **attrs: Any) -> None:
    """Enter a scope (for hooks that cannot use a with-block)."""
    if _require() != ACTIVE:
        return
    sid = _define("scope", name, attrs)
    rc = _lib.tool().ruppell_push(sid)
    if rc != 0:
        raise RuntimeError(f"ruppell_push failed ({rc})")
    _enter(name, sid)


def _enter(name: str, sid: int) -> None:
    """Note a scope entered on this thread: its name (current_scope) and id (current_scope_id)."""
    st = getattr(_tls, _OPEN_NAMES_ATTR, None)
    if st is None:
        st = _tls.stack = []
        _tls.ids = []
    st.append(name)
    _tls.ids.append(sid)


def _leave() -> None:
    st = getattr(_tls, _OPEN_NAMES_ATTR, None)
    if st:
        st.pop()
        _tls.ids.pop()


def scope_id(name: str, **attrs: Any) -> int:
    """The id of a scope, defined once: for callers that push the same scope
    many times (hooks, eager breaks at every replay) and cache the id."""
    return _define("scope", name, attrs)


_fine_scopes = True  # False while detail sampling has kernel records off


def push_id(sid: int, name: str) -> None:
    """Enter a scope by the id scope_id() returned (the hot path: no lookup).
    With pop_id, the scopes of module hooks and eager breaks: skipped while
    detail is off (no kernel record would carry them). detail() only changes
    between steps, never inside a forward, so pushes and pops stay paired."""
    if _mode != ACTIVE or not _fine_scopes:
        return
    _lib.tool().ruppell_push(sid)
    _enter(name, sid)


def pop_id() -> None:
    """Leave a scope entered with push_id."""
    if _mode != ACTIVE or not _fine_scopes:
        return
    _lib.tool().ruppell_pop()
    _leave()


def scope_pop() -> None:
    if _require() != ACTIVE:
        return
    _lib.tool().ruppell_pop()
    _leave()


def current_scope() -> Optional[str]:
    """The innermost scope open on this thread (None outside any scope)."""
    st = getattr(_tls, _OPEN_NAMES_ATTR, None)
    return st[-1] if st else None


def current_scope_id() -> int:
    """The id of the innermost scope open on this thread (0 outside any scope)."""
    ids = getattr(_tls, "ids", None)
    return ids[-1] if ids else 0


# Collective calls. A framework adapter pushes one around each communication
# call. Its kernels, launched eagerly or into a graph being captured, carry the call, and keep
# the scope it was made from as their scope: the definition's parent. The engine reads both.


def collective_id(op: str, parent: int, **attrs: Any) -> int:
    """The id of a collective call: its operation ("all_reduce", "all_gather", ...), the scope id
    it was called from, and attributes (backend, dtype, numel, bytes, world, rank). Defined once
    per distinct set; callers on a hot path cache it."""
    return _define("collective", op, {**attrs, "parent": int(parent)})


def define_raw(kind: str, name: str, attrs_json: str) -> int:
    """A new id for a definition whose attributes the caller has already written as JSON, with no
    tab or newline in name or attributes: for a hot path that keeps its own cache (the vLLM
    adapter's collective calls), so nothing is looked up, serialized or cleaned here. Each call
    defines a new id. json.dumps and _define's lookup cost a served model's eager collective call
    host time on a call kind's first use, nearly half of them."""
    global _next_id
    with _lock:
        sid = _next_id
        _next_id += 1
        if _mode is None:
            _pending.append((sid, kind.encode(), name.encode(), attrs_json.encode()))  # before init(): as _define
    if _mode == ACTIVE:
        _lib.tool().ruppell_define(sid, kind.encode(), name.encode(), attrs_json.encode())
    return sid


def collective_push(cid: int) -> bool:
    """Enter a collective call by its id. Returns whether it was pushed: pass that to
    collective_pop. Skipped, as module scopes are, while detail sampling has records off."""
    if _mode != ACTIVE or not _fine_scopes:
        return False
    return _lib.tool().ruppell_push(cid) != -1


def collective_pop(pushed: bool) -> None:
    if pushed:
        _lib.tool().ruppell_pop()


def collective_push_kind(kind: int) -> bool:
    """Enter a collective call by its kind: a "collective" definition with no parent. The tool
    pairs it with the scope the call is made from, the innermost scope pushed on this thread, and
    pushes the pair's own id ("collective_at"), which the engine reads as both. So a kind is
    defined once per element count, not once per layer scope."""
    if _mode != ACTIVE or not _fine_scopes:
        return False
    return _lib.tool().ruppell_push_collective(kind) != -1


def collective_enter(kind: int) -> bool:
    """Enter a collective call by its kind, recorded as a range rather than pushed: the tool
    writes it to calls.bin when collective_exit closes it, and the engine gives each kernel
    launched inside it the call, keeping the scope it already has. Returns whether it was entered: pass that to
    collective_exit."""
    if _mode != ACTIVE or not _fine_scopes:
        return False
    return _lib.tool().ruppell_call_enter(kind) == 0


def collective_exit(entered: bool) -> None:
    if entered:
        _lib.tool().ruppell_call_exit()


@contextmanager
def scope(name: str, **attrs: Any) -> Iterator[None]:
    """Name the code launching kernels: a module path, and attributes such as op and shape."""
    scope_push(name, **attrs)
    try:
        yield
    finally:
        scope_pop()


@contextmanager
def capture(graph_key: str, **attrs: Any) -> Iterator[None]:
    """The next graph captured on this thread is registered under ``graph_key``.

    Also opens a scope ``capture:<graph_key>``, so work the framework does
    eagerly while setting up the capture (PyTorch initializes the graph's RNG
    state, for example) is attributed to the capture, and captured launches
    outside any module scope are attributed to the graph.
    """
    if _require() == ACTIVE:
        _lib.tool().ruppell_capture_key(_define("graph", graph_key, attrs))
    with scope(f"capture:{graph_key}", op="graph_capture", **attrs):
        yield


def _stream(stream: Any) -> int:
    if stream is not None:
        return int(getattr(stream, "cuda_stream", stream))
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        return int(torch.cuda.current_stream().cuda_stream)
    return 0


def _marker(step_id: int, kind: int, stream: Any) -> None:
    if _require() == OFF:
        return
    code = MARKER_BIT | (int(step_id) << 2) | kind
    active = _require() == ACTIVE
    if active:
        _lib.tool().ruppell_push(code)
    try:
        rc = _lib.marker().ruppell_marker_launch(_stream(stream), code)
        if rc != 0:
            raise RuntimeError(f"marker launch failed (hipError {rc})")
    finally:
        if active:
            _lib.tool().ruppell_pop()


def step_begin(step_id: int, stream: Any = None, **fields: Any) -> None:
    """Mark step ``step_id``'s start on the GPU timeline (on ``stream``, default the
    current torch stream) and record its workload fields and the CPU time the
    step began (for charging side-stream work to the step that launched it)."""
    if _require() == ACTIVE:
        if fields:
            _lib.tool().ruppell_step_fields(int(step_id), _clean(json.dumps(fields, default=str)).encode())
        _lib.tool().ruppell_step_cpu(int(step_id), 1)
    if _fine_scopes or _mode != ACTIVE:
        # no marker while detail sampling has kernel records off: nothing would
        # record it; the step's fields and CPU window are still written
        _marker(step_id, 1, stream)


def step_end(step_id: int, stream: Any = None, **fields: Any) -> None:
    """Mark step ``step_id``'s end on the GPU timeline; ``fields`` learned during
    the step (the graphs it replayed, say) are merged into its fields."""
    if _fine_scopes or _mode != ACTIVE:
        _marker(step_id, 2, stream)
    if _require() == ACTIVE:
        _lib.tool().ruppell_step_cpu(int(step_id), 2)
        if fields:
            _lib.tool().ruppell_step_fields(int(step_id), _clean(json.dumps(fields, default=str)).encode())


def detail(on: bool) -> bool:
    """Kernel dispatch records on or off (detail sampling). Returns whether the
    runtime took it (False in witness mode, or without dispatch tracing)."""
    global _fine_scopes
    if _mode != ACTIVE:
        return False
    lib = _lib.tool()
    if hasattr(lib, "ruppell_detail_on_stream"):
        # a tool that has this call: "off" first waits for the GPU to finish the sampled step
        ok = lib.ruppell_detail_on_stream(1 if on else 0, _stream(None)) == 0
    else:
        ok = lib.ruppell_detail(1 if on else 0) == 0
    if ok:
        _fine_scopes = bool(on)
        from ruppell import cpu_ops

        cpu_ops.pause(not on)  # the CPU op tree follows detail (its cost is per op)
    return ok


# Hardware counters (gray-parrot, docs/gray-parrot/README.md): off unless RUPPELL_COUNTERS is set.
# A counter step's kernels are serialized by the counting, so its times are not timing: the
# analysis leaves counter steps out of every time table.


def _rate(var: str, default: Optional[str], environ: Optional[Dict[str, str]] = None) -> Optional[Tuple[int, int]]:
    v = (os.environ if environ is None else environ).get(var, default or "")
    if v in ("", "all"):
        return None
    k, _, n = v.partition("/")
    try:
        k_, n_ = int(k), int(n)
    except ValueError:
        raise ValueError(f"{var}={v}: want K/N") from None
    if not (0 <= k_ <= n_ and n_ > 0):
        raise ValueError(f"{var}={v}: want K/N with 0 <= K <= N, N > 0")
    return k_, n_


def default_counter_steps(environ: Optional[Dict[str, str]] = None) -> str:
    """RUPPELL_COUNTER_STEPS's default: 1/100, the readings rule's start rate (counter_rule)."""
    return "1/100"


def counter_steps() -> Optional[Tuple[int, int]]:
    """RUPPELL_COUNTER_STEPS as (K, N), K of every N steps carrying counters (default:
    default_counter_steps(), the start rate under the readings rule; 0/N configures counting and
    never starts it). None when RUPPELL_COUNTERS is unset."""
    if not os.environ.get("RUPPELL_COUNTERS"):
        return None
    return _rate("RUPPELL_COUNTER_STEPS", default_counter_steps())


def counter_rule(environ: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
    """How counter steps are chosen (None without counters).

    - ``fixed``: the last K of every N step ids. It applies when RUPPELL_COUNTER_STEPS is set, and with
      RUPPELL_COUNTER_READINGS=0.
    - ``readings``: ROCm's default (docs/limitations.md, "Hardware counters"). A served Qwen3-8B's decode
      counter step took 7-9x a decode step's time on MI350X, so 1/100 cost the load 5-8 %, while
      its readings mostly repeated, and rare step kinds (prefill, mixed) were never counted.
      - **Per step kind** (the adapters' ``kind``, or one kind for a program without), until every
        group of the set has RUPPELL_COUNTER_READINGS readings (default 3): a step is counted once
        100 of its kind's own steps have passed since that kind's last counter step. So each kind is
        counted once in 100 of its steps, and a rare kind (prefill, mixed) rarely.
      - **Then:** RUPPELL_COUNTER_BACKOFF's rate (default 1/1000: once 1000 of its own steps have
        passed; 0/1 stops counting that kind).
      - **The group:** that kind's least-read group.
      - **RUPPELL_COUNTER_RARE_KINDS=1:** the gap counts every step instead, so a rare kind is counted
        at its next step until its groups have their readings. It reads prefill's counters on a short
        load, but its counted prefill steps carry first tokens: on a served Qwen3-8B, median TTFT rose
        64-119 % (MI350X, docs/limitations.md), so it is for profiling, not a load whose TTFT is read.
      - **Every rank decides the same:** the choice depends only on step ids and kinds, never on
        whether counting started."""
    env = os.environ if environ is None else environ
    if not env.get("RUPPELL_COUNTERS"):
        return None
    fixed = _rate("RUPPELL_COUNTER_STEPS", default_counter_steps(env), env)
    readings = env.get("RUPPELL_COUNTER_READINGS", "3").strip()
    if "RUPPELL_COUNTER_STEPS" in env or readings == "0":
        return {"rule": "fixed", "steps": fixed}
    try:
        k = int(readings)
    except ValueError:
        raise ValueError(f"RUPPELL_COUNTER_READINGS={readings}: want a number of readings") from None
    back = _rate("RUPPELL_COUNTER_BACKOFF", "1/1000", env)
    rare = env.get("RUPPELL_COUNTER_RARE_KINDS", "0").strip().lower() in ("1", "on", "true", "yes")
    return {"rule": "readings", "readings": k, "start": fixed, "backoff": back, "rare_kinds": rare}


# the readings rule's state: per kind, the steps seen, its last counter step (on the kind's clock: its own steps,
# or every step with RUPPELL_COUNTER_RARE_KINDS=1) and its readings per group
_creadings: Dict[str, Any] = {
    "first": None,
    "seen": {},
    "last": {},
    "reads": {},
    "decided": None,
    "pending": None,
    "noted": False,
}


def _counter_groups() -> int:
    """The number of groups counter steps rotate over (0 before the tool has built them)."""
    lib = _lib.tool() if _mode == ACTIVE else None
    return int(lib.ruppell_counter_groups()) if lib is not None else 0


def _gap(rate: Optional[Tuple[int, int]]) -> Optional[int]:
    return None if rate is None or rate[0] == 0 else max(1, rate[1] // rate[0])


def is_counter_step(step_id: int, kind: Optional[str] = None) -> bool:
    """Whether step ``step_id`` carries counters, by counter_rule(): every rank picks the same
    steps. ``kind``: the step's kind (decode, prefill, ...) when the caller knows it before the step
    starts. With detail sampling (RUPPELL_DETAIL=K/N, detail for id mod N < K), a detail step never
    carries counters: counter steps come from the steps outside the detail sample. With full detail
    every step is a detail step, and counter steps are taken out of timing instead."""
    rule = counter_rule()
    if rule is None:
        return False
    detail = switches.detail_rate(os.environ.get("RUPPELL_DETAIL"))  # the adapters' own reading of it
    if detail is not None and (int(step_id) % detail[1]) < detail[0]:
        return False
    if rule["rule"] == "fixed":
        kn = rule["steps"]
        return kn is not None and kn[0] > 0 and (int(step_id) % kn[1]) >= kn[1] - kn[0]
    st, sid = _creadings, int(step_id)
    if st["decided"] is not None and st["decided"][0] == sid:
        return st["decided"][1]  # asked again for the same step
    if not st["noted"] and _mode == ACTIVE:
        st["noted"] = True
        context(
            counter_rule={
                **rule,
                "start": "%d/%d" % rule["start"] if rule["start"] else None,
                "backoff": "%d/%d" % rule["backoff"] if rule["backoff"] else "0",
            }
        )
    if st["first"] is None:
        st["first"] = sid
    seen = st["seen"][kind] = st["seen"].get(kind, 0) + 1
    clock, base = (sid, st["first"]) if rule["rare_kinds"] else (seen, 0)
    ng = _counter_groups()
    reads = [st["reads"].get((kind, g), 0) for g in range(max(ng, 1))]
    gap = _gap(rule["start"]) if min(reads) < rule["readings"] else _gap(rule["backoff"])
    due = gap is not None and clock - st["last"].get(kind, base) >= gap
    st["decided"] = (sid, due)
    if due:
        g = min(range(len(reads)), key=lambda i: (reads[i], i))
        st["reads"][(kind, g)] = reads[g] + 1
        st["last"][kind] = clock
        st["pending"] = (sid, g if ng else None)
    return due


_counters_restore_scopes = False  # counting turned scopes on, for a step detail sampling left off


_drains: Dict[str, bool] = {}


def _drain(name: str) -> bool:
    """Whether a counter drain applies (decided once per process: the environment does not change)."""
    if name not in _drains:
        from ruppell import workarounds

        _drains[name] = workarounds.on(name)
    return _drains[name]


def _synchronize() -> None:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def counters(on: bool, group: Optional[int] = None, step: int = 0, drain: Optional[bool] = None) -> int:
    """Hardware counters on or off, around a counter step: on before its first kernel is queued,
    off after its last. Counting on turns kernel dispatch records (and scopes) on too, so the
    counted kernels keep their identity, scope and graph join; off restores detail sampling's
    choice. ``group``: the group to count, or None for the next in rotation (every rank rotates
    the same way). ``step``: the counter step's id, which its records carry (counters.bin's
    ``step``). ``drain``: wait for the device before counting starts and before it stops (None: as
    the workarounds counter_drain_start and counter_drain_stop decide; RUPPELL_COUNTER_DRAIN=0,
    stop, start or 1, docs/workarounds.md). With the profiler SDK 1.3.2 on MI350X, stopping with
    counted kernels still queued hung the GPU (every other step counted, on the HIP graph probe and
    the PyTorch graph demo; draining first did not, 1,000 starts and stops), and so did starting with
    the previous step's kernels in flight (a served Qwen3-8B's first counter step).
    Returns the group counted (on), 0 (off), or a negative code: -1 without counters (unset,
    refused at start, or not tracing), -2 the profiler did not start or stop counting, -3 a group
    out of range."""
    global _fine_scopes, _counters_restore_scopes
    if _mode != ACTIVE:
        return -1
    lib = _lib.tool()
    if on:
        if group is None and _creadings["pending"] is not None and _creadings["pending"][0] == int(step):
            group = _creadings["pending"][1]  # the group the readings rule chose for this step
        if drain if drain is not None else _drain("counter_drain_start"):
            _synchronize()
        g = lib.ruppell_counters(1, -1 if group is None else int(group), int(step))
        if g >= 0 and not _fine_scopes:
            _fine_scopes = True
            _counters_restore_scopes = True
        if g >= 0:
            # the CPU op tree records the counted kernels' ops too, their shapes for the counters table's
            # model (gray_parrot/table.py); a counter step is serialized and left out of timing anyway
            from ruppell import cpu_ops

            cpu_ops.pause(False)
        return g
    if drain if drain is not None else _drain("counter_drain_stop"):
        _synchronize()
    rc = lib.ruppell_counters(0, 0, 0)
    if rc == 0 and _counters_restore_scopes:
        _fine_scopes = False
        _counters_restore_scopes = False
    if rc == 0:
        from ruppell import cpu_ops

        cpu_ops.pause(not _fine_scopes)  # back to detail sampling's choice
    return rc


def device_rate(hz: float) -> int:
    """The device service's read rate from now on, in Hz (RUPPELL_DEVICE_COUNTERS's at start; ROCm). Returns 1 when
    set, 0 without the device service, -1 when not tracing or the runtime has no such call."""
    if _mode != ACTIVE:
        return -1
    lib = _lib.tool()
    if not hasattr(lib, "ruppell_device_rate"):  # a tool without the call
        return -1
    return int(lib.ruppell_device_rate(float(hz)))


# The device service's rate in a process that is one of several ranks (tensor or pipeline parallel), once its serving
# adapter knows it: each read can hold up one GPU while the others wait for it at the next collective. Served Qwen3-8B
# at TP2 on MI350X: 1 kHz costs 12-13% of throughput, 100 Hz 1-1.4%, 10 Hz nothing measurable; at TP1, 1 kHz is free.
# The runs' setup and loads: docs/limitations.md, "ROCm's device activity".
DEVICE_RANKS_RATE_HZ = 100.0
# set by `ruppell run` (gray_parrot.run_env) when it gave RUPPELL_DEVICE_COUNTERS its default rate: only then may an
# adapter lower it; a rate the user gave (SET@RATE) is never changed
DEVICE_RATE_DEFAULTED = "RUPPELL_DEVICE_RATE_DEFAULTED"


def lower_device_rate_for_ranks(ranks: int, environ: Optional[Dict[str, str]] = None) -> Optional[float]:
    """A serving adapter's call once it knows its process is one of ``ranks`` ranks: with more than one, and the device
    service's rate defaulted, the device service reads at DEVICE_RANKS_RATE_HZ from now on. Returns the rate set, or
    None (one rank, a rate given, no device service, or a runtime without the call)."""
    env = os.environ if environ is None else environ
    if int(ranks) <= 1 or env.get(DEVICE_RATE_DEFAULTED) != "1" or not env.get("RUPPELL_DEVICE_COUNTERS"):
        return None
    return DEVICE_RANKS_RATE_HZ if device_rate(DEVICE_RANKS_RATE_HZ) == 1 else None


def flush(complete: bool = False) -> bool:
    """Write out everything recorded so far, for a process that may be killed
    before the profiler finalizes (a server's worker at shutdown).
    Returns whether the record of every kernel launched so far is written.

    complete: the caller records nothing more (a worker shutting down). The
    device's work is waited for, and once the flush has returned the records
    are marked complete (context `records_complete`), so the analysis can
    tell this process from one killed earlier, whose last seconds are lost
    without a trace. A process killed during the flush stays unmarked, and so
    does one whose flush failed (the tool says why on stderr, and meta.json
    counts it) or waited a minute for a kernel's record that did not come
    (nothing says so but the return value): its records may not be whole."""
    ok = False
    if _require() == ACTIVE:
        if complete:
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
        ok = _lib.tool().ruppell_flush() == 0
        if complete and ok:
            # The mark after the records, then flushed itself: a definition waits in memory for the next
            # flush (every 5 s, or the exit), so a process that dies of a signal right after (a scheduler's
            # own SIGTERM) lost it
            context(records_complete=True)
            _lib.tool().ruppell_flush()
    return ok


def context(**fields: Any) -> None:
    """Record run-level fields (for example the client's phase clock)."""
    if _require() != ACTIVE:
        return
    for k, v in fields.items():
        _lib.tool().ruppell_define(
            0, b"context", _clean(k).encode(), _clean(json.dumps({"value": v}, default=str)).encode()
        )
