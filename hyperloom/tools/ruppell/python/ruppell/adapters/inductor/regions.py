# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`record_function` regions as scopes.

A program names its own regions with `torch.profiler.record_function`, or by calling the ops behind it
(`torch.ops.profiler._record_function_enter_new` and `_record_function_exit`), as some models' graphs do.
Under torch.compile every such call breaks the graph (the enter returns a ScriptObject Dynamo cannot hold),
so the regions run eagerly, between the compiled graphs, and a wrapper on the two ops sees each
one at run time. The enter pushes a scope named by the open regions (`<prefix>.region_C28.region_C30`), the
exit pops it.

The wrappers are hidden from Dynamo (`torch._dynamo.disable`): the graph still breaks at the same call, so the
compiled graphs, and Inductor's cache key, are those of an untraced run. A region's scope stays below the
scopes outside it; a scope pushed inside a region (a compiled graph's, adapters/inductor/__init__.py) reads
the open regions through `chain()`.

Two things older torch releases do through the same ops (seen on 2.9; neither on 2.13 and later):
- **The compiler opens regions of its own with them:** Dynamo around its compilation steps (`dynamo_timed`:
  regions named `... (dynamo_timed)`), and Inductor around every call of a compiled graph (`## Call
  CompiledFxGraph <key> ##`). They are the compiler's, not the program's, and get no scope: a compiled graph's
  call has its own scope (`g<N>`, the programs level), with the same name on every torch release.
- **The Python dispatcher calls them while Inductor compiles.** It looks the op up by name in `torch.ops`, finds
  the wrapper, and asks it for what an overload has (`_dispatch_cache`, `_get_dispatch`). So each wrapped overload
  carries those of the overload it wraps; without them Inductor fails with "'function' object has no attribute
  '_dispatch_cache'".
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Tuple

from ruppell import api

log = logging.getLogger(__name__)

_tls = threading.local()
_ids: Dict[Tuple[str, ...], int] = {}
_state = {"prefix": "compiled", "installed": False, "regions": 0}


def _open() -> List[Tuple[int, str, int]]:
    """the regions open on this thread, outermost first: (the handle's id, the region's name, its scope id)"""
    s = getattr(_tls, "open", None)
    if s is None:
        s = _tls.open = []
    return s


def chain() -> Tuple[str, ...]:
    """the names of the regions open on this thread, outermost first"""
    return tuple(r[1] for r in _open())


def scope_name(names: Tuple[str, ...], leaf: str = "") -> str:
    return ".".join((_state["prefix"],) + names + ((leaf,) if leaf else ()))


def _scope(names: Tuple[str, ...]) -> int:
    sid = _ids.get(names)
    if sid is None:
        sid = _ids[names] = api.scope_id(scope_name(names), kind="region", region=names[-1])
        _state["regions"] += 1
    return sid


#: the compiler's own regions, not the program's: Dynamo's around its compilation steps (by the name's end),
#: Inductor's around each call of a compiled graph (by its start)
COMPILER_REGION_ENDS = " (dynamo_timed)"
COMPILER_REGION_STARTS = "## Call CompiledFxGraph "


def compiler_region(name: str) -> bool:
    return name.endswith(COMPILER_REGION_ENDS) or name.startswith(COMPILER_REGION_STARTS)


#: what the Python dispatcher reads from an overload it found by name in torch.ops
DISPATCHER_READS = ("_dispatch_cache", "_get_dispatch")


def enter(name: Any, handle: Any) -> None:
    """a region opens: its scope, below the regions already open. The compiler's own regions get none."""
    if compiler_region(str(name)):
        return
    names = chain() + (str(name),)
    sid = _scope(names)
    _open().append((id(handle), names[-1], sid))
    api.push_id(sid, scope_name(names))


def leave(handle: Any) -> None:
    """a region closes: its scope, and any region opened inside it and left open, pop"""
    s = _open()
    key = id(handle)
    for i in range(len(s) - 1, -1, -1):
        if s[i][0] == key:
            while len(s) > i:
                s.pop()
                api.pop_id()
            return


class _Op:
    """an OpOverloadPacket of torch.ops.profiler with its call and its overloads (`default`, `_RecordFunction`)
    wrapped, as plain attributes, so Dynamo reads a function it must not trace; everything else is the
    packet's"""

    def __init__(self, packet: Any, wrap: Any):
        self._packet = packet
        self._call = wrap(packet)
        for overload in ("default", "_RecordFunction"):
            target = getattr(packet, overload, None)
            if target is not None:
                wrapped = wrap(target)
                for attr in DISPATCHER_READS:  # the Python dispatcher finds this function where it expects an overload
                    try:
                        setattr(wrapped, attr, getattr(target, attr))
                    except Exception:  # a torch whose overloads have no such attribute
                        log.debug("an attribute of the op was not copied to its wrapper", exc_info=True)
                setattr(self, overload, wrapped)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._packet, attr)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._call(*args, **kwargs)


def _hidden(fn: Any) -> Any:
    """fn, which Dynamo neither traces nor follows into: the graph breaks at its call, as at the op's"""
    try:
        import torch._dynamo

        return torch._dynamo.disable(fn)
    except Exception:  # an older torch: Dynamo breaks the graph at the op anyway
        log.debug("Dynamo's disable is not there", exc_info=True)
        return fn


def install(prefix: str = "compiled") -> bool:
    """Wrap torch.ops.profiler's region ops in this process (once). False when torch has no such ops."""
    _state["prefix"] = prefix
    if _state["installed"]:
        return True
    try:
        import torch

        ns = torch.ops.profiler
        enter_op, exit_op = ns._record_function_enter_new, ns._record_function_exit
    except Exception:
        log.debug("the profiler's record functions are not there", exc_info=True)
        return False

    def wrap_enter(target: Any) -> Any:
        def entered(name: Any, *args: Any, **kwargs: Any) -> Any:
            handle = target(name, *args, **kwargs)
            try:
                enter(name, handle)
            except Exception:  # never break the program over a scope
                log.debug("a scope was not entered", exc_info=True)
            return handle

        return _hidden(entered)

    def wrap_exit(target: Any) -> Any:
        def exited(handle: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                leave(handle)
            except Exception:
                log.debug("a scope was not left", exc_info=True)
            return target(handle, *args, **kwargs)

        return _hidden(exited)

    setattr(ns, "_record_function_enter_new", _Op(enter_op, wrap_enter))
    setattr(ns, "_record_function_exit", _Op(exit_op, wrap_exit))
    _state["installed"] = True
    return True
