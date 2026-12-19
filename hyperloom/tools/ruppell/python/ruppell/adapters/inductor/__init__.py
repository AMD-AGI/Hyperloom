# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Scopes for any torch.compile program, without per-launch cost.

`install(prefix, levels)` makes, in this process, a scope at each of the levels asked for (LEVELS, coarsest
first):
- **regions:** each `record_function` region a scope (regions.py), `<prefix>.region_C28.region_C30`;
- **programs:** each call of an Inductor program a scope, `<prefix>.<the open regions>.g<k>`, `k` the
  program's index in load order. The program's `call` is wrapped as Inductor loads it
  (`PyCodeCache.load_by_key_path`); its file is untouched. Without the regions level no region is tracked, and
  the name is `<prefix>.g<k>`.
- **launch sites, after the run:** nothing is pushed per launch. Each program's launch sites, read from its
  source (program.parse), are written once as a definition (kind "program": per site, in launch order, the
  kernel it launches, its source FX nodes and ATen ops), and the program-call scope names it (`table`).
  join.py then gives each kernel recorded under a program-call scope its site, so the join needs the programs
  level.

**Choosing levels:** `levels` in install, else RUPPELL_INDUCTOR: unset, empty, `1` or `all` for every level;
`0`, `off` or `none` for none (where a caller installs the adapter by default); or a comma list,
`regions` or `programs`. A name not in LEVELS is an error, never ignored. A new level is a name in LEVELS and
its installer in _INSTALL; summary() says which levels this process has.

**What each costs** (two torch.compile'd models on MI350X, no CUDA graphs, against steps-only ruppell): regions
within 0.3% on both; program calls +2.5% on one when its host runs slow, nearly all on the Triton launches of its
first program (cause not found), and nothing on the other.

This is the `join` route, where vLLM's adapter (`push`, adapters/vllm/compiled.py) enters a scope at every
site: without CUDA graphs a push per launch costs about 7.6% of such a model's forward, a scope per region and
per program call about 20 pushes per forward. Provenance tracking is left off, so traced and untraced runs share
Inductor's cache.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Callable, Dict, Iterable, List, Tuple, Union

from ruppell import api
from ruppell.adapters.inductor import program, regions

log = logging.getLogger(__name__)

LEVELS: Tuple[str, ...] = ("regions", "programs")
ENV = "RUPPELL_INDUCTOR"

_lock = threading.Lock()
_tables: List[int] = []  # program index -> its site table's definition id
_sites: List[int] = []  # program index -> its number of sites
_call_ids: Dict[Tuple[Tuple[str, ...], int], int] = {}
_state: Dict[str, Any] = {"levels": [], "programs": 0, "sites": 0, "skipped": 0}


def parse_levels(spec: Union[None, str, Iterable[str]] = None) -> Tuple[str, ...]:
    """The levels `spec` names, in LEVELS' order; `spec` None reads RUPPELL_INDUCTOR. ValueError for a name
    LEVELS does not have."""
    if spec is None:
        spec = os.environ.get(ENV)
    if spec is None or isinstance(spec, str):
        s = (spec or "").strip().lower()
        if s in ("", "1", "all"):
            return LEVELS
        if s in ("0", "off", "none"):
            return ()
        names = [x.strip() for x in s.split(",") if x.strip()]
    else:
        names = [str(x).strip().lower() for x in spec]
    bad = [x for x in names if x not in LEVELS]
    if bad:
        raise ValueError(f"{ENV}: no level {', '.join(bad)}; the levels are {', '.join(LEVELS)} (or all, or 0)")
    return tuple(x for x in LEVELS if x in names)


def enabled() -> bool:
    """RUPPELL_INDUCTOR asks for at least one level."""
    return bool(parse_levels())


def table(sites: List[program.Site]) -> List[list]:
    """a program's site table as written: [kernel, source nodes, ATen ops] per site, in launch order"""
    return [[s.kernel, s.sources, s.aten] for s in sites]


def _call_scope(prog: int) -> Tuple[int, str]:
    names = regions.chain()
    name = regions.scope_name(names, f"g{prog}")
    sid = _call_ids.get((names, prog))
    if sid is None:
        sid = _call_ids[(names, prog)] = api.scope_id(
            name, kind="program_call", program=prog, table=_tables[prog], sites=_sites[prog]
        )
    return sid, name


def _wrap_call(fn: Any, prog: int) -> Any:
    def call(*args: Any, **kwargs: Any) -> Any:
        sid, name = _call_scope(prog)
        api.push_id(sid, name)
        try:
            return fn(*args, **kwargs)
        finally:
            api.pop_id()

    call._ruppell_program = prog
    return call


def install_program(mod: Any) -> bool:
    """A loaded program: its site table written, its call wrapped (once per module object)."""
    if getattr(mod, "_ruppell_program", None) is not None or not hasattr(mod, "call"):
        return False
    source = program.read_source(mod)
    found = program.parse(source) if source else None
    if found is None:
        mod._ruppell_program = -1
        _state["skipped"] += 1
        return False
    owner, sites = found
    with _lock:
        prog = len(_tables)
        _tables.append(
            api._define(
                "program",
                f"g{prog}",
                {"program": prog, "file": os.path.basename(getattr(mod, "__file__", "") or ""), "sites": table(sites)},
            )
        )
        _sites.append(len(sites))
        _state["programs"] += 1
        _state["sites"] += len(sites)
    if owner == "Runner":
        mod.Runner.call = _wrap_call(mod.Runner.call, prog)
        runner = getattr(mod, "runner", None)
        if runner is not None:
            mod.call = runner.call
    else:
        mod.call = _wrap_call(mod.call, prog)
    mod._ruppell_program = prog
    return True


def patch_codecache(mod: Any) -> bool:
    P = getattr(mod, "PyCodeCache", None)
    if P is None:
        return False
    if getattr(P.load_by_key_path, "_ruppell_join", False):
        return True
    orig = P.load_by_key_path.__func__

    def load_by_key_path(cls, *args, **kwargs):
        m = orig(cls, *args, **kwargs)
        try:
            install_program(m)
        except Exception as e:  # never break a compile over attribution
            log.debug("a compiled program was left as it is", exc_info=True)
            program._log(f"program {getattr(m, '__file__', '?')} left as it is: {e!r}")
            m._ruppell_program = -1
        return m

    load_by_key_path._ruppell_join = True
    P.load_by_key_path = classmethod(load_by_key_path)
    return True


def _install_regions(prefix: str) -> bool:
    if regions.install(prefix):
        return True
    program._log("torch has no record_function ops to wrap: no region scopes")
    return False


def _install_programs(prefix: str) -> bool:
    import torch._inductor.codecache as codecache

    if patch_codecache(codecache):
        return True
    program._log("Inductor has no PyCodeCache: compiled graphs keep the scope around them")
    return False


# a level's installer, by its name in LEVELS: called once per process, True when the level is in place
_INSTALL: Dict[str, Callable[[str], bool]] = {"regions": _install_regions, "programs": _install_programs}


def install(prefix: str = "compiled", levels: Union[None, str, Iterable[str]] = None) -> Dict[str, Any]:
    """The levels asked for (`levels`, else RUPPELL_INDUCTOR; parse_levels) as scopes in this process, before
    anything compiles. Installing again adds levels and never takes one away. Returns summary()."""
    want = parse_levels(levels)
    regions._state["prefix"] = prefix
    for lv in want:
        if lv not in _state["levels"] and _INSTALL[lv](prefix):
            _state["levels"] = [x for x in LEVELS if x in _state["levels"] or x == lv]
    return summary()


def summary() -> Dict[str, Any]:
    return {
        "levels": list(_state["levels"]),
        "programs": _state["programs"],
        "sites": _state["sites"],
        "skipped": _state["skipped"],
        "regions": regions._state["regions"],
        "program_scopes": len(_call_ids),
        "prefix": regions._state["prefix"],
    }
