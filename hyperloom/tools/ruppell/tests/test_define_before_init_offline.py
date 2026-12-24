# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test: definitions made before ruppell.init() reach the runtime, no GPU.

    PYTHONPATH=python python3 tests/test_define_before_init_offline.py

An adapter installed at import (the Inductor adapter, as a benchmark harness installs it) defines its scopes while
the program compiles and warms up, and the program calls init() only before its timed loop. Those ids are cached by
the adapter and pushed later, so each must be defined. Checks, with a stand-in runtime that fails if called before
init():
- before init(), _define, scope_id and define_raw call no runtime, and keep each definition;
- init() writes every one of them, with its id, before anything else defines;
- a definition after init() goes straight to the runtime;
- witness mode and RUPPELL_FAIL_OPEN's off mode drop them and write nothing;
- through the Inductor adapter: a program loaded and a region entered before init() have their definitions written
  at init().
"""

import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
os.environ["RUPPELL_CPU_OPS"] = "0"  # init() starts no CPU op tree here

from ruppell import _lib, api

PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


class Tool:
    """The runtime's functions init() and the definitions use; any other call is recorded and returns 0."""

    def __init__(self):
        self.defines, self.calls = [], []

    def ruppell_active(self):
        return 1

    def ruppell_define(self, sid, kind, name, attrs):
        self.defines.append((sid, kind.decode(), name.decode()))
        return 0

    def __getattr__(self, name):
        def f(*a):
            self.calls.append(name)
            return 0

        return f


def fresh(tool):
    """api's state as in a new process, with `tool` returned only once init() has run."""
    api._mode = None
    api._ids.clear()
    if hasattr(api, "_pending"):
        api._pending.clear()

    def get():
        if api._mode is None and not getattr(get, "in_init", False):
            raise AssertionError("the runtime was called before init()")
        return tool

    _lib.tool = get
    return get


def init_with(get):
    get.in_init = True
    try:
        return api.init()
    finally:
        get.in_init = False


def main():
    real_tool, real_marker = _lib.tool, _lib.marker
    _lib.marker = lambda: None
    try:
        # before init(): nothing reaches the runtime, everything is kept
        t = Tool()
        get = fresh(t)
        a = api.scope_id("app.region_C28", kind="region", region="region_C28")
        b = api._define("program", "g0", {"program": 0, "sites": []})
        c = api.define_raw("collective", "allreduce", "{}")
        check(t.defines == [], "before init(): no runtime call")
        check(
            api.scope_id("app.region_C28", kind="region", region="region_C28") == a,
            "the same scope again: its id, not a second definition",
        )
        mode = init_with(get)
        check(
            mode == "active" and [d[0] for d in t.defines][:3] == [a, b, c],
            f"init(): the three written, with their ids ({t.defines})",
        )
        d = api._define("scope", "after", {})
        check(t.defines[-1][0] == d, "after init(): written at once")

        # witness mode: dropped, nothing written
        t = Tool()
        fresh(t)
        api.scope_id("x", kind="region")
        os.environ["RUPPELL_MODE"] = "witness"
        try:
            check(
                api.init() == "witness" and t.defines == [] and not getattr(api, "_pending", []),
                "witness: none written, none kept",
            )
        finally:
            del os.environ["RUPPELL_MODE"]

        # fail open: no runtime, so off; dropped
        fresh(Tool())
        api.scope_id("y", kind="region")
        _lib.tool = lambda: None
        os.environ["RUPPELL_FAIL_OPEN"] = "1"
        try:
            check(api.init() == "off" and not getattr(api, "_pending", []), "fail open: off, none kept")
        finally:
            del os.environ["RUPPELL_FAIL_OPEN"]

        # through the Inductor adapter: a program loaded and a region entered before init()
        t = Tool()
        get = fresh(t)
        from ruppell.adapters import inductor
        from ruppell.adapters.inductor import regions

        mod = types.ModuleType("compiled_prog")
        mod.__file__ = "cprog.py"
        mod.call = lambda args: None
        real_read, real_parse = inductor.program.read_source, inductor.program.parse
        inductor.program.read_source = lambda m: "src"
        inductor.program.parse = lambda src: ("module", [])
        try:
            installed = inductor.install_program(mod)
        finally:
            inductor.program.read_source, inductor.program.parse = real_read, real_parse
        sid = api.scope_id(regions.scope_name(("region_C28",)), kind="region", region="region_C28")
        check(installed and t.defines == [], "the adapter before init(): no runtime call")
        init_with(get)
        kinds = sorted(k for _, k, _ in t.defines if k != "context")  # init() defines its own context too
        check(
            kinds == ["program", "scope"] and sid in [x[0] for x in t.defines],
            f"the adapter's definitions written at init() ({t.defines})",
        )
    finally:
        _lib.tool, _lib.marker = real_tool, real_marker
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
