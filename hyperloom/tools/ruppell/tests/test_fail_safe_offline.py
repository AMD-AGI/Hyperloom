# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of failing safe inside a host, no GPU.

    PYTHONPATH=python python3 tests/test_fail_safe_offline.py

A host decides whether to trace at all.
Checks that:
- versions.supported reads the platform table: ROCm 7.0.2 to 7.2.4 and 10.0.0 and 10.1.0 yes, 6.4, 7.3, 9.0 and 10.2 no,
  an unknown version unknown;
- `ruppell env` and `ruppell workarounds --json` print it, and run.json records it;
- on a version ruppell has not been run on, the launch always says so; with no terminal it refuses in one
  line that names --allow-untested and RUPPELL_ALLOW_UNTESTED=1, with exit status 2, and writes nothing;
  with either it launches and run.json says who confirmed; with RUPPELL_FAIL_OPEN=1 the command gets no runtime; on a terminal it asks, and goes on at
  yes and stops at anything else; witness mode, which loads no tool, is not asked;
- ruppell.init without a runtime refuses by default, and with RUPPELL_FAIL_OPEN=1 returns "off", says so
  once on stderr, and every call then does nothing: with no tool path and with a tool that fails to load.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.abspath(os.path.join(HERE, "..", "python"))
sys.path.insert(0, PYTHON_DIR)
sys.path.insert(0, HERE)

from ruppell import versions
from test_tool_contract_offline import standin_build
from test_workarounds_offline import fake_rocm

PASSED, FAILED = [], []

#: Every call an adapter makes, after init: none may raise in mode "off".
CALLS = """
import ruppell, sys
from ruppell import api
mode = ruppell.init(schema="serving")
again = ruppell.init(schema="serving")
with ruppell.scope("model.layers.0", op="linear"):
    pass
ruppell.scope_push("x"); ruppell.scope_pop()
sid = api.scope_id("y"); api.push_id(sid, "y"); api.pop_id()
cid = api.collective_id("all_reduce", 0); api.collective_pop(api.collective_push(cid))
api.define_raw("collective", "all_reduce", "{}")
with ruppell.capture("decode.b16", batch=16):
    pass
ruppell.step_begin(1, phase="decode"); ruppell.step_end(1)
print("detail", ruppell.detail(True), "counters", ruppell.counters(True))
ruppell.context(note=1); ruppell.flush(complete=True)
print("mode", mode, again)
"""


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def py(code, env):
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)


def main():
    rocm = lambda v: {"rocm": {"version": v}}  # noqa: E731
    check(versions.supported(rocm("7.2.4"), "rocm")["supported"] is True, "ROCm 7.2.4: run on")
    check(versions.supported(rocm("7.0.2"), "rocm")["supported"] is True, "ROCm 7.0.2: run on")
    check(versions.supported(rocm("7.2.2"), "rocm")["supported"] is True, "ROCm 7.2.2, inside the range: run on")
    check(versions.supported(rocm("6.4.1"), "rocm")["supported"] is False, "ROCm 6.4.1: not run on")
    check(versions.supported(rocm("7.3.0"), "rocm")["supported"] is False, "ROCm 7.3.0: not run on")
    check(versions.supported(rocm("10.0.0"), "rocm")["supported"] is True, "ROCm 10.0.0: run on")
    check(versions.supported(rocm("10.1.0"), "rocm")["supported"] is True, "ROCm 10.1.0: run on")
    check(versions.supported(rocm("9.0.0"), "rocm")["supported"] is False, "ROCm 9.0.0, between the ranges: not run on")
    check(
        versions.supported(rocm("10.0.1"), "rocm")["supported"] is False
        and versions.supported(rocm("10.2.0"), "rocm")["supported"] is False,
        "ROCm 10.0.1 and 10.2.0: not run on",
    )
    check(versions.span(versions.RUN_ON["rocm"]) == "7.0.2 to 7.2.4, 10.0.0, 10.1.0", "the ranges in words")
    check(versions.supported(rocm(None), "rocm")["supported"] is None, "an unknown ROCm: unknown")

    base = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("RUPPELL_", "ROCP_", "DEBUG_CLR_")) and k not in ("PYTHONPATH", "LD_PRELOAD")
    }
    base["PYTHONPATH"] = PYTHON_DIR
    with tempfile.TemporaryDirectory() as tmp:
        build = os.path.join(tmp, "build")
        standin_build(build)
        for v, want in (("7.2.4-1", True), ("7.3.1-5", False)):
            root = os.path.join(tmp, f"rocm-{v}")
            fake_rocm(root, rocm=v)
            env = {**base, "ROCM_PATH": root, "RUPPELL_BUILD": build}
            out = os.path.join(tmp, f"env-{v}")
            # a version not run on is launched only when somebody confirms: here, the flag
            p = subprocess.run(
                [sys.executable, "-m", "ruppell", "env", "--allow-untested", "--out", out],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                stdin=subprocess.DEVNULL,
            )
            said = "is not a version ruppell has been run on (7.0.2 to 7.2.4, 10.0.0, 10.1.0)"
            check(
                (said in p.stderr) is (not want),
                f"ROCm {v}: {'nothing said' if want else 'said, with the versions run on'}",
            )
            got = json.loads(p.stdout)["supported"] if p.returncode == 0 else {}
            check(
                got.get("supported") is want and got.get("version") == v.split("-")[0],
                f"ruppell env on ROCm {v}: supported {want}",
            )
            check(json.loads(Path(out, "run.json").read_text())["supported"] == got, f"run.json records it ({v})")
            p = subprocess.run(
                [sys.executable, "-m", "ruppell", "workarounds", "--json"],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            check(
                p.returncode == 0 and json.loads(p.stdout)["supported"]["supported"] is want,
                f"ruppell workarounds --json on ROCm {v}: supported {want}",
            )

        # ---- a version not run on, and who confirms ----------------------------------------------------------
        env = {**base, "ROCM_PATH": os.path.join(tmp, "rocm-7.3.1-5"), "RUPPELL_BUILD": build}

        def run(*args, **e):
            return subprocess.run(
                [sys.executable, "-m", "ruppell", *args],
                env={**env, **e},
                capture_output=True,
                text=True,
                timeout=120,
                stdin=subprocess.DEVNULL,
            )

        record = json.loads(Path(tmp, "env-7.3.1-5", "run.json").read_text())
        check(
            record.get("untested") == {"version": "7.3.1", "confirmed": "--allow-untested"}
            and record["mode"] == "active",
            f"with --allow-untested, run.json says who confirmed ({record.get('untested')})",
        )
        check(
            "untested" not in json.loads(Path(tmp, "env-7.2.4-1", "run.json").read_text()),
            "and nothing on a version run on",
        )
        for cmd in ("env", "run"):
            out = os.path.join(tmp, f"refused-{cmd}")
            p = run(cmd, "--out", out, "--", sys.executable, "-c", "print('ran')")
            lines = [ln for ln in p.stderr.splitlines() if ln.strip() and "cannot tell whether" not in ln]
            check(
                p.returncode == 2
                and len(lines) == 1
                and lines[0].startswith(f"ruppell {cmd}: rocm 7.3.1 is not a version")
                and "no terminal to confirm on" in lines[0]
                and "--allow-untested" in lines[0]
                and "RUPPELL_ALLOW_UNTESTED=1" in lines[0]
                and "ran" not in p.stdout,
                f"`ruppell {cmd}` with no terminal refuses, exit 2, in one line that names the flag and the switch "
                f"({p.stderr.strip()[-200:]})",
            )
            check(not os.path.exists(os.path.join(out, "run.json")), f"and writes no run.json ({cmd})")
        out = os.path.join(tmp, "open")
        p = run("env", "--out", out, RUPPELL_FAIL_OPEN="1")
        res = json.loads(p.stdout) if p.returncode == 0 else {}
        record = json.loads(Path(out, "run.json").read_text()) if p.returncode == 0 else {}
        check(
            p.returncode == 0
            and "RUPPELL_FAIL_OPEN=1: the command runs untraced" in p.stderr
            and not any(k in res.get("set", {}) for k in ("RUPPELL_TOOL_LIB", "ROCP_TOOL_LIBRARIES"))
            and record.get("mode") == "off"
            and "7.3.1" in (record.get("untraced") or ""),
            f"RUPPELL_FAIL_OPEN=1 with no terminal: the command gets no runtime, and run.json says why ({p.stderr.strip()[-160:]})",
        )
        for value in ("1", "true"):
            out = os.path.join(tmp, f"switch-{value}")
            p = run("env", "--out", out, RUPPELL_ALLOW_UNTESTED=value)
            record = json.loads(Path(out, "run.json").read_text()) if p.returncode == 0 else {}
            check(
                p.returncode == 0
                and "tracing (RUPPELL_ALLOW_UNTESTED=1)" in p.stderr
                and record.get("untested") == {"version": "7.3.1", "confirmed": "RUPPELL_ALLOW_UNTESTED=1"},
                f"RUPPELL_ALLOW_UNTESTED={value}: it launches, and run.json says the switch confirmed",
            )
        p = run("env", "--witness", "--out", os.path.join(tmp, "witness"))
        check(p.returncode == 0 and "has been run on" not in p.stderr, "witness mode is not asked")
        if os.name == "posix":
            for answer, goes in (("y\n", True), ("yes\n", True), ("\n", False), ("n\n", False)):
                out = os.path.join(tmp, f"asked-{answer.strip() or 'empty'}")
                rc, said = on_terminal(["env", "--out", out], env, answer)
                record = (
                    json.loads(Path(out, "run.json").read_text())
                    if os.path.exists(os.path.join(out, "run.json"))
                    else {}
                )
                check(
                    "Trace anyway? [y/N]" in said and "is not a version ruppell has been run on" in said,
                    f"on a terminal the launch says so and asks ({answer!r})",
                )
                if goes:
                    check(
                        rc == 0 and record.get("untested") == {"version": "7.3.1", "confirmed": "at the terminal"},
                        f"an answer of {answer!r}: it launches, and run.json says it was confirmed at the terminal",
                    )
                else:
                    check(
                        rc == 2 and not record and "not confirmed; nothing was started" in said,
                        f"an answer of {answer!r}: nothing is started",
                    )

        p = py(CALLS, base)
        check(p.returncode != 0 and "runtime is not loaded" in p.stderr, "without a runtime, init refuses by default")
        for label, extra in (
            ("no tool path", {}),
            ("a tool that fails to load", {"RUPPELL_TOOL_LIB": os.path.join(tmp, "no-such-tool.so")}),
        ):
            p = py(CALLS, {**base, **extra, "RUPPELL_FAIL_OPEN": "1"})
            # counters() is -1 outside active mode ("not tracing"), as in witness mode
            check(
                p.returncode == 0 and "mode off off" in p.stdout and "detail False counters -1" in p.stdout,
                f"RUPPELL_FAIL_OPEN=1, {label}: init returns off, and every call does nothing "
                f"({(p.stdout + p.stderr).strip()[-200:]})",
            )
            check(p.stderr.count("runs untraced") == 1, f"RUPPELL_FAIL_OPEN=1, {label}: said once on stderr")
    calls = flush_order()
    check(
        calls == ["flush", "define context records_complete", "flush"],
        f"flush(complete=True): the records, then the mark, then the mark flushed ({calls})",
    )
    calls = flush_failed()
    check(calls == ["flush"], f"flush(complete=True) with a flush that failed: no mark ({calls})")
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


def on_terminal(args, env, answer):
    """`ruppell ARGS` with a terminal for its input and its messages, and ``answer`` typed on it. Returns the
    exit status and what the terminal showed."""
    import pty

    master, slave = pty.openpty()
    p = subprocess.Popen(
        [sys.executable, "-m", "ruppell", *args], env=env, stdin=slave, stderr=slave, stdout=subprocess.DEVNULL
    )
    os.close(slave)
    os.write(master, answer.encode())
    shown = b""
    while True:
        try:
            chunk = os.read(master, 4096)
        except OSError:  # the program closed the terminal
            break
        if not chunk:
            break
        shown += chunk
    os.close(master)
    return p.wait(timeout=120), shown.decode(errors="replace")


def flush_order():
    """ruppell.flush(complete=True), with the tool stood in for: the records flushed, the mark defined, and the
    mark flushed too, so a process that dies of a signal right after keeps it."""
    from ruppell import _lib, api

    calls = []

    class Tool:
        def ruppell_flush(self):
            calls.append("flush")
            return 0

        def ruppell_define(self, sid, kind, name, attrs):
            calls.append(f"define {kind.decode()} {name.decode()}")
            return 0

    real, real_mode = _lib.tool, api._mode
    _lib.tool, api._mode = (lambda: Tool()), "active"
    try:
        api.flush(complete=True)
    finally:
        _lib.tool, api._mode = real, real_mode
    return calls


def flush_failed():
    """ruppell.flush(complete=True) when the tool's flush fails (a record file that cannot be written, a
    buffer the SDK cannot flush): the records are not marked complete."""
    from ruppell import _lib, api

    calls = []

    class Tool:
        def ruppell_flush(self):
            calls.append("flush")
            return -2

        def ruppell_define(self, sid, kind, name, attrs):
            calls.append(f"define {kind.decode()} {name.decode()}")
            return 0

    real, real_mode = _lib.tool, api._mode
    _lib.tool, api._mode = (lambda: Tool()), "active"
    try:
        api.flush(complete=True)
    finally:
        _lib.tool, api._mode = real, real_mode
    return calls


if __name__ == "__main__":
    sys.exit(main())
