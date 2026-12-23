# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the contract between the tool library and the Python package, no GPU.

    PYTHONPATH=python python3 tests/test_tool_contract_offline.py

A tool library says what it is (runtime/src/build_info.h): the number of its C API, the version and the
commit it was built from. A package and a library of different builds refuse each other. Checks that:
- the header's number is `_lib.ABI`, and both tools define the functions that say it;
- `_lib.built` reads the mark from a file without loading it, and `_lib.another_build` says why a library is
  not this package's: no mark, another number, another commit; nothing when a commit is unknown;
- `ruppell env` and `ruppell run`, on a stand-in build beside a tree with a commit of its own: the same build
  launches and run.json records it; another commit, another number and no mark are each refused in one line,
  before anything is written; a library with no commit launches with a line that says only the number was
  checked; witness mode, which loads no tool, checks nothing;
- with RUPPELL_FAIL_OPEN=1 another build's library is not refused: the command runs without the runtime, the
  line says so, and run.json says why;
- `_lib.tool()` refuses a loaded library with another number or with none (a stand-in compiled here, when
  there is a C compiler), and `ruppell.init()` then fails open to "off" when asked.

`standin_build` is for the other offline tests: a build directory `ruppell run` accepts. `standin_env` is the
environment of a command that finds it, with a fake ROCm beside it.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
PYTHON_DIR = os.path.join(REPO, "python")
sys.path.insert(0, PYTHON_DIR)
sys.path.insert(0, HERE)

from ruppell import _lib

PASSED, FAILED = [], []
COMMIT_A, COMMIT_B = "a" * 40, "b" * 40


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def mark(abi=_lib.ABI, version="0.0.0", commit=None) -> bytes:
    """A tool library's build mark, as the compiler lays it in the library's data."""
    return b"@(#)ruppell-tool " + f"abi={abi} version={version} commit={commit or 'unknown'}".encode() + b"\0"


def standin_build(build: str, abi=_lib.ABI, commit=None, platform="rocm", marked=True) -> str:
    """A build directory with stand-ins for the libraries: files `ruppell run` and `ruppell env` accept, which
    nothing can load. The tool's carries a build mark (``marked=False``: none, as a library built before the
    mark). Returns ``build``."""
    os.makedirs(build, exist_ok=True)
    with open(os.path.join(build, "libruppell_tool.so"), "wb") as f:
        f.write(b"\x7fELF stand-in\0" + (mark(abi, commit=commit) if marked else b"") + b"\0tail")
    open(os.path.join(build, "libruppell_marker.so"), "w").close()
    with open(os.path.join(build, "PLATFORM"), "w") as f:
        f.write(platform + "\n")
    return build


def standin_env(tmp: str) -> dict:
    """A fake ROCm 7.2.4 and a stand-in build below ``tmp``, and the environment of a `ruppell` command that
    finds them: this process's without what the tool, the profiler SDK or a loader would read, PYTHONPATH on
    this tree's package, and ROCM_PATH and RUPPELL_BUILD on the two folders."""
    from test_workarounds_offline import fake_rocm

    rocm, build = os.path.join(tmp, "rocm"), os.path.join(tmp, "build")
    fake_rocm(rocm, rocm="7.2.4-1")
    standin_build(build)
    base = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("RUPPELL_", "ROCP_", "DEBUG_CLR_")) and k not in ("PYTHONPATH", "LD_PRELOAD")
    }
    base.update(PYTHONPATH=PYTHON_DIR, ROCM_PATH=rocm, RUPPELL_BUILD=build)
    return base


def tree(tmp: str, commit) -> str:
    """A tree whose package is this one and whose commit is ``commit`` (None: unknown): `python` is a link
    to this tree's, and `.commit` is the file `git archive` fills in. Returns its python directory."""
    root = os.path.join(tmp, f"tree-{(commit or 'none')[:4]}")
    os.makedirs(root)
    os.symlink(PYTHON_DIR, os.path.join(root, "python"))
    if commit:
        with open(os.path.join(root, ".commit"), "w") as f:
            f.write(commit + "\n")
    return os.path.join(root, "python")


def ruppell(args, env):
    return subprocess.run(
        [sys.executable, "-m", "ruppell", *args], env=env, capture_output=True, text=True, timeout=120
    )


#: A stand-in tool library that loads: every function `_lib.tool()` binds, each doing nothing.
STANDIN_C = """
#include <stdint.h>
#ifdef ABI
int ruppell_abi(void) { return ABI; }
const char* ruppell_build(void) { return "@(#)ruppell-tool abi=0 version=0.0.0 commit=unknown"; }
#endif
int ruppell_active(void) { return 1; }
int ruppell_push(uint64_t v) { return 0; }
int ruppell_pop(void) { return 0; }
int ruppell_define(uint64_t id, const char* k, const char* n, const char* a) { return 0; }
int ruppell_capture_key(uint64_t k) { return 0; }
int ruppell_step_fields(uint64_t s, const char* j) { return 0; }
int ruppell_step_cpu(uint64_t s, uint64_t k) { return 0; }
int ruppell_flush(void) { return 0; }
int ruppell_detail(int on) { return 0; }
int ruppell_counters(int on, int group, uint64_t step) { return -1; }
int ruppell_counter_groups(void) { return 0; }
int ruppell_push_collective(uint64_t kind) { return 0; }
int ruppell_call_enter(uint64_t kind) { return 0; }
int ruppell_call_exit(void) { return 0; }
"""

LOAD = "from ruppell import _lib; print('loaded', _lib.tool().ruppell_abi())"
INIT = "import ruppell; print('mode', ruppell.init())"


def main():
    # ---- the number, in the header and in the package --------------------------------------------------------
    header = Path(REPO, "runtime", "src", "build_info.h").read_text()
    m = re.search(r"#define\s+RUPPELL_TOOL_ABI\s+(\d+)", header)
    check(
        m is not None and int(m.group(1)) == _lib.ABI,
        f"build_info.h's RUPPELL_TOOL_ABI is _lib.ABI ({m.group(1) if m else None}, {_lib.ABI})",
    )
    for name in ("tool.cpp",):
        src = Path(REPO, "runtime", "src", name).read_text()
        check(
            re.search(r'#define RUPPELL_TOOL_INFO_IMPL\b[^\n]*\n#include "build_info.h"', src) is not None,
            f"{name} defines the functions that say what the library is",
        )

    # ---- the mark, read from a file ------------------------------------------------------------------------
    check(
        _lib.parse_mark("abi=3 version=0.15.0 commit=" + COMMIT_A)
        == {"abi": 3, "version": "0.15.0", "commit": COMMIT_A},
        "parse_mark: the number, the version and the commit",
    )
    check(
        _lib.parse_mark("abi=1 version=unknown commit=unknown") == {"abi": 1, "version": None, "commit": None},
        "parse_mark: what the build did not know is None",
    )
    with tempfile.TemporaryDirectory() as tmp:
        build = standin_build(os.path.join(tmp, "b"), commit=COMMIT_A)
        found = _lib.built(os.path.join(build, "libruppell_tool.so"))
        check(
            found == {"abi": _lib.ABI, "version": "0.0.0", "commit": COMMIT_A},
            f"built: the mark, from the file ({found})",
        )
        check(_lib.built(os.path.join(build, "libruppell_marker.so")) is None, "built: a file with no mark is None")
        check(_lib.built(os.path.join(build, "no-such.so")) is None, "built: a missing file is None")
    same = {"abi": _lib.ABI, "version": "0.0.0", "commit": COMMIT_A}
    check(
        _lib.another_build(same, COMMIT_A) is None, "another_build: the same number and commit is this package's build"
    )
    check(
        _lib.another_build(same, COMMIT_A + "+dirty") is None, "another_build: a tree with changes is still its commit"
    )
    check("carries no build mark" in (_lib.another_build(None, COMMIT_A) or ""), "another_build: no mark")
    why = _lib.another_build({**same, "abi": _lib.ABI + 1}, COMMIT_A) or ""
    check(f"number {_lib.ABI + 1}" in why and f"number {_lib.ABI}" in why, f"another_build: another number ({why})")
    why = _lib.another_build(same, COMMIT_B) or ""
    check(COMMIT_A[:12] in why and COMMIT_B[:12] in why, f"another_build: another commit, both named ({why})")
    check(
        _lib.another_build({**same, "commit": None}, COMMIT_A) is None and _lib.another_build(same, None) is None,
        "another_build: an unknown commit on either side is not a difference",
    )

    # ---- the launch ----------------------------------------------------------------------------------------
    base = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("RUPPELL_", "ROCP_", "DEBUG_CLR_")) and k not in ("PYTHONPATH", "LD_PRELOAD")
    }
    with tempfile.TemporaryDirectory() as tmp:
        py_a = tree(tmp, COMMIT_A)
        py_none = tree(tmp, None)
        builds = {
            "same": standin_build(os.path.join(tmp, "same"), commit=COMMIT_A),
            "other": standin_build(os.path.join(tmp, "other"), commit=COMMIT_B),
            "abi": standin_build(os.path.join(tmp, "abi"), abi=_lib.ABI + 1, commit=COMMIT_A),
            "unmarked": standin_build(os.path.join(tmp, "unmarked"), marked=False),
            "nocommit": standin_build(os.path.join(tmp, "nocommit")),
        }

        def env_of(build, python=py_a, **extra):
            return {
                **base,
                "PYTHONPATH": python,
                "RUPPELL_BUILD": builds[build],
                "ROCM_PATH": os.path.join(tmp, "no-rocm"),
                **extra,
            }

        out = os.path.join(tmp, "o-same")
        p = ruppell(["env", "--out", out], env_of("same"))
        run = json.loads(Path(out, "run.json").read_text()) if p.returncode == 0 else {}
        check(
            p.returncode == 0 and "build" not in p.stderr,
            f"the same build launches, and nothing is said ({p.stderr.strip()[-200:]})",
        )
        check(
            run.get("tool_build") == {"abi": _lib.ABI, "version": "0.0.0", "commit": COMMIT_A}
            and run.get("commit") == COMMIT_A
            and run.get("mode") == "active",
            f"run.json records the library's build beside the package's commit ({run.get('tool_build')})",
        )
        tool = os.path.join(builds["same"], "libruppell_tool.so")
        got = json.loads(p.stdout)["set"] if p.returncode == 0 else {}
        check(
            got.get("RUPPELL_TOOL_LIB") == tool and tool in got.get("ROCP_TOOL_LIBRARIES", ""),
            "and the command gets the tool",
        )

        for name, words in (
            ("other", (COMMIT_B[:12], COMMIT_A[:12])),
            ("abi", (f"number {_lib.ABI + 1}",)),
            ("unmarked", ("no build mark",)),
        ):
            for cmd in ("env", "run"):
                out = os.path.join(tmp, f"o-{name}-{cmd}")
                p = ruppell([cmd, "--out", out, "--", sys.executable, "-c", "print('ran')"], env_of(name))
                lines = [ln for ln in p.stderr.splitlines() if ln.strip()]
                check(
                    p.returncode == 2
                    and len(lines) == 1
                    and lines[0].startswith(f"ruppell {cmd}: ")
                    and "is not this package's build" in lines[0]
                    and all(w in lines[0] for w in words)
                    and "runtime/build.sh" in lines[0]
                    and "ran" not in p.stdout,
                    f"`ruppell {cmd}` refuses a library of {name}: one line, the command not started ({p.stderr.strip()[-160:]})",
                )
                check(not os.path.exists(os.path.join(out, "run.json")), f"and writes no run.json ({name}, {cmd})")

        out = os.path.join(tmp, "o-nocommit")
        p = ruppell(["env", "--out", out], env_of("nocommit"))
        check(
            p.returncode == 0
            and p.stderr.count("cannot tell whether the tool library and this package are one build") == 1
            and "only the number of its C API was checked" in p.stderr,
            f"a library with no commit launches, and the line says what was checked ({p.stderr.strip()[-200:]})",
        )
        p = ruppell(["env", "--out", os.path.join(tmp, "o-notree")], env_of("same", python=py_none))
        check(p.returncode == 0 and "this package's: unknown" in p.stderr, "and so does a package with no commit")

        p = ruppell(["env", "--witness", "--out", os.path.join(tmp, "o-witness")], env_of("other"))
        check(
            p.returncode == 0 and "build" not in p.stderr,
            f"witness mode loads no tool and checks none ({p.stderr.strip()[-160:]})",
        )

        # ---- failing open ----------------------------------------------------------------------------------
        out = os.path.join(tmp, "o-open")
        p = ruppell(["env", "--out", out], env_of("other", RUPPELL_FAIL_OPEN="1"))
        res = json.loads(p.stdout) if p.returncode == 0 else {}
        run = json.loads(Path(out, "run.json").read_text()) if p.returncode == 0 else {}
        check(
            p.returncode == 0 and p.stderr.count("RUPPELL_FAIL_OPEN=1: the command runs untraced") == 1,
            f"RUPPELL_FAIL_OPEN=1: another build's library is not refused, and the line says so ({p.stderr.strip()[-200:]})",
        )
        check(
            not any(
                k in res.get("set", {})
                for k in (
                    "RUPPELL_TOOL_LIB",
                    "ROCP_TOOL_LIBRARIES",
                    "NCCL_PROFILER_PLUGIN",
                    "LD_PRELOAD",
                )
            ),
            f"the command gets no runtime ({sorted(res.get('set', {}))})",
        )
        check(
            run.get("mode") == "off" and COMMIT_B[:12] in (run.get("untraced") or ""),
            f"run.json says why ({run.get('untraced')})",
        )
        p = ruppell(
            ["run", "--out", os.path.join(tmp, "o-open-run"), "--", sys.executable, "-c", INIT],
            env_of("other", RUPPELL_FAIL_OPEN="1"),
        )
        check(
            p.returncode == 0 and "mode off" in p.stdout,
            f"and a program that calls ruppell.init() runs, off ({(p.stdout + p.stderr).strip()[-200:]})",
        )

        # ---- a library that loads --------------------------------------------------------------------------
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc is None:
            print("skip the loaded stand-in: no C compiler")
        else:
            src = os.path.join(tmp, "standin.c")
            with open(src, "w") as f:
                f.write(STANDIN_C)
            libs = {}
            for name, flags in (("good", [f"-DABI={_lib.ABI}"]), ("newer", [f"-DABI={_lib.ABI + 1}"]), ("old", [])):
                libs[name] = os.path.join(tmp, f"lib{name}.so")
                subprocess.run([cc, "-shared", "-fPIC", "-w", *flags, src, "-o", libs[name]], check=True)

            def run_py(code, **e):
                return subprocess.run(
                    [sys.executable, "-c", code],
                    env={**base, "PYTHONPATH": PYTHON_DIR, **e},
                    capture_output=True,
                    text=True,
                    timeout=120,
                )

            p = run_py(LOAD, RUPPELL_TOOL_LIB=libs["good"])
            check(
                p.returncode == 0 and f"loaded {_lib.ABI}" in p.stdout,
                f"a library with this package's number loads ({p.stderr.strip()[-200:]})",
            )
            for name, number in (("newer", str(_lib.ABI + 1)), ("old", "None")):
                p = run_py(LOAD, RUPPELL_TOOL_LIB=libs[name])
                check(
                    p.returncode != 0 and "another build's tool library" in p.stderr and f"number {number}" in p.stderr,
                    f"a loaded library with number {number} is refused ({p.stderr.strip().splitlines()[-1][:160] if p.stderr.strip() else ''})",
                )
                p = run_py(INIT, RUPPELL_TOOL_LIB=libs[name], RUPPELL_FAIL_OPEN="1")
                check(
                    p.returncode == 0 and "mode off" in p.stdout and p.stderr.count("runs untraced") == 1,
                    f"and with RUPPELL_FAIL_OPEN=1 the process runs untraced, said once (number {number})",
                )

    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
