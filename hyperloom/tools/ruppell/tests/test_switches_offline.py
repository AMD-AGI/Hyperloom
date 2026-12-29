# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the switches' check at the launch (ruppell.switches), no GPU.

    PYTHONPATH=python python3 tests/test_switches_offline.py

A switch's value is honoured or refused, never ignored. Checks that:
- an on/off switch given in other words is rewritten to the value its reader takes, and said: RUPPELL_VLLM=true
  is 1 (it was off), RUPPELL_COLLECTIVES=off is 0 (it was on), RUPPELL_DISPATCH=none is 0;
- a value that says neither is refused, and so is RUPPELL_DETAIL=0/N or one that is no fraction;
- a RUPPELL_ name nothing reads is said, with the nearest name; a counter group's name, made at run time, is not;
- the list of names holds to the code, both ways, and every name the docs use is in it;
- RUPPELL_DETAIL has one reader: the vLLM adapter's (the SGLang adapter uses it) and the counter rule's;
- `ruppell env` and `ruppell run`, on a fake build: the line on stderr, the rewritten value in `set` and in the
  command's environment, the plugins declared for RUPPELL_SGLANG=yes, a refusal in one line with exit 2, and
  nothing said for values that need nothing.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
PYTHON_DIR = os.path.join(REPO, "python")
sys.path.insert(0, PYTHON_DIR)
sys.path.insert(0, HERE)

from ruppell import switches
from ruppell.refusal import Refusal
from test_tool_contract_offline import standin_env

PASSED, FAILED = [], []
PRINT_ENV = "import json, os; print(json.dumps(dict(os.environ)))"
NAME = re.compile(r"RUPPELL_[A-Z0-9_]+")
SOURCE = (".py", ".cpp", ".h", ".sh", ".hip")


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def refused(env):
    try:
        switches.check(env)
    except Refusal as e:
        return str(e)
    return None


def names_in(*dirs, suffixes):
    out = set()
    for base in dirs:
        path = os.path.join(REPO, base)
        if os.path.isfile(path):
            files = [path]
        else:
            files = [
                os.path.join(d, f)
                for d, _, fs in os.walk(path)
                for f in fs
                if "third_party" not in d and "__pycache__" not in d
            ]
        for f in files:
            if f.endswith(suffixes) and os.path.basename(f) != "switches.py":
                out |= set(NAME.findall(Path(f).read_text(encoding="utf-8", errors="replace")))
    return out


def ruppell(args, env):
    return subprocess.run(
        [sys.executable, "-m", "ruppell", *args], env=env, capture_output=True, text=True, timeout=120
    )


def main():
    # ---- the rule, on a dict -----------------------------------------------------------------------------------
    env = {
        "RUPPELL_VLLM": "true",
        "RUPPELL_SGLANG": "Yes",
        "RUPPELL_DLRM": "off",
        "RUPPELL_FAIL_OPEN": " ON ",
        "RUPPELL_COLLECTIVES": "off",
        "RUPPELL_DISPATCH": "none",
        "RUPPELL_COPIES": "False",
        "RUPPELL_VLLM_HOOKS": "no",
        "RUPPELL_LAUNCH_CALLBACKS": "on",
        "PATH": "/bin",
    }
    said = switches.check(env)
    want = {
        "RUPPELL_VLLM": "1",
        "RUPPELL_SGLANG": "1",
        "RUPPELL_DLRM": "0",
        "RUPPELL_FAIL_OPEN": "1",
        "RUPPELL_COLLECTIVES": "0",
        "RUPPELL_DISPATCH": "0",
        "RUPPELL_COPIES": "0",
        "RUPPELL_VLLM_HOOKS": "0",
        "RUPPELL_LAUNCH_CALLBACKS": "1",
        "PATH": "/bin",
    }
    check(env == want, f"on and off in other words are rewritten to 1 and 0 ({env})")
    check(
        len(said) == 9
        and "RUPPELL_VLLM=true is read as RUPPELL_VLLM=1" in said
        and "RUPPELL_COLLECTIVES=off is read as RUPPELL_COLLECTIVES=0" in said
        and "RUPPELL_DISPATCH=none is read as RUPPELL_DISPATCH=0" in said,
        f"and each is said ({said})",
    )
    env = {
        "RUPPELL_VLLM": "1",
        "RUPPELL_SGLANG": "0",
        "RUPPELL_DLRM": "",
        "RUPPELL_COLLECTIVES": "time",
        "RUPPELL_DISPATCH": "0",
        "RUPPELL_COPIES": "1",
        "RUPPELL_DETAIL": "5/1000",
        "RUPPELL_OUT": "/x",
        "RUPPELL_COUNTER_GROUPS_GFX950": "a",
        "RUPPELL_DEVICE_COUNTER_GROUPS_GFX942": "b",
    }
    before = dict(env)
    check(switches.check(env) == [] and env == before, "the values the readers take pass unchanged, with nothing said")
    for name, value, text in (
        ("RUPPELL_VLLM", "2", "want 1 (on) or 0 (off)"),
        ("RUPPELL_SGLANG", "enable", "want 1 (on) or 0 (off)"),
        ("RUPPELL_FAIL_OPEN", "maybe", "want 1 (on) or 0 (off)"),
        ("RUPPELL_DISPATCH", "00", "want 0 (off) or 1 (on)"),
        ("RUPPELL_COPIES", "never", "want 0 (off) or 1 (on)"),
        ("RUPPELL_COLLECTIVES", "timing", "or time (timed, not recorded)"),
        ("RUPPELL_DETAIL", "0/100", "0 < K <= N"),
        ("RUPPELL_DETAIL", "5/3", "0 < K <= N"),
        ("RUPPELL_DETAIL", "0.01", "0 < K <= N"),
        ("RUPPELL_DETAIL", "some", "0 < K <= N"),
    ):
        msg = refused({name: value})
        check(
            msg is not None and msg.startswith(f"{name}={value}: ") and text in msg,
            f"{name}={value} is refused ({msg})",
        )
    said = switches.check({"RUPPELL_DETIAL": "5/1000", "RUPPELL_VLM": "1", "RUPPELL_MY_HOST_NOTE": "x"})
    check(
        said
        == [
            "RUPPELL_DETIAL is not a name ruppell reads (did you mean RUPPELL_DETAIL?)",
            "RUPPELL_MY_HOST_NOTE is not a name ruppell reads",
            "RUPPELL_VLM is not a name ruppell reads (did you mean RUPPELL_VLLM?)",
        ],
        f"a name nothing reads is said, with the nearest one, and not refused ({said})",
    )

    # ---- the list of names, against the code and the docs ------------------------------------------------------
    code = names_in("python/ruppell", "runtime", suffixes=SOURCE)
    whole = {n for n in code if not n.endswith("_")}
    stems = {n for n in code if n.endswith("_")}
    check(len(whole) > 100, f"the names are found in the code ({len(whole)})")
    check(whole - switches.KNOWN == set(), f"every name in the code is known ({sorted(whole - switches.KNOWN)})")
    check(switches.KNOWN - whole == set(), f"every known name is in the code ({sorted(switches.KNOWN - whole)})")
    loose = sorted(
        s for s in stems if not s.startswith(switches.PREFIXES) and not any(k.startswith(s) for k in switches.KNOWN)
    )
    check(loose == [], f"a name built at run time has its prefix listed ({loose})")
    check(
        all(any(s.startswith(p) for s in stems) for p in switches.PREFIXES),
        "and every listed prefix is one the code builds",
    )
    docs = {n for n in names_in("docs", "README.md", ".claude/skills", suffixes=(".md",)) if not n.endswith("_")}
    unknown = sorted(n for n in docs if n not in switches.KNOWN and not n.startswith(switches.PREFIXES))
    check(unknown == [], f"every name the docs use is known ({unknown})")
    for name in switches.ON_IS_1 + switches.OFF_IS_0 + ("RUPPELL_COLLECTIVES", "RUPPELL_DETAIL"):
        if name not in switches.KNOWN:
            check(False, f"{name}, a checked switch, is a known name")

    # ---- RUPPELL_DETAIL's one reader ---------------------------------------------------------------------------
    check(
        switches.detail_rate(None) is None
        and switches.detail_rate("") is None
        and switches.detail_rate("all") is None
        and switches.detail_rate("5/1000") == (5, 1000)
        and switches.detail_rate(" 10/10 ") == (10, 10),
        "detail_rate: all, unset and K/N",
    )
    from ruppell import api
    from ruppell.adapters import vllm

    saved = {
        k: os.environ.get(k)
        for k in ("RUPPELL_DETAIL", "RUPPELL_COUNTERS", "RUPPELL_COUNTER_STEPS", "RUPPELL_COUNTER_READINGS")
    }
    try:
        os.environ["RUPPELL_DETAIL"] = "2/10"
        check(vllm._sampling() == (2, 10), "the vLLM adapter reads it through detail_rate")
        os.environ["RUPPELL_DETAIL"] = "0/10"
        errors = []
        for label, call in (("the adapter", vllm._sampling), ("the counter rule", lambda: api.is_counter_step(3))):
            os.environ.update(RUPPELL_COUNTERS="cache", RUPPELL_COUNTER_STEPS="1/10", RUPPELL_COUNTER_READINGS="0")
            try:
                call()
                errors.append(f"{label} took 0/10")
            except ValueError as e:
                if "0 < K <= N" not in str(e):
                    errors.append(f"{label}: {e}")
        check(errors == [], f"0/N is refused by the adapter and by the counter rule alike ({errors})")
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    # ---- `ruppell env` and `ruppell run` -----------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        base = standin_env(tmp)

        p = ruppell(
            ["env", "--out", os.path.join(tmp, "e1"), "--", "server"],
            {
                **base,
                "RUPPELL_VLLM": "true",
                "RUPPELL_COLLECTIVES": "off",
                "RUPPELL_DISPATCH": "none",
                "RUPPELL_DETAIL": "5/1000",
            },
        )
        got = json.loads(p.stdout)["set"] if p.returncode == 0 else {}
        check(
            p.returncode == 0
            and (got.get("RUPPELL_VLLM"), got.get("RUPPELL_COLLECTIVES"), got.get("RUPPELL_DISPATCH"))
            == ("1", "0", "0"),
            f"ruppell env: the rewritten values are in set ({p.stderr.strip()[-200:]})",
        )
        lines = [ln for ln in p.stderr.splitlines() if " is read as " in ln]
        check(
            len(lines) == 3
            and all(ln.startswith("ruppell env: RUPPELL_") for ln in lines)
            and "ruppell env: RUPPELL_VLLM=true is read as RUPPELL_VLLM=1" in lines,
            f"ruppell env: each is said on stderr, a line each ({lines})",
        )

        p = ruppell(
            ["env", "--out", os.path.join(tmp, "e2"), "--", "server"],
            {**base, "RUPPELL_SGLANG": "1", "RUPPELL_DETAIL": "5/1000", "RUPPELL_COLLECTIVES": "0"},
        )
        check(
            p.returncode == 0 and " is read as " not in p.stderr and "is not a name" not in p.stderr,
            f"ruppell env: nothing said for values that need nothing ({p.stderr.strip()[-200:]})",
        )

        for name, value in (("RUPPELL_DETAIL", "0/100"), ("RUPPELL_VLLM", "2"), ("RUPPELL_COLLECTIVES", "timing")):
            out = os.path.join(tmp, f"refused-{name}")
            p = ruppell(["env", "--out", out, "--", "server"], {**base, name: value})
            err = [ln for ln in p.stderr.splitlines() if ln.startswith(f"ruppell env: {name}={value}: want ")]
            check(
                p.returncode == 2
                and len(err) == 1
                and "Traceback" not in p.stderr
                and p.stdout.strip() == ""
                and not os.path.exists(os.path.join(out, "run.json")),
                f"ruppell env refuses {name}={value} in one line, exit 2, with nothing written "
                f"({p.returncode}, {p.stderr.strip()[-160:]})",
            )

        p = ruppell(["env", "--out", os.path.join(tmp, "e3"), "--", "server"], {**base, "RUPPELL_DETIAL": "5/1000"})
        check(
            p.returncode == 0
            and "ruppell env: RUPPELL_DETIAL is not a name ruppell reads (did you mean RUPPELL_DETAIL?)" in p.stderr,
            f"ruppell env: a misspelt name is said, and the launch goes on ({p.stderr.strip()[-200:]})",
        )

        run_out = os.path.join(tmp, "r1")
        p = ruppell(
            ["run", "--out", run_out, "--", sys.executable, "-c", PRINT_ENV],
            {**base, "RUPPELL_SGLANG": "yes", "RUPPELL_DETAIL": "5/1000", "RUPPELL_COPIES": "off"},
        )
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
        child = json.loads(lines[-1]) if p.returncode == 0 and len(lines) == 1 else {}
        check(
            (child.get("RUPPELL_SGLANG"), child.get("RUPPELL_COPIES")) == ("1", "0"),
            f"ruppell run: the command gets the rewritten values ({p.stderr.strip()[-200:]})",
        )
        check("ruppell run: RUPPELL_SGLANG=yes is read as RUPPELL_SGLANG=1" in p.stderr, "ruppell run: and says so")
        site = os.path.join(os.path.abspath(run_out), "site")
        check(
            os.path.exists(os.path.join(site, "ruppell_plugins-0.0.dist-info", "entry_points.txt"))
            and child.get("DEBUG_CLR_GRAPH_PACKET_CAPTURE") == "0",
            "ruppell run: RUPPELL_SGLANG=yes declares the plugins and decides as RUPPELL_SGLANG=1 does",
        )
        p = ruppell(
            ["run", "--out", os.path.join(tmp, "r2"), "--", sys.executable, "-c", "print('ran')"],
            {**base, "RUPPELL_VLLM": "enabled"},
        )
        check(
            p.returncode == 2
            and "ran" not in p.stdout
            and "ruppell run: RUPPELL_VLLM=enabled: want 1 (on) or 0 (off)" in p.stderr,
            f"ruppell run refuses RUPPELL_VLLM=enabled before the command starts ({p.returncode})",
        )
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
