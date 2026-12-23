# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of `ruppell env`, no GPU.

    PYTHONPATH=python python3 tests/test_env_offline.py

A host that owns its server's command line (a serving harness that launches the server itself) cannot
wrap the server in `ruppell run`. `ruppell env`
gives it what `run` would give the command. Checks, on a fake build and a fake ROCm 7.2.4, that:
- it writes run.json (the command, launched_by, the versions and workarounds) and runs nothing;
- "set" holds the runtime's variables, and, with RUPPELL_SGLANG=1 in its environment, packet capture
  off as `run` decides it; without the switch, packet capture is left alone;
- the environment it describes is the one `ruppell run` gives a command, variable for variable;
- --plugins declares both framework plugins in DIR/site, last on PYTHONPATH, where importlib finds them.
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

from test_tool_contract_offline import standin_env

PASSED, FAILED = [], []
PRINT_ENV = "import json, os; print(json.dumps(dict(os.environ)))"


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def ruppell(args, env):
    return subprocess.run(
        [sys.executable, "-m", "ruppell", *args], env=env, capture_output=True, text=True, timeout=120
    )


def main():
    with tempfile.TemporaryDirectory() as tmp:
        base = standin_env(tmp)
        build = base["RUPPELL_BUILD"]

        out = os.path.join(tmp, "env-sgl")
        p = ruppell(
            ["env", "--out", out, "--", "python3", "-m", "sglang.launch_server"], {**base, "RUPPELL_SGLANG": "1"}
        )
        check(p.returncode == 0, f"ruppell env exits 0 ({p.stderr.strip()[-200:]})")
        check(
            "at full detail" in p.stderr and "RUPPELL_DETAIL=5/1000" in p.stderr,
            "a serving adapter at full detail gets the hint to sample",
        )
        q = ruppell(
            ["env", "--out", os.path.join(tmp, "env-sgl-sampled"), "--", "python3", "-m", "sglang.launch_server"],
            {**base, "RUPPELL_SGLANG": "1", "RUPPELL_DETAIL": "5/1000"},
        )
        check(q.returncode == 0 and "at full detail" not in q.stderr, "sampled: no hint")
        doc = json.loads(p.stdout)
        got = doc["set"]
        info = json.loads(Path(out, "run.json").read_text())
        check(
            info["command"] == ["python3", "-m", "sglang.launch_server"] and info["launched_by"].startswith("host"),
            "run.json names the command and that a host launches it",
        )
        check(
            "versions" in info and "sglang_graph_packet_capture" in info["workarounds"],
            "run.json records the versions and every workaround's decision",
        )
        check(
            got.get("RUPPELL_TOOL_LIB") == os.path.join(build, "libruppell_tool.so")
            and got.get("RUPPELL_OUT") == os.path.abspath(out)
            and "RUPPELL_MARKER_LIB" in got,
            "set: the tool, the marker library and the output directory",
        )
        check(
            got.get("DEBUG_CLR_GRAPH_PACKET_CAPTURE") == "0",
            "set: packet capture off on ROCm 7.2.4 with RUPPELL_SGLANG=1, as run decides it",
        )
        check(
            got["PYTHONPATH"].split(os.pathsep)[:2] == [os.path.join(PYTHON_DIR, "ruppell", "_rocm_early"), PYTHON_DIR],
            "set: PYTHONPATH with the start-up hook first, then ruppell's python/",
        )
        check(doc["unset"] == [] and doc["plugin_site"] is None, "nothing unset, no plugin site unasked")
        check(not os.path.exists(os.path.join(out, "site")), "no plugin site written unasked")

        p = ruppell(["env", "--out", os.path.join(tmp, "env-plain")], base)
        check(
            p.returncode == 0 and "DEBUG_CLR_GRAPH_PACKET_CAPTURE" not in json.loads(p.stdout)["set"],
            "without RUPPELL_SGLANG=1, packet capture is left alone on 7.2.4 (no command needed)",
        )
        check("at full detail" not in p.stderr, "no serving adapter: no hint")

        # the environment `ruppell run` gives a command, against the one `env` describes
        run_out = os.path.join(tmp, "run-sgl")
        p = ruppell(["run", "--out", run_out, "--", sys.executable, "-c", PRINT_ENV], {**base, "RUPPELL_SGLANG": "1"})
        lines = [line for line in p.stdout.splitlines() if line.startswith("{")]
        check(p.returncode == 0 and len(lines) == 1, "ruppell run prints the child's environment")
        child = json.loads(lines[-1]) if lines else {}
        described = {**base, "RUPPELL_SGLANG": "1", **got}
        described["RUPPELL_OUT"] = os.path.abspath(run_out)
        # run declares the framework plugins itself when an adapter's switch is on, as `env --plugins` does
        run_site = os.path.join(os.path.abspath(run_out), "site")
        described["PYTHONPATH"] = described["PYTHONPATH"] + os.pathsep + run_site
        diff = sorted(
            k
            for k in set(described) | set(child)
            if described.get(k) != child.get(k) and k not in ("_", "SHLVL", "PWD", "OLDPWD")
        )
        check(diff == [], f"run gives its command the environment env --plugins describes (differing: {diff})")
        check(
            json.loads(Path(run_out, "run.json").read_text()).get("plugin_site") == run_site
            and os.path.exists(os.path.join(run_site, "ruppell_plugins-0.0.dist-info", "entry_points.txt")),
            "run with an adapter's switch declares the plugins (OUT/site), and run.json says where",
        )
        plain_out = os.path.join(tmp, "run-plain")
        p = ruppell(["run", "--out", plain_out, "--", sys.executable, "-c", PRINT_ENV], base)
        lines = [line for line in p.stdout.splitlines() if line.startswith("{")]
        check(
            p.returncode == 0
            and len(lines) == 1
            and not os.path.exists(os.path.join(plain_out, "site"))
            and "site" not in json.loads(lines[-1])["PYTHONPATH"].split(os.pathsep)[-1],
            "run without a switch declares none",
        )
        after = os.path.join(tmp, "run-after")
        p = ruppell(["run", "--out", after, "--", "env", "RUPPELL_VLLM=1", sys.executable, "-c", PRINT_ENV], base)
        check(
            p.returncode == 0 and not os.path.exists(os.path.join(after, "site")),
            "a switch given after -- reaches the command only: run declares no plugin for it",
        )

        out = os.path.join(tmp, "env-plugins")
        p = ruppell(["env", "--out", out, "--plugins"], {**base, "RUPPELL_SGLANG": "1"})
        doc = json.loads(p.stdout)
        site = os.path.join(out, "site")
        check(
            doc["plugin_site"] == site and doc["set"]["PYTHONPATH"].split(os.pathsep)[-1] == site,
            "--plugins: OUT/site, last on PYTHONPATH",
        )
        probe = (
            "from importlib.metadata import entry_points; "
            "print(sorted((g, e.value) for g in ('vllm.general_plugins', 'sglang.srt.plugins') "
            "for e in entry_points(group=g) if e.name == 'ruppell'))"
        )
        p = subprocess.run(
            [sys.executable, "-c", probe], env={**base, "PYTHONPATH": site}, capture_output=True, text=True, timeout=60
        )
        check(
            "ruppell.adapters.sglang:register" in p.stdout and "ruppell.adapters.vllm:register" in p.stdout,
            f"--plugins: importlib finds both entry points ({p.stdout.strip() or p.stderr.strip()[-160:]})",
        )
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
