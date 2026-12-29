# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of an installed ruppell, no GPU: a wheel built from this tree works without the tree.

    PYTHONPATH=python python3 tests/test_installed_offline.py

First with no installation at all: the source tree's python/ on PYTHONPATH and nothing else, from another
directory, as a host runs ruppell from a copy of the tree. `ruppell check` evaluates the schema criterion
there, and both schemas are listed.

Then a wheel is built from a copy of the tree (pyproject.toml and python/, nothing else), installed into an
empty directory, and used from there with no source tree on the path. Checks that:
- the installation holds what the package reads beside its modules: the workload schemas, the start-up hook,
  the viewer's page, gray-parrot's counter sets;
- `ruppell check` on a synthetic served run evaluates the schema criterion (an installation without its
  schemas said "schema file not found");
- `ruppell index` and `ruppell view` serve the viewer's page and its scripts;
- `ruppell env` on a stand-in build gives the traced program the installation's own directory on PYTHONPATH,
  and a start-up hook that exists.
Skipped, with a line, where a wheel cannot be built without the network (no setuptools 77 or later here).
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)

from test_offline import make
from test_tool_contract_offline import standin_build
from test_workarounds_offline import fake_rocm

PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def build_and_install(tmp):
    """A wheel from a copy of the tree, installed into an empty directory. Returns that directory, or None
    with the reason printed when the wheel cannot be built here."""
    try:
        import setuptools

        if int(setuptools.__version__.split(".")[0]) < 77:
            raise ImportError(f"setuptools {setuptools.__version__}")
    except ImportError as e:
        print(
            f"skip: a wheel cannot be built without the network here ({e}; pyproject.toml wants setuptools 77 or later)"
        )
        return None
    src = os.path.join(tmp, "src")
    os.makedirs(src)
    for name in ("pyproject.toml", "LICENSE", "NOTICE", "README.md"):
        shutil.copy(os.path.join(REPO, name), src)
    shutil.copytree(
        os.path.join(REPO, "python"),
        os.path.join(src, "python"),
        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "*.pyc"),
    )
    wheels, site = os.path.join(tmp, "wheels"), os.path.join(tmp, "site")
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check", "-q"]
    p = subprocess.run(
        pip + ["wheel", "--no-deps", "--no-build-isolation", "-w", wheels, src],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if p.returncode != 0:
        check(False, f"the wheel builds ({(p.stdout + p.stderr).strip()[-300:]})")
        return None
    wheel = [os.path.join(wheels, n) for n in os.listdir(wheels) if n.endswith(".whl")]
    p = subprocess.run(
        pip + ["install", "--no-deps", "--target", site, *wheel], capture_output=True, text=True, timeout=600
    )
    check(
        p.returncode == 0 and len(wheel) == 1, f"one wheel builds and installs ({(p.stdout + p.stderr).strip()[-200:]})"
    )
    return site if p.returncode == 0 else None


def from_the_tree(tmp):
    """No installation: the source tree's python/ on PYTHONPATH and nothing else, from another directory. It
    is how a host runs ruppell from a copy of the tree, and the schemas must be found there too."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUPPELL_") and k != "PYTHONPATH"}
    env["PYTHONPATH"] = os.path.join(REPO, "python")
    cwd = os.path.join(tmp, "away")
    os.makedirs(cwd)
    run = os.path.join(tmp, "run-tree")
    make(os.path.join(run, "host-1"), engine=True)
    p = subprocess.run(
        [sys.executable, "-m", "ruppell", "check", run], env=env, cwd=cwd, capture_output=True, text=True, timeout=600
    )
    result = json.loads(Path(run, "check.json").read_text()) if os.path.exists(os.path.join(run, "check.json")) else {}
    schema = (result.get("criteria") or {}).get("schema") or {}
    check(
        "Traceback" not in p.stderr and schema.get("pass") is not None and "not found" not in json.dumps(schema),
        f"from a source tree on PYTHONPATH alone, in another directory, `ruppell check` evaluates the schema "
        f"criterion ({json.dumps(schema)[:120]} {p.stderr.strip()[-200:]})",
    )
    p = subprocess.run(
        [sys.executable, "-c", "from ruppell.validate import schema; print(schema.names())"],
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
    )
    check(
        p.stdout.strip() == "['serving', 'training']",
        f"and the schemas it ships are both listed ({p.stdout.strip()} {p.stderr.strip()[-200:]})",
    )


def main():
    with tempfile.TemporaryDirectory() as tmp:
        from_the_tree(tmp)
        site = build_and_install(tmp)
        if site is None:
            print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
            return 1 if FAILED else 0
        pkg = os.path.join(site, "ruppell")
        for rel in (
            "schemas/serving.json",
            "schemas/training.json",
            "_rocm_early/sitecustomize.py",
            "view/static/index.html",
            "view/static/app.js",
            "gray_parrot/sets/gfx950.yaml",
        ):
            check(os.path.isfile(os.path.join(pkg, *rel.split("/"))), f"the installation holds ruppell/{rel}")

        # the installation alone on the path, from a directory that is not the tree
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("RUPPELL_", "ROCP_", "DEBUG_CLR_")) and k not in ("PYTHONPATH", "LD_PRELOAD")
        }
        env["PYTHONPATH"] = site
        cwd = os.path.join(tmp, "elsewhere")
        os.makedirs(cwd)

        def ruppell(*args, **extra):
            return subprocess.run(
                [sys.executable, "-m", "ruppell", *args],
                env={**env, **extra},
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=600,
            )

        p = subprocess.run(
            [sys.executable, "-c", "import ruppell, os; print(os.path.dirname(ruppell.__file__))"],
            env=env,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=120,
        )
        check(p.stdout.strip() == pkg, f"the commands below import the installed package ({p.stdout.strip()})")

        run = os.path.join(tmp, "run")
        make(os.path.join(run, "host-1"), engine=True)
        p = ruppell("check", run)
        result = (
            json.loads(Path(run, "check.json").read_text()) if os.path.exists(os.path.join(run, "check.json")) else {}
        )
        schema = (result.get("criteria") or {}).get("schema") or {}
        check(
            "Traceback" not in p.stderr and schema.get("pass") is not None and "not found" not in json.dumps(schema),
            f"`ruppell check` evaluates the schema criterion from the installation ({json.dumps(schema)[:200]} {p.stderr.strip()[-200:]})",
        )

        p = ruppell("index", run)
        check(
            p.returncode == 0 and os.path.exists(os.path.join(run, "view", "index.json")),
            f"`ruppell index` ({p.stderr.strip()[-200:]})",
        )
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = subprocess.Popen(
            [sys.executable, "-m", "ruppell", "view", run, "--port", str(port)],
            env=env,
            cwd=cwd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            page = script = ""
            for _ in range(100):
                try:
                    page = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().decode()
                    script = urllib.request.urlopen(f"http://127.0.0.1:{port}/app.js", timeout=5).read().decode()
                    break
                except OSError:
                    if server.poll() is not None:
                        break
                    time.sleep(0.1)
            check(
                "<html" in page.lower() and len(script) > 1000,
                f"`ruppell view` serves the viewer's page and its script ({len(page)} and {len(script)} characters"
                + ("" if server.poll() is None else "; " + server.stderr.read()[-200:])
                + ")",
            )
        finally:
            server.terminate()
            server.wait(timeout=30)

        rocm, build = os.path.join(tmp, "rocm"), standin_build(os.path.join(tmp, "build"))
        fake_rocm(rocm, rocm="7.2.4-1")
        out = os.path.join(tmp, "env")
        p = ruppell("env", "--out", out, ROCM_PATH=rocm, RUPPELL_BUILD=build)
        got = json.loads(p.stdout)["set"] if p.returncode == 0 else {}
        path = got.get("PYTHONPATH", "").split(os.pathsep)
        check(
            p.returncode == 0 and site in path and os.path.join(REPO, "python") not in path,
            f"`ruppell env` puts the installation's directory on the program's PYTHONPATH ({path} {p.stderr.strip()[-200:]})",
        )
        record = json.loads(Path(out, "run.json").read_text()) if p.returncode == 0 else {}
        early = record.get("sdk_early_init")
        check(
            early == os.path.join(pkg, "_rocm_early")
            and os.path.isfile(os.path.join(early, "sitecustomize.py"))
            and path[0] == early,
            f"and the start-up hook it names is the installation's, and exists ({early})",
        )

    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
