# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of `ruppell build`'s toolchain search and manifest, and of `ruppell doctor`, no GPU.

    PYTHONPATH=python python3 tests/test_build_doctor_offline.py

- **The toolchain search,** on stand-in installs in a temporary directory: a ROCm needs its HIP compiler and the
  profiler SDK's headers and library, and says its versions; each missing piece is refused by name.
- **The manifest:** written for a build directory, it names each file with its digest; a file changed, removed
  or added since is told; a directory without one is not held to anything; one that cannot be read is refused.
- **The build script removes a manifest it finds,** since it replaces the files the manifest names.
- **The launch holds the two libraries against it:** `ruppell env` on a stand-in build launches while they agree,
  refuses in one line when one changed, runs untraced under RUPPELL_FAIL_OPEN=1, and refuses in witness mode
  either way. run.json says whether there was a manifest.
- **`ruppell doctor`:** its build check on the same build, a stale one, a changed one and none; a smoke run's
  verdict from stand-in records (complete, dropped, not final, no kernel, a signal); the command's exit status
  and JSON without the smoke run.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
PYTHON_DIR = os.path.join(REPO, "python")
sys.path.insert(0, PYTHON_DIR)
sys.path.insert(0, HERE)

from ruppell import build, doctor, formats
from ruppell.refusal import Refusal
from test_tool_contract_offline import COMMIT_A, COMMIT_B, ruppell, standin_build, tree

PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def put(path, text="", mode=0o600):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


def refused(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except Refusal as e:
        return str(e)
    return None


def main():
    with tempfile.TemporaryDirectory() as tmp:
        nowhere = {"PATH": os.path.join(tmp, "empty")}

        # ---- ROCm ------------------------------------------------------------------------------------------
        rocm = os.path.join(tmp, "rocm")
        env = {"ROCM_PATH": rocm, "PATH": nowhere["PATH"]}
        os.makedirs(rocm)
        if not os.path.exists("/opt/rocm/bin/hipcc"):  # a machine with a ROCm of its own finds that one
            check("HIP compiler" in (refused(build.find_rocm, env) or ""), "a ROCm with no HIP compiler is refused")
        put(os.path.join(rocm, "bin", "hipcc"), "#!/bin/sh\n", 0o700)
        check(
            "no profiler SDK headers" in (refused(build.find_rocm, env) or ""),
            "a ROCm without the profiler SDK's headers is refused",
        )
        put(
            os.path.join(rocm, "include", "rocprofiler-sdk", "version.h"),
            "#define ROCPROFILER_VERSION_MAJOR 1\n#define ROCPROFILER_VERSION_MINOR 3\n#define ROCPROFILER_VERSION_PATCH 5\n",
        )
        check(
            "no profiler SDK library" in (refused(build.find_rocm, env) or ""),
            "a ROCm without the profiler SDK's library is refused",
        )
        put(os.path.join(rocm, "lib", "librocprofiler-sdk.so"))
        put(os.path.join(rocm, ".info", "version"), "10.0.0\n")
        tc = build.find_rocm(env)
        check(
            tc == {"platform": "rocm", "root": rocm, "rocm": "10.0.0", "rocprofiler_sdk": "1.3.5"},
            f"a whole ROCm is found, with its versions ({tc})",
        )

        # ---- the compiler, and the platform's name ---------------------------------------------------------
        check("no g++" in (refused(build.find, nowhere) or ""), "no C++ compiler is refused first")
        check("want rocm" in (refused(build.find, nowhere, "metal") or ""), "another platform's name is refused")
        bin_dir = os.path.join(tmp, "bin")
        put(os.path.join(bin_dir, "g++"), "#!/bin/sh\n", 0o700)
        check(
            build.find({"ROCM_PATH": rocm, "PATH": bin_dir})["platform"] == "rocm", "with a compiler, the ROCm is found"
        )

        # ---- the manifest ----------------------------------------------------------------------------------
        b = standin_build(os.path.join(tmp, "b"), commit=COMMIT_A)
        check(
            build.manifest(b) is None and build.differs(b) == [] and build.differs(b, build.ARTIFACTS) == [],
            "a directory with no manifest is held to nothing",
        )
        with open(os.path.join(b, "ARCH"), "w") as f:
            f.write("gfx950\n")
        put(os.path.join(b, "graph_probe"), "probe")
        m = build.write_manifest(
            b, {"platform": "rocm", "root": "/opt/rocm", "rocm": "7.2.4", "rocprofiler_sdk": "1.1.0"}
        )
        on_disk = json.loads(Path(b, build.MANIFEST).read_text())
        check(
            on_disk == m
            and m[formats.KEY] == "ruppell.build/1"
            and m["commit"] == COMMIT_A
            and m["abi"] == 1
            and m["platform"] == "rocm"
            and m["arch"] == "gfx950"
            and m["toolchain"]["rocm"] == "7.2.4"
            and sorted(m["artifacts"]) == ["graph_probe", "libruppell_marker.so", "libruppell_tool.so"]
            and m["artifacts"]["graph_probe"] == {"sha256": build.sha256(os.path.join(b, "graph_probe")), "bytes": 5},
            "the manifest: the format, what the tool library says it is, the platform, and each file with its digest",
        )
        check(build.differs(b) == [] and build.differs(b, build.ARTIFACTS) == [], "as built: nothing differs")
        with open(os.path.join(b, "graph_probe"), "a") as f:
            f.write("!")
        check(
            build.differs(b) == [] and build.differs(b, build.ARTIFACTS) == ["graph_probe"],
            "a changed file is told, and the launch's two libraries are still as built",
        )
        put(os.path.join(b, "libruppell_cpu_ops.so"), "added")
        check(
            build.differs(b, build.ARTIFACTS) == ["libruppell_cpu_ops.so", "graph_probe"],
            "a file added since is told too",
        )
        os.remove(os.path.join(b, "libruppell_cpu_ops.so"))
        put(os.path.join(b, "graph_probe"), "probe")

        # ---- the build script and a manifest it finds ------------------------------------------------------
        # runtime/build.sh replaces the files a manifest names, so it removes the manifest first: before a compiler
        # runs, and so also when the build then fails (here: no toolchain). Left in place, the next launch would
        # refuse the rebuilt libraries as changed since the build.
        b0 = standin_build(os.path.join(tmp, "b0"), commit=COMMIT_A)
        build.write_manifest(b0, {"platform": "rocm"})
        script = os.path.join(REPO, "runtime", "build.sh")
        r = subprocess.run(
            ["bash", script],
            capture_output=True,
            text=True,
            timeout=120,
            env={
                "PATH": os.pathsep.join([bin_dir, "/usr/bin", "/bin"]),
                "RUPPELL_BUILD": b0,
                "RUPPELL_PLATFORM": "rocm",
                "RUPPELL_ARCH": "gfx950",
                "ROCM_PATH": os.path.join(tmp, "no-rocm"),
                "RUPPELL_BUILD_CPU_OPS": "0",
            },
        )
        check(
            r.returncode != 0 and not os.path.exists(os.path.join(b0, build.MANIFEST)) and build.differs(b0) == [],
            f"runtime/build.sh removes the manifest of the build it replaces, before it compiles (rc {r.returncode})",
        )

        # ROCm's Python packages hold the profiler SDK twice: the tool takes the copy torch loads, not ROCM_PATH's
        sdk = os.path.join(tmp, "sdk")
        run_with = os.path.join(sdk, "core", "lib")
        put(
            os.path.join(sdk, "rocm_sdk.py"),
            f"import pathlib\ndef find_libraries(name): return [pathlib.Path({run_with!r}, name)]\n",
        )
        put(os.path.join(sdk, "g++"), '#!/bin/sh\necho "$@"\n', 0o700)
        env = {"PATH": os.pathsep.join([sdk, "/usr/bin", "/bin"]), "PYTHONPATH": sdk, "PYTHON": sys.executable}
        env.update(RUPPELL_BUILD=os.path.join(tmp, "b1"), ROCM_PATH=rocm, RUPPELL_BUILD_CPU_OPS="0")
        r = subprocess.run(["bash", script], capture_output=True, text=True, timeout=120, env=env)
        check(
            f"--disable-new-dtags,-rpath,{run_with} -lrocprofiler-sdk" in r.stdout,
            "runtime/build.sh links the tool to the profiler SDK that torch loads",
        )

        # ---- the launch ------------------------------------------------------------------------------------
        py = tree(tmp, COMMIT_A)
        env = {**os.environ, "PYTHONPATH": py}
        for k in ("RUPPELL_FAIL_OPEN", "RUPPELL_BUILD", "RUPPELL_ALLOW_UNTESTED"):
            env.pop(k, None)
        out = os.path.join(tmp, "run")
        r = ruppell(["env", "--build", b, "--out", out, "--", "true"], env)
        run_json = json.loads(Path(out, "run.json").read_text()) if r.returncode == 0 else {}
        check(
            r.returncode == 0 and run_json.get("build_manifest") is True and run_json.get("mode") == "active",
            f"as built: the launch goes ahead, and run.json says there was a manifest (rc {r.returncode}: {r.stderr[-200:]})",
        )
        with open(os.path.join(b, "libruppell_marker.so"), "w") as f:
            f.write("another marker")
        out2 = os.path.join(tmp, "run2")
        r = ruppell(["env", "--build", b, "--out", out2, "--", "true"], env)
        lines = [ln for ln in r.stderr.splitlines() if ln.strip()]
        check(
            r.returncode == 2
            and len(lines) == 1
            and "is not as `ruppell build` left it: libruppell_marker.so changed since (build.json); build it again"
            in lines[0]
            and "Traceback" not in r.stderr,
            f"a library changed since the build: refused in one line, exit 2 ({r.returncode}: {r.stderr[-300:]})",
        )
        r = ruppell(["env", "--build", b, "--out", out2, "--", "true"], {**env, "RUPPELL_FAIL_OPEN": "1"})
        run_json = json.loads(Path(out2, "run.json").read_text()) if r.returncode == 0 else {}
        check(
            r.returncode == 0
            and run_json.get("mode") == "off"
            and "changed since" in (run_json.get("untraced") or "")
            and "runs untraced" in r.stderr
            and "RUPPELL_TOOL_LIB" not in json.loads(r.stdout)["set"],
            "with RUPPELL_FAIL_OPEN=1 the command runs untraced, and run.json says why",
        )
        r = ruppell(
            ["env", "--witness", "--build", b, "--out", os.path.join(tmp, "run3"), "--", "true"],
            {**env, "RUPPELL_FAIL_OPEN": "1"},
        )
        check(
            r.returncode == 2 and "is not as `ruppell build` left it" in r.stderr,
            "witness mode loads the marker library, so it refuses either way",
        )
        with open(os.path.join(b, build.MANIFEST), "w") as f:
            f.write("{not json")
        r = ruppell(["env", "--build", b, "--out", os.path.join(tmp, "run4"), "--", "true"], env)
        check(
            r.returncode == 2 and "cannot be read" in r.stderr and "build again" in r.stderr,
            "a manifest that cannot be read is refused: it vouches for nothing",
        )
        os.remove(os.path.join(b, build.MANIFEST))
        r = ruppell(["env", "--build", b, "--out", os.path.join(tmp, "run5"), "--", "true"], env)
        run_json = json.loads(Path(tmp, "run5", "run.json").read_text()) if r.returncode == 0 else {}
        check(
            r.returncode == 0 and run_json.get("build_manifest") is False,
            "a directory built without a manifest launches as before, and run.json says there was none",
        )

        # ---- doctor: the build -----------------------------------------------------------------------------
        b2 = standin_build(os.path.join(tmp, "b2"), commit=COMMIT_A)
        c = doctor.check_build(b2, COMMIT_A)
        check(
            c["result"] == "ok" and "no build.json" in c["found"],
            f"doctor: this package's build, no manifest: ok ({c['found'][:90]})",
        )
        build.write_manifest(b2, {"platform": "rocm"})
        c = doctor.check_build(b2, COMMIT_A)
        check(c["result"] == "ok" and "2 files as built" in c["found"], "doctor: with a manifest, the files as built")
        c = doctor.check_build(b2, COMMIT_B)
        check(
            c["result"] == "fail" and "is not this package's build" in c["found"] and "ruppell build" in c["action"],
            "doctor: another commit's build fails, with what to do",
        )
        c = doctor.check_build(b2, None)
        check(c["result"] == "warn" and "only the number" in c["found"], "doctor: a package with no commit: a warning")
        put(os.path.join(b2, "libruppell_nccl_profiler.so"), "x")
        c = doctor.check_build(b2, COMMIT_A)
        check(
            c["result"] == "fail" and c.get("changed") == ["libruppell_nccl_profiler.so"],
            "doctor: a file the build did not make fails the build check, by name",
        )
        c = doctor.check_build(os.path.join(tmp, "none"), COMMIT_A)
        check(c["result"] == "fail" and "not found" in c["found"], "doctor: no build fails")

        # ---- doctor: a smoke run's verdict -----------------------------------------------------------------
        def records(name, **meta):
            run = os.path.join(tmp, "smoke", name)
            base = {
                "final": True,
                "dropped_records": 0,
                "flush_failures": 0,
                "write_errors": {},
                "records": {"dispatch": 2404},
                "platform": "rocm",
                "sdk_version": "1.1.0",
                "sdk_tested": True,
            }
            put(os.path.join(run, "host-1", "meta.json"), json.dumps({**base, **meta}))
            return run

        j = doctor.judge_smoke("smoke", 0, records("good"), "probe: 200 steps done")
        check(
            j["result"] == "ok" and j["dispatches"] == 2404 and j["tool_found"]["sdk_version"] == "1.1.0",
            "smoke: complete records with kernels pass, and say what the tool found",
        )
        check(
            doctor.judge_smoke("smoke", 0, records("dropped", dropped_records=7), "")["result"] == "fail",
            "smoke: dropped records fail",
        )
        check(
            doctor.judge_smoke("smoke", 0, records("open", final=False), "")["result"] == "fail",
            "smoke: records that were not finished fail",
        )
        j = doctor.judge_smoke("smoke", 0, records("nokernel", records={"dispatch": 0}), "")
        check(
            j["result"] == "fail" and "no kernel dispatch was recorded" in j["found"], "smoke: no kernel recorded fails"
        )
        j = doctor.judge_smoke("smoke", -11, records("crash"), "Segmentation fault")
        check(
            j["result"] == "fail" and "died of signal 11" in j["found"],
            "smoke: a program that dies fails, with its signal",
        )
        j = doctor.judge_smoke("smoke", 0, records("untested", sdk_tested=False), "")
        check(
            j["result"] == "warn" and "has not been tested" in j["found"],
            "smoke: an SDK the tool was not tested with warns",
        )

        # a program that dies of a signal is run again: one that then passes is a warning, one that never
        # passes a failure
        check(
            [doctor.died_of(rc) for rc in (0, 1, 2, 70, -11, 245, 139, 134)] == [None, None, None, None, 11, 11, 11, 6],
            "an exit status's signal: a child's, as `ruppell run` passes it on, and as a shell does",
        )
        good = records("retry")

        def tries(statuses):
            left = list(statuses)

            def once(name, command, launch):
                rc = left.pop(0)
                return doctor.judge_smoke(name, rc, good, "probe: 200 steps done" if rc == 0 else "Segmentation fault")

            return once

        launch = doctor.Launch("b", tmp, {})
        j = doctor.smoke("smoke", ["probe"], launch, once=tries([245, 0]))
        check(
            j["result"] == "warn"
            and j["tries"] == 2
            and "died of signal 11 in 1 of 2 tries, then passed" in j["found"]
            and j["dispatches"] == 2404,
            f"a smoke program that dies once and then passes: a warning ({j['found'][:80]})",
        )
        j = doctor.smoke("smoke", ["probe"], launch, once=tries([245, 245, 245]))
        check(
            j["result"] == "fail" and j["tries"] == 3 and j["found"].startswith("in each of 3 tries: "),
            "one that dies every time: a failure, after three tries",
        )
        j = doctor.smoke("smoke", ["probe"], launch, once=tries([0]))
        check(j["result"] == "ok" and j["tries"] == 1, "one that passes is run once")
        j = doctor.smoke("smoke", ["probe"], launch, once=tries([1]))
        check(j["result"] == "fail" and j["tries"] == 1, "one that exits by itself with an error is not run again")

        # ---- doctor: the command ---------------------------------------------------------------------------
        b3 = standin_build(os.path.join(tmp, "b3"), commit=COMMIT_A)
        dout = os.path.join(tmp, "dout")
        r = ruppell(["doctor", "--build", b3, "--out", dout, "--no-smoke", "--json"], env)
        res = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
        names = [c["id"] for c in res.get("checks", [])]
        by = {c["id"]: c for c in res.get("checks", [])}
        check(
            names == ["build", "platform", "switches", "workarounds", "frameworks", "analysis", "records", "smoke"]
            and res.get(formats.KEY) == "ruppell.doctor/1",
            f"doctor --json: the checks, in order ({names})",
        )
        check(
            by.get("build", {}).get("result") == "ok"
            and by.get("smoke", {}).get("result") == "not run"
            and by.get("records", {}).get("result") in ("ok", "warn")
            and all(set(c) >= {"id", "result", "found", "action"} for c in res.get("checks", []))
            and not any({"name", "status", "do"} & set(c) for c in res.get("checks", [])),
            "each check has an id, a result, what was found and an action, as check.json names them",
        )
        check(
            r.returncode == (0 if res.get("ok") else 1) and json.loads(Path(dout, "doctor.json").read_text()) == res,
            "the exit status follows `ok`, and doctor.json is written to --out",
        )
        r = ruppell(["doctor", "--build", os.path.join(tmp, "none"), "--no-smoke"], env)
        check(
            r.returncode == 1
            and "fail    build:" in r.stdout
            and "        do: build the runtime" in r.stdout
            and "ruppell doctor: FAILED" in r.stdout,
            "doctor on no build: exit 1, the failed check with what to do",
        )
        r = ruppell(["doctor", "--build", b3, "--no-smoke"], {**env, "RUPPELL_DETAIL": "0/10"})
        check(
            r.returncode == 1 and "fail    switches:" in r.stdout and "RUPPELL_DETAIL=0/10" in r.stdout,
            "a switch its reader would refuse fails the preflight",
        )

    print(f"build and doctor offline: {len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
