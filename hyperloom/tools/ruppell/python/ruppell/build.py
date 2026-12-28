# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`ruppell build`: find the platform's toolchain, build the runtime, and write down what was built.

    python -m ruppell build [--out DIR] [--platform rocm] [--arch ARCH] [--python PYTHON]
                            [--no-probes] [--no-cpu-ops] [--strict] [--json]

- **The toolchain is found first,** and a missing piece is refused in one line that names it: the ROCm root with
  its HIP compiler and the profiler SDK's headers and library, and a C++ compiler. `runtime/build.sh` then
  compiles, with what was found in its environment. The compiler lines stay in that script, which a host may
  still call by itself.
- **The manifest,** `build.json` in the build directory: the package's version and commit, the number of the tool
  library's C API, the platform and the GPU architecture, the toolchain's versions, and every file built with its
  SHA-256. `ruppell run` holds the tool and marker libraries against it and refuses a directory changed since;
  `ruppell doctor` reports every file.

The traced program's Python builds the CPU op library (`--python`): build in its environment, or name it.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List, NamedTuple, Optional

from ruppell import _lib, formats, versions
from ruppell.refusal import Refusal

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))

MANIFEST = "build.json"
#: what is printed for a version or a commit that is not known
UNKNOWN = "unknown"
#: what a launch needs from a build directory
LAUNCH = ("libruppell_tool.so", "libruppell_marker.so")
#: every file a build can make, by name; a build without probes, or without torch, makes fewer
ARTIFACTS = LAUNCH + ("libruppell_nccl_profiler.so", "libruppell_cpu_ops.so", "graph_probe")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sources() -> str:
    """The runtime's build script in this tree. An installed package has no runtime sources."""
    script = os.path.join(REPO, "runtime", "build.sh")
    if not os.path.exists(script):
        raise Refusal(
            "this ruppell has no runtime sources beside it (an installed package): build from a source "
            "tree, with the tree's python directory on PYTHONPATH"
        )
    return script


def _which(name: str, env: Dict[str, str]) -> Optional[str]:
    return shutil.which(name, path=env.get("PATH"))


def _root_of(tool: Optional[str]) -> Optional[str]:
    """the install a tool's bin directory belongs to"""
    return os.path.dirname(os.path.dirname(os.path.realpath(tool))) if tool else None


def _rocm_sdk_root(env: Dict[str, str]) -> Optional[str]:
    """ROCm installed as Python packages says where it is"""
    exe = _which("rocm-sdk", env)
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "path", "--root"], capture_output=True, text=True, timeout=30, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() or None


def find_rocm(env: Dict[str, str]) -> Dict[str, Any]:
    """The ROCm to build against: ROCM_PATH, /opt/rocm, where hipcc is, or what rocm-sdk says. It must hold the
    HIP compiler and the profiler SDK's headers and library."""
    looked = [env.get("ROCM_PATH"), "/opt/rocm", _root_of(_which("hipcc", env)), _rocm_sdk_root(env)]
    root = next((r for r in looked if r and os.access(os.path.join(r, "bin", "hipcc"), os.X_OK)), None)
    if root is None:
        raise Refusal(
            "no ROCm with a HIP compiler found (ROCM_PATH, /opt/rocm, hipcc on PATH, rocm-sdk): set "
            "ROCM_PATH to a ROCm that has bin/hipcc"
        )
    header = os.path.join(root, "include", "rocprofiler-sdk", "version.h")
    if not os.path.exists(header):
        raise Refusal(
            f"{root} has no profiler SDK headers (include/rocprofiler-sdk): install the profiler SDK's "
            "development package there"
        )
    lib = os.path.join(root, "lib", "librocprofiler-sdk.so")
    if not os.path.exists(lib):
        raise Refusal(f"{root} has no profiler SDK library (lib/librocprofiler-sdk.so): install the profiler SDK there")
    names = ("ROCPROFILER_VERSION_MAJOR", "ROCPROFILER_VERSION_MINOR", "ROCPROFILER_VERSION_PATCH")
    return {
        "platform": "rocm",
        "root": root,
        "rocm": versions.text(versions.parse(versions._read(os.path.join(root, ".info", "version")))),
        "rocprofiler_sdk": versions.text(versions._defines(header, names)),
    }


def find(env: Dict[str, str], want: Optional[str] = None) -> Dict[str, Any]:
    """The ROCm toolchain (``want``: rocm, or nothing). A C++ compiler is needed too."""
    if want not in (None, "rocm"):
        raise Refusal(f"--platform {want}: want rocm")
    if not _which("g++", env):
        raise Refusal("no g++ on PATH: the runtime's libraries need a C++17 compiler")
    return find_rocm(env)


def write_manifest(build: str, toolchain: Dict[str, Any], python: Optional[str] = None) -> Dict[str, Any]:
    """build.json for the directory as it is now: what the tool library says it is, and every file built."""
    tool = os.path.join(build, LAUNCH[0])
    mark = _lib.built(tool) or {}

    def read(name: str) -> Optional[str]:
        p = os.path.join(build, name)
        return (versions._read(p) or "").strip() or None if os.path.exists(p) else None

    m = {
        formats.KEY: formats.of(MANIFEST),
        "version": mark.get("version"),
        "commit": mark.get("commit"),
        "abi": mark.get("abi"),
        "platform": read("PLATFORM") or toolchain.get("platform"),
        "arch": read("ARCH"),
        "toolchain": {k: v for k, v in toolchain.items() if k != "platform"},
        "cpu_ops": {"python": python or "python3", "torch": read("CPU_OPS_TORCH")},
        "artifacts": {
            name: {"sha256": sha256(os.path.join(build, name)), "bytes": os.path.getsize(os.path.join(build, name))}
            for name in ARTIFACTS
            if os.path.isfile(os.path.join(build, name))
        },
    }
    tmp = os.path.join(build, MANIFEST + ".tmp")
    with open(tmp, "w") as f:
        json.dump(m, f, indent=2)
        f.write("\n")
    os.replace(tmp, os.path.join(build, MANIFEST))
    return m


def manifest(build: str) -> Optional[Dict[str, Any]]:
    """The build directory's manifest; None when it has none (built by runtime/build.sh alone, or before the
    manifest). One that cannot be read is refused: it cannot vouch for anything."""
    path = os.path.join(build, MANIFEST)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            m = json.load(f)
        if not isinstance(m.get("artifacts"), dict):
            raise ValueError("no artifacts")
    except (OSError, ValueError, AttributeError) as e:
        raise Refusal(f"{path} cannot be read ({e}); build again (ruppell build)") from None
    return m


def differs(build: str, names=LAUNCH) -> List[str]:
    """The files of ``names`` that are not the ones the manifest names: changed since the build, missing now, or
    never in it. Empty when all agree, and when the directory has no manifest."""
    m = manifest(build)
    if m is None:
        return []
    out = []
    for name in names:
        want = (m["artifacts"].get(name) or {}).get("sha256")
        path = os.path.join(build, name)
        if want is None and not os.path.exists(path):
            continue  # not built, and not there
        if want is None or not os.path.isfile(path) or sha256(path) != want:
            out.append(name)
    return out


class Asked(NamedTuple):
    """What a build is asked for beyond its folder: the platform, the GPU architecture, the Python the CPU op
    library is built for, the two parts that may be left out, and whether a part that cannot be built fails
    the build."""

    platform: Optional[str] = None
    arch: Optional[str] = None
    python: Optional[str] = None
    probes: bool = True
    cpu_ops: bool = True
    strict: bool = False


def _asked_env(asked: Asked) -> Dict[str, str]:
    """What the build script reads of what was asked, as its environment."""
    env = {}
    if asked.arch:
        env["RUPPELL_ARCH"] = asked.arch
    if asked.python:
        env["PYTHON"] = asked.python
    if not asked.probes:
        env["RUPPELL_BUILD_PROBES"] = "0"
    if not asked.cpu_ops:
        env["RUPPELL_BUILD_CPU_OPS"] = "0"
    if asked.strict:
        env["RUPPELL_BUILD_STRICT"] = "1"
    return env


def run(
    out: str, asked: Optional[Asked] = None, env: Optional[Dict[str, str]] = None, quiet: bool = False
) -> Dict[str, Any]:
    """Build the runtime into ``out`` and write its manifest. Returns the manifest."""
    asked = asked or Asked()
    script = sources()
    env = dict(os.environ if env is None else env)
    tc = find(env, asked.platform)
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    try:  # a build that fails leaves no manifest of an earlier one
        os.remove(os.path.join(out, MANIFEST))
    except OSError:
        pass  # there is no manifest of an earlier build, or it cannot be removed
    env.update(RUPPELL_BUILD=out, RUPPELL_PLATFORM=tc["platform"])
    env["ROCM_PATH"] = tc["root"]
    env.update(_asked_env(asked))
    r = subprocess.run(["bash", script], env=env, stdout=sys.stderr if quiet else None)
    if r.returncode != 0:
        raise Refusal(f"the build failed (runtime/build.sh exited {r.returncode}); its own lines are above")
    m = write_manifest(out, tc, asked.python)
    why = _lib.another_build(_lib.built(os.path.join(out, LAUNCH[0])), _package_commit())
    if why:
        raise Refusal(f"the library just built is not this package's build: {why}")
    return m


def _package_commit() -> Optional[str]:
    from ruppell import cli

    return cli._commit()


def cmd(a) -> int:
    asked = Asked(a.platform, a.arch, a.python, probes=not a.no_probes, cpu_ops=not a.no_cpu_ops, strict=a.strict)
    m = run(a.out, asked, quiet=a.json)
    if a.json:
        print(json.dumps(m, indent=2))
    else:
        tc = m["toolchain"]
        on = f"ROCm {tc.get('rocm') or UNKNOWN}, profiler SDK {tc.get('rocprofiler_sdk') or UNKNOWN}"
        print(
            f"ruppell build: {len(m['artifacts'])} files in {os.path.abspath(a.out)} ({m['platform']}, "
            f"{m.get('arch') or 'arch unknown'}; {on}); version {m['version']}, commit "
            f"{(m['commit'] or UNKNOWN)[:12]}; {MANIFEST} written"
        )
    return 0
