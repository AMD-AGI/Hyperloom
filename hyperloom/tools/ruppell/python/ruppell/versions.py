# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The platform versions ruppell's workarounds decide by ([`docs/workarounds.md`](../../docs/workarounds.md)).

`at_launch(env, platform)` runs in `ruppell run`, before the traced command starts. It loads no GPU library and
does not import torch: it reads what is on disk.
- **ROCm:** `ROCM_PATH`'s (else `/opt/rocm`'s) `.info/version`.
- **HIP:** `include/hip/hip_version.h`.
- **RCCL:** `include/rccl/rccl.h`.
- **The profiler SDK:** the library the tool links (`ldd`), else the one under ROCm. Its version is in the
  library's file name; where the name carries none (ROCm installed as Python packages ships
  `librocprofiler-sdk.so.1` as a file), in the header beside it, `include/rocprofiler-sdk/version.h`.
- **A torch wheel's own copies:** a wheel can carry its own HIP or RCCL in `torch/lib`, found without
  importing torch. Then the process loads those, so the system's version does not apply to it: the entry
  says `bundled with torch` and its version is unknown.

`loaded()` runs inside a traced process (`ruppell.init()`): the GPU libraries it has actually mapped,
torch's own versions when torch is already imported, and the version of each framework ruppell has an
adapter for that the process has imported. A run's census can then tell when the launch-time
guess was not what ran.

A version is a tuple of ints, (7, 2, 3); None when unknown.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

INCLUDE = "include"
ROCM_10, ROCM_10_1 = "10.0.0", "10.1.0"

Version = Tuple[int, ...]


def parse(s: Optional[str]) -> Optional[Version]:
    """'7.2.3-90' -> (7, 2, 3); '2.27' -> (2, 27); None when there is no leading version."""
    if not s:
        return None
    m = re.match(r"\s*v?(\d+)\.(\d+)(?:\.(\d+))?", str(s))
    if not m:
        return None
    return tuple(int(x) for x in m.groups() if x is not None)


def text(v: Optional[Version]) -> Optional[str]:
    return ".".join(map(str, v)) if v else None


def _rocm_root(env: Dict[str, str]) -> str:
    return env.get("ROCM_PATH") or "/opt/rocm"


def _read(path: str) -> Optional[str]:
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _defines(path: str, names: Tuple[str, ...]) -> Optional[Version]:
    """A version from a header's #defines (each name's integer value, in order)."""
    src = _read(path)
    if src is None:
        return None
    out = []
    for n in names:
        m = re.search(rf"#\s*define\s+{n}\s+(\d+)", src)
        if not m:
            return None
        out.append(int(m.group(1)))
    return tuple(out)


def _torch_lib() -> Optional[str]:
    """torch's lib directory, found without importing torch."""
    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        return None
    if not spec or not spec.origin:
        return None
    d = os.path.join(os.path.dirname(spec.origin), "lib")
    return d if os.path.isdir(d) else None


def _bundled(lib_dir: Optional[str], stem: str) -> Optional[str]:
    if not lib_dir:
        return None
    try:
        names = sorted(n for n in os.listdir(lib_dir) if n.startswith(stem + ".so"))
    except OSError:
        return None
    return os.path.join(lib_dir, names[0]) if names else None


def _ldd_env(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """ldd's environment: only what decides where libraries resolve. ldd is a bash script, so a
    preload in the caller's environment loads into it: under rocprofv3 (`ruppell run --witness` as
    its command), rocprofv3's tool started in each ldd, which then held the GPU and never exited
    (48 of them after a few test programs' runs, each run 30 s longer)."""
    e = os.environ if env is None else env
    return {k: e[k] for k in ("PATH", "LD_LIBRARY_PATH", "LANG", "HOME") if k in e}


def _sdk_from_ldd(tool: Optional[str], env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """The profiler SDK's library the tool resolves to, by ldd (its file name carries x.y.z)."""
    if not tool:
        return None
    try:
        out = subprocess.run(
            ["ldd", tool], capture_output=True, text=True, timeout=30, env=_ldd_env(env), stdin=subprocess.DEVNULL
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        if "librocprofiler-sdk.so" in line and "=>" in line:
            p = line.split("=>")[1].split("(")[0].strip()
            return os.path.realpath(p) if p and p != "not" else None
    return None


def _entry(version: Optional[Version], source: str, **extra: Any) -> Dict[str, Any]:
    return {"version": text(version), "source": source, **extra}


def at_launch(env: Dict[str, str], platform: str, tool: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """What the traced command will most likely run on: {component: {version, source, ...}}."""
    out: Dict[str, Dict[str, Any]] = {"python": _entry(sys.version_info[:3], "sys.version_info")}
    if platform != "rocm":
        return out
    root = _rocm_root(env)
    info = os.path.join(root, ".info", "version")
    out["rocm"] = _entry(parse(_read(info)), info)
    torch_lib = _torch_lib()
    hip_h = os.path.join(root, INCLUDE, "hip", "hip_version.h")
    hip_lib = _bundled(torch_lib, "libamdhip64")
    if hip_lib:
        out["hip"] = _entry(None, f"bundled with torch ({hip_lib})", bundled=True)
    else:
        out["hip"] = _entry(_defines(hip_h, ("HIP_VERSION_MAJOR", "HIP_VERSION_MINOR", "HIP_VERSION_PATCH")), hip_h)
    rccl_h = os.path.join(root, INCLUDE, "rccl", "rccl.h")
    rccl_lib = _bundled(torch_lib, "librccl")
    if rccl_lib:
        out["rccl"] = _entry(None, f"bundled with torch ({rccl_lib})", bundled=True)
    else:
        out["rccl"] = _entry(_defines(rccl_h, ("NCCL_MAJOR", "NCCL_MINOR", "NCCL_PATCH")), rccl_h)
    sdk = _sdk_from_ldd(tool, env)
    if not sdk:
        cand = os.path.join(root, "lib", "librocprofiler-sdk.so")
        sdk = os.path.realpath(cand) if os.path.exists(cand) else None
    m = re.search(r"librocprofiler-sdk\.so\.(\d+\.\d+\.\d+)$", sdk or "")
    if m:
        out["rocprofiler_sdk"] = _entry(parse(m.group(1)), sdk)
    else:
        # no version in the library's name: the header installed beside it, else ROCm's
        names = ("ROCPROFILER_VERSION_MAJOR", "ROCPROFILER_VERSION_MINOR", "ROCPROFILER_VERSION_PATCH")
        beside = os.path.dirname(os.path.dirname(sdk)) if sdk else root
        for base in dict.fromkeys((beside, root)):
            header = os.path.join(base, INCLUDE, "rocprofiler-sdk", "version.h")
            v = _defines(header, names)
            if v:
                out["rocprofiler_sdk"] = _entry(v, header, library=sdk or "not found")
                break
        else:
            out["rocprofiler_sdk"] = _entry(None, sdk or "not found")
    return out


# the GPU libraries worth naming in a process's record, by the start of their file name
_LOADED = (
    "libamdhip64",
    "libhsa-runtime64",
    "librocprofiler-sdk.so",
    "librccl",
    "libroctracer64",
    "libroctx64",
    "librocprofiler-register",
    "libnccl",
)


#: The frameworks ruppell has an adapter for: a traced process records the version of each it has imported.
FRAMEWORKS = ("vllm", "sglang", "torchrec")


def loaded(maps: str = "/proc/self/maps") -> Dict[str, Any]:
    """What this process has mapped (by file, with the version its name carries), torch's own versions
    when torch is already imported, and the version of each framework of FRAMEWORKS it has imported (None
    for one that states none). Never imports anything."""
    libs: Dict[str, str] = {}
    src = _read(maps) or ""
    for line in src.splitlines():
        path = line.split()[-1] if len(line.split()) >= 6 else ""
        base = os.path.basename(path)
        for stem in _LOADED:
            key = stem.split(".so")[0]
            if base.startswith(stem) and key not in libs:
                libs[key] = path
    out: Dict[str, Any] = {"libraries": libs}
    torch = sys.modules.get("torch")
    if torch is not None:
        t: Dict[str, Any] = {"version": getattr(torch, "__version__", None)}
        v = getattr(torch, "version", None)
        if v is not None:
            t["hip"] = getattr(v, "hip", None)
            t["cuda"] = getattr(v, "cuda", None)
        try:  # ncclGetVersion: no communicator, no device work
            t["nccl"] = text(tuple(torch.cuda.nccl.version()))
        except Exception:  # torch builds without NCCL, or a torch too old for the call
            log.debug("NCCL's version was not read", exc_info=True)
        out["torch"] = t
    frameworks = {name: getattr(sys.modules[name], "__version__", None) for name in FRAMEWORKS if name in sys.modules}
    if frameworks:
        out["frameworks"] = {k: None if v is None else str(v) for k, v in frameworks.items()}
    return out


def describe(found: Dict[str, Dict[str, Any]]) -> List[str]:
    """One line per component, for `ruppell workarounds`."""
    return [f"{k}: {e.get('version') or 'unknown'} ({e.get('source')})" for k, e in found.items()]


#: The platforms ruppell has been run on, for a host that decides whether to trace
#: at all: the ranges of versions, ends included, and the releases run inside them: ROCm 10.0.0
#: with profiler SDK 1.3.5 and 10.1.0 with 1.4.1, nothing later in ROCm 10.
RUN_ON: Dict[str, Dict[str, Any]] = {
    "rocm": {
        "component": "rocm",
        "ranges": [
            {"from": "7.0.2", "to": "7.2.4"},
            {"from": ROCM_10, "to": ROCM_10},
            {"from": ROCM_10_1, "to": ROCM_10_1},
        ],
        "gpus": ["MI300X", "MI350X", "MI355X"],
        "releases": ["7.0.2", "7.2.0", "7.2.1", "7.2.3", "7.2.4", ROCM_10, ROCM_10_1],
    },
}


def span(run_on: Dict[str, Any]) -> str:
    """A platform's ranges in words: '7.0.2 to 7.2.4, 10.0.0, 10.1.0'."""
    return ", ".join(r["from"] if r["from"] == r["to"] else f"{r['from']} to {r['to']}" for r in run_on["ranges"])


def supported(found: Dict[str, Dict[str, Any]], platform: str) -> Dict[str, Any]:
    """Whether this host's platform is within what ruppell has been run on: {"supported": True, False or None
    (the version is unknown before launch), "platform", "version", "run_on"}."""
    run_on = RUN_ON.get(platform)
    if run_on is None:
        return {"supported": False, "platform": platform, "version": None, "run_on": None}
    have = (found.get(run_on["component"]) or {}).get("version")
    v = parse(have)
    ok = None if v is None else any(parse(r["from"]) <= v[:3] <= parse(r["to"]) for r in run_on["ranges"])
    return {"supported": ok, "platform": platform, "version": have, "run_on": run_on}
