# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Kernel names: demangled, and shortened for a report."""

from __future__ import annotations

import os
from typing import Dict, List


def _base(name: str) -> str:
    return name[:-3] if name.endswith(".kd") else name


def demangle(names: List[str]) -> Dict[str, str]:
    """GNU c++filt first (rocprofv3's style), then ROCm's llvm-cxxfilt for names it
    leaves mangled; the ".kd" descriptor suffix is dropped first."""
    import shutil
    import subprocess

    names = sorted(set(names))
    result = dict(zip(names, [_base(n) for n in names]))
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    tools = []
    for cand in (
        shutil.which("c++filt"),
        os.path.join(rocm, "llvm", "bin", "llvm-cxxfilt"),
        shutil.which("llvm-cxxfilt"),
    ):
        if cand and os.path.exists(cand) and cand not in tools:
            tools.append(cand)
    for tool in tools:
        todo = [n for n in names if result[n].startswith("_Z")]
        if not todo:
            break
        out = subprocess.run(
            [tool], input="\n".join(result[n] for n in todo), capture_output=True, text=True
        ).stdout.splitlines()
        if len(out) == len(todo):
            result.update(zip(todo, out))
    return result


def short_name(demangled: str) -> str:
    """The function's qualified name with its template arguments: the
    parameter list and any return type dropped (a `(` inside template
    arguments, as in `std::enable_if<(N > 0), void>::type f<...>(...)`, is
    not the parameter list)."""
    s = demangled.strip()
    angle = 0
    cut = len(s)
    last_space = -1
    i = 0
    while i < len(s):
        ch = s[i]
        if s.startswith("(anonymous namespace)", i):
            i += len("(anonymous namespace)")
            continue
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            # `(4)>(0)` inside template arguments is a comparison, not a close
            if not (i + 1 < len(s) and s[i + 1] == "(" and i > 0 and s[i - 1] == ")"):
                angle -= 1
        elif angle == 0 and ch == "(":
            cut = i
            break
        elif angle == 0 and ch == " ":
            last_space = i
        i += 1
    name = s[last_space + 1 : cut].strip() or s[:cut].strip()
    return name if len(name) <= 120 else name[:117] + "..."
