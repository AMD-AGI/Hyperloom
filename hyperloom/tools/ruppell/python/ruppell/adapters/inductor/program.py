# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Inductor's generated programs: their launch sites, read from the program's own source.

Inductor writes each compiled graph as a Python module whose `call` (`Runner.call` in torch 2.13,
a module-level `call` before) launches the graph's kernels in order. Before every launch it writes
a comment naming the launch's source FX nodes and their ATen ops:

    # Topologically Sorted Source Nodes: [V2, V3], Original ATen: [aten.transpose, aten.clone]
    triton_poi_fused_clone_transpose_0.run(arg0_1, buf0, ...)

That comment is a launch site. Two uses of the sites:
- `rewrite` (vLLM, `push`): the call rewritten to enter a scope at every site (adapters/vllm/compiled.py);
- `parse` (`join`): the sites with the kernel each launches, for a join after the run
  (adapters/inductor/__init__.py, join.py).
"""

from __future__ import annotations

import ast
import logging
import os
import re
import sys
import textwrap
from pathlib import Path
from typing import Any, List, Optional, Tuple

log = logging.getLogger(__name__)


def _log(msg: str) -> None:
    print(f"[ruppell] pid {os.getpid()}: compiled: {msg}", file=sys.stderr, flush=True)


class Site:
    __slots__ = ("handle", "sources", "aten", "kernel")

    def __init__(self, handle: str, sources: List[str], aten: List[str], kernel: str = ""):
        self.handle, self.sources, self.aten, self.kernel = handle, sources, aten, kernel

    def __repr__(self):
        return f"Site({self.handle!r}, {self.sources}, {self.aten}, {self.kernel!r})"


_SRC = re.compile(r"^(\s*)# (?:Topologically Sorted|Unsorted) Source Nodes: \[(.*?)\], Original ATen: \[(.*?)\]\s*$")
_HANDLE = re.compile(r"^\s*# \[Provenance debug handles\] (\S+)")
_RETURN = re.compile(r"^(\s*)return\b")
# what a site launches: a Triton kernel (`k.run(`), an extern kernel, or an op called as such
_LAUNCH = re.compile(r"^\s*(?:\w+(?:, *\w+)* = )?(?:(\w+)\.run\(|extern_kernels\.(\w+)\(|torch\.ops\.([\w.]+)\()")
# the kernels Inductor generates; any other Triton kernel a program launches is a user kernel it captured
_INDUCTOR_KERNEL = re.compile(r"^triton_(poi|red|per|tem|for|mm|bmm|fused)_")


def _names(s: str) -> List[str]:
    return [x.strip() for x in s.split(",")]


def _call_def(tree: ast.Module) -> Optional[Tuple[Optional[str], ast.FunctionDef]]:
    """the program's call: Runner.call (torch 2.13), or a module-level call (older)"""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Runner":
            for f in node.body:
                if isinstance(f, ast.FunctionDef) and f.name == "call":
                    return "Runner", f
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "call":
            return None, node
    return None


def _call_lines(source: str) -> Optional[Tuple[Optional[str], ast.FunctionDef, List[str]]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    found = _call_def(tree)
    if found is None:
        return None
    owner, fn = found
    return owner, fn, source.splitlines()[fn.lineno - 1 : fn.end_lineno]


def _handle(lines: List[str], i: int) -> str:
    for nxt in lines[i + 1 : i + 3]:
        h = _HANDLE.match(nxt)
        if h:
            return h.group(1)
    return ""


def rewrite(source: str, prog: int) -> Optional[Tuple[str, Optional[str], List[Site]]]:
    """The program's call, with `_ruppell_enter()` first, `_ruppell_site(prog, k)` at every
    launch site k and `_ruppell_site_end()` before every return; its owner ("Runner" or None),
    and the sites. None when the program has no call or no sites."""
    found = _call_lines(source)
    if found is None:
        return None
    owner, fn, lines = found
    first = fn.body[0].lineno - fn.lineno  # the body's first statement: the call's frame opens there
    out, sites = [], []
    for i, ln in enumerate(lines):
        if i == first:
            out.append(" " * fn.body[0].col_offset + "_ruppell_enter()")
        m = _SRC.match(ln)
        if m:
            sites.append(Site(_handle(lines, i), _names(m.group(2)), [a for a in _names(m.group(3)) if a]))
            out.append(f"{m.group(1)}_ruppell_site({prog}, {len(sites) - 1})")
        r = _RETURN.match(ln)
        if r and i > 0:
            out.append(f"{r.group(1)}_ruppell_site_end()")
        out.append(ln)
    if not sites:
        return None
    body = textwrap.dedent("\n".join(out)).replace("def call(", "def _ruppell_call(", 1)
    return body + "\n", owner, sites


def parse(source: str) -> Optional[Tuple[Optional[str], List[Site]]]:
    """The program's launch sites in order, each with what it launches (Site.kernel): a Triton kernel
    by its name ("triton_poi_fused_add_0"), a Triton kernel Inductor captured from the program as
    "user:" and its name without Inductor's index ("user:jagged_dense_bmm_broadcast_add_kernel"), an
    extern kernel ("extern:addmm") or an op ("op:mylib.jagged_attention.default"); ""
    when no launch follows the comment before the next one. And the call's owner. None when the
    program has no call or no sites."""
    found = _call_lines(source)
    if found is None:
        return None
    owner, _, lines = found
    sites: List[Site] = []
    for i, ln in enumerate(lines):
        m = _SRC.match(ln)
        if m:
            sites.append(Site(_handle(lines, i), _names(m.group(2)), [a for a in _names(m.group(3)) if a]))
            continue
        if not sites or sites[-1].kernel:
            continue
        lm = _LAUNCH.match(ln)
        if lm:
            triton, extern, op = lm.groups()
            if triton:
                sites[-1].kernel = triton if _INDUCTOR_KERNEL.match(triton) else "user:" + re.sub(r"_\d+$", "", triton)
            elif extern:
                sites[-1].kernel = "extern:" + extern
            else:
                sites[-1].kernel = "op:" + op
    if not sites:
        return None
    return owner, sites


def read_source(mod: Any) -> Optional[str]:
    """a loaded program's source, from its file; None without one or without site comments"""
    path = getattr(mod, "__file__", None)
    try:
        source = Path(path).read_text() if path else None
    except OSError:
        return None
    if not source or "Source Nodes:" not in source:
        return None
    return source


def pin_triton_cache() -> Optional[str]:
    """Triton's cache directory, set where Inductor would set it, when nothing has. vLLM sets one
    under its compile cache, which its compiled scopes turn off. Inductor sets one only when it builds
    a kernel in this process, and a start whose kernels all come back from its compile workers (a warm
    Inductor cache, the worker pool ready) builds none: vLLM's own Triton kernels (its JIT warmup)
    then compile into Triton's default cache, cold, on that start (30 s of a second start).
    Set before the first program loads, as Inductor's kernels would set it."""
    if os.environ.get("TRITON_CACHE_DIR"):
        return None
    try:
        import torch
        from torch._inductor.runtime.cache_dir_utils import triton_cache_dir

        dev = torch.cuda.current_device() if torch.cuda.is_initialized() else 0
        os.environ["TRITON_CACHE_DIR"] = d = triton_cache_dir(dev)
    except Exception as e:  # Triton then keeps its own default
        log.debug("Triton's cache directory was not set", exc_info=True)
        _log(f"Triton's cache directory not set ({e!r})")
        return None
    return d
