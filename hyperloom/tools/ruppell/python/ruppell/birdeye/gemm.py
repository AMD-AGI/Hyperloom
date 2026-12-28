# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The GEMM sheet: each matrix product's shape, its work and its bytes, from the ops' input dims."""

from __future__ import annotations

import dataclasses
from typing import Dict, Optional, Tuple

import numpy as np

from ruppell.birdeye.activities import Ctx
from ruppell.birdeye.tables import Sheet, sheet

ADDMM = "aten::addmm"  # the two GEMM ops that add a term: their operands come after it
BADDBMM = "aten::baddbmm"
BATCHED_DIMS = 3  # an operand of this many dims or more carries a batch
GEMM_OPS = {"aten::mm", ADDMM, "aten::bmm", BADDBMM, "aten::matmul", "aten::linear", "aten::_scaled_mm"}
#: the names a trace gives an input's type, by the bytes of one element
_NAMES_BY_BYTES = {
    1: (
        "c10::float8_e4m3fn",
        "c10::float8_e5m2",
        "c10::float8_e4m3fnuz",
        "c10::float8_e5m2fnuz",
        "c10::float8_e8m0fnu",
        "signed char",
        "unsigned char",
        "char",
        "bool",
    ),
    2: ("c10::bfloat16", "bfloat16", "c10::half", "half", "float16", "short"),
    4: ("float", "float32", "int"),
    8: ("double", "float64", "long int", "long"),
}
DTYPE_BYTES = {name: size for size, names in _NAMES_BY_BYTES.items() for name in names}


def _prod(xs) -> int:
    p = 1
    for x in xs:
        p *= int(x)
    return p


def _first_operand(op: str) -> int:
    """Where a GEMM op's two operands start among its inputs: after the term that is added, for the ops that
    add one."""
    return 1 if op in (ADDMM, BADDBMM) else 0


def gemm_shape(op: str, dims) -> Optional[Tuple[int, int, int, int]]:
    """(B, M, N, K) of a GEMM op from its input dims, or None."""
    if op not in GEMM_OPS:
        return None
    try:
        i = _first_operand(op)
        a, b = dims[i], dims[i + 1]
        if op in ("aten::mm", "aten::_scaled_mm", ADDMM):
            if len(a) == 2 and len(b) == 2:
                return 1, int(a[0]), int(b[1]), int(a[1])
        elif op in ("aten::bmm", BADDBMM):
            if len(a) == BATCHED_DIMS and len(b) == BATCHED_DIMS:
                return int(a[0]), int(a[1]), int(b[2]), int(a[2])
        elif op == "aten::linear":
            w = b
            if len(a) >= 1 and len(w) == 2:
                return 1, _prod(a[:-1]), int(w[0]), int(a[-1])
        elif op == "aten::matmul":
            if len(a) >= 2 and len(b) == 2:
                return 1, _prod(a[:-1]), int(b[1]), int(a[-1])
            if len(a) >= BATCHED_DIMS and len(b) >= BATCHED_DIMS:
                return _prod(a[:-2]), int(a[-2]), int(b[-1]), int(a[-1])
    except (TypeError, ValueError, IndexError):
        return None
    return None


def _operand_types(op: str, types) -> Tuple[Optional[str], Optional[str]]:
    if not isinstance(types, (list, tuple)):
        return None, None
    i = _first_operand(op)
    a = types[i] if len(types) > i else None
    b = types[i + 1] if len(types) > i + 1 else None
    return a, b


@dataclasses.dataclass
class _Groups:
    """Each (op, signature) that is a GEMM with a shape, and its group (name, B, M, N, K, operand types): the
    groups' numbers by their key, and for each (op, signature) its op, its signature, its group, its FLOPs and
    its bytes (nan where an operand's type has no size here)."""

    keys: Dict[tuple, int]
    op: list
    sig: list
    gid: list
    flops: list
    nbytes: list


def _gemm_groups(ctx: Ctx) -> _Groups:
    """The GEMM groups among the op invocations of ``_inst`` that ran kernels."""
    s = ctx.s
    keys: Dict[tuple, int] = {}
    gop, gsig, gid, gflops, gbytes = [], [], [], [], []
    for o, sg in s.q("SELECT DISTINCT op_id, sig_id FROM _inst WHERE op_id >= 0 AND sig_id >= 0 AND busy > 0"):
        name = s.ops[int(o)]
        if name not in GEMM_OPS:
            continue
        dims, types = s.sigs[int(sg)]
        shp = gemm_shape(name, dims)
        if shp is None:
            continue
        ta, tb = _operand_types(name, types)
        key = (name,) + shp + (repr((ta, tb)),)
        g = keys.setdefault(key, len(keys))
        B, M, N, K = shp
        ba, bb = DTYPE_BYTES.get(str(ta).lower()), DTYPE_BYTES.get(str(tb).lower())
        gop.append(int(o))
        gsig.append(int(sg))
        gid.append(g)
        gflops.append(2.0 * B * M * N * K)
        gbytes.append(float((M * K * ba + K * N * bb + M * N * ba) * B) if ba and bb else np.nan)
    return _Groups(keys, gop, gsig, gid, gflops, gbytes)


def _gemm_rows(groups: _Groups, agg: Dict[int, tuple]) -> list:
    """The sheet's rows, a group each, from the groups' totals (``agg``: a group's invocations, its time, its
    mean rates and its first invocation): the group with the most time first."""
    keys, gid, gbytes = groups.keys, groups.gid, groups.nbytes
    rows = []
    for (name, B, M, N, K, dt), g in sorted(keys.items(), key=lambda kv: agg[kv[1]][4]):
        n, t, fl, by, _ = agg[g]
        flops = 2.0 * B * M * N * K
        j = gid.index(g)
        nbytes = None if np.isnan(gbytes[j]) else gbytes[j]
        rows.append(
            [
                name,
                B,
                M,
                N,
                K,
                dt,
                flops / 1e9,
                nbytes / (1 << 20) if nbytes else None,
                flops / nbytes if nbytes else None,
                float(fl),
                float(by) if nbytes else None,
                float(t / 1e3),
                float(t / n / 1e3),
                int(n),
            ]
        )
    rows.sort(key=lambda r: -r[11])
    return rows


def gemm(ctx: Ctx, n_inst: int) -> Tuple[Optional[Sheet], Optional[str]]:
    s = ctx.s
    if not s.info.get("op_tree") or not s.sigs:
        return None, (
            "no aten op shapes in this source: the GEMM sheet needs the CPU op tree "
            "(RUPPELL_CPU_OPS=1) or a PyTorch profiler trace recorded with shapes "
            "(limitation gemm-needs-shapes)"
        )
    if not n_inst:
        return None, "no kernels"
    groups = _gemm_groups(ctx)
    if not groups.keys:
        return None, "no aten GEMM op (mm, addmm, bmm, baddbmm, matmul, linear, _scaled_mm) with input dims ran kernels"
    gop, gsig, gid, gflops, gbytes = groups.op, groups.sig, groups.gid, groups.flops, groups.nbytes
    s.register(
        "_g",
        {
            "op_id": np.array(gop, np.int32),
            "sig_id": np.array(gsig, np.int32),
            "g": np.array(gid, np.int64),
            "flops": np.array(gflops),
            "nbytes": np.array(gbytes),
        },
    )
    agg = {
        int(g): (n, t, fl, by, first)
        for g, n, t, fl, by, first in s.q(
            "SELECT g.g, count(*), sum(i.busy)::BIGINT, avg(g.flops / i.busy / 1e3), avg(g.nbytes / i.busy / 1e3), "
            "min(i.inst) FROM _inst i JOIN _g g ON g.op_id = i.op_id AND g.sig_id = i.sig_id WHERE i.busy > 0 "
            "GROUP BY g.g"
        )
    }
    return sheet("GEMM", _gemm_rows(groups, agg)), None
