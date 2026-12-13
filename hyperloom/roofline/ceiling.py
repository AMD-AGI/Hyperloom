# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session's ceiling: the record of the roofline for one model, one launch and one card.

``session_ceiling`` does what Hyperloom 1.x's ``compute_roofline_breakdown_from_state`` does for a text-serving
session, from what a 2.0 session knows at its start in place of 1.x's state: the per-operator model first, and
the two plain bounds (memory, compute) when that model cannot be made. The record has the names 1.x's roofline
snapshot gives the same figures, so a report written from it reads as 1.x's does.

A ceiling is a bound for the whole serving group, in output tokens a second, at the session's own operating
point. It is not measured, and a figure above it says the model of the operators is wrong, not that the server
is fast.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hyperloom.roofline.roofline_ceiling import (
    ComputeTarget,
    DecodeShape,
    _activation_kv_dtype_bytes,
    apply_runtime_dtype,
    compute_compute_bound_ceiling_tok_per_sec,
    compute_roofline_from_perfmodel,
    compute_theoretical_peak_output_tok_per_sec,
    resolve_compute_peak_provenance,
    resolve_runtime_dtype,
    select_peak_and_bound,
)
from hyperloom.roofline.roofline_model_meta import load_model_meta

UNIT = "tok/s"
#: The most operators a record lists, as 1.x's snapshot.
MOST_OPS = 64


def _none(why: str) -> dict[str, Any]:
    return {"available": False, "why": why}


def session_ceiling(
    model_path: str | Path,
    *,
    card: Any,
    framework: str,
    tp: int,
    concurrency: int,
    isl: int,
    osl: int,
    server_args: str = "",
    precision: str = "",
) -> dict[str, Any]:
    """The ceiling of a session that serves ``model_path`` on ``tp`` of ``card`` at ``concurrency``, ``isl`` tokens
    in and ``osl`` out, with the launch's ``server_args``. ``card`` is the machine's card as
    ``hyperloom_common.gpu_card`` describes it, or ``None``.

    Returns the record: ``available``, and with no ceiling ``why``. With one: ``theoretical_peak_tok_per_sec`` (the
    ceiling), its memory and compute sides, ``roofline_bound_kind`` (which side binds), ``throughput_unit``,
    ``roofline_provenance`` (what it was computed from) and, when the per-operator model made it,
    ``perfmodel_breakdown``. Never raises for a model or a card it cannot read."""
    if card is None or not getattr(card, "memory_bandwidth_gbps", None):
        # Without the memory side, the compute side alone would pass a memory-bound run off as compute-bound.
        return _none("the card's memory bandwidth could not be read on this machine")
    if int(isl or 0) <= 0 or int(osl or 0) <= 0:
        return _none("the workload names no sequence lengths, and the ceiling is for one decode shape")
    try:
        meta = load_model_meta(model_path, precision_hint=precision)
    except Exception as error:  # noqa: BLE001 - a model's files that cannot be read give no ceiling, and no failure
        return _none(f"the model's files could not be read ({type(error).__name__}: {error})")
    if meta is None:
        return _none("the model's config and the size of its weights could not be read from its directory")
    # Rescale weights to the dtype the run actually read.
    rt = resolve_runtime_dtype(server_args, meta)
    meta = apply_runtime_dtype(meta, rt)
    target = ComputeTarget(card=card, num_gpus=int(tp or 1), precision_tag=rt.compute_precision_tag or precision or "bf16")
    shape = DecodeShape(isl=int(isl), osl=int(osl), concurrency=int(concurrency or 1))
    mem = compute_theoretical_peak_output_tok_per_sec(
        meta, shape, card=target.card, num_gpus=target.num_gpus, kv_dtype_bytes=_activation_kv_dtype_bytes(meta)
    )
    cmp = compute_compute_bound_ceiling_tok_per_sec(
        target,
        active_weight_bytes=meta.active_weight_bytes,
        weight_bytes=meta.weight_bytes,
        weight_dtype_bytes=meta.weight_dtype_bytes,
    )
    if mem <= 0 and cmp <= 0:
        return _none("neither the memory bound nor the compute bound could be worked out for this model and card")
    peak, bound_kind = select_peak_and_bound(mem, cmp)
    # Prefer the bottom-up per-operator peak; the two plain bounds are the fallback.
    made = compute_roofline_from_perfmodel(meta=meta, target=target, shape=shape)
    by_operators = made is not None and made.decode_tok_per_s > 0
    if by_operators:
        peak, mem, cmp, bound_kind = made.decode_tok_per_s, made.decode_mem_tok_per_s, made.decode_cmp_tok_per_s, made.bound_kind
    record: dict[str, Any] = {
        "available": True,
        "throughput_unit": UNIT,
        "theoretical_peak_tok_per_sec": peak,
        "roofline_mem_ceiling_tok_per_sec": mem,
        "roofline_cmp_ceiling_tok_per_sec": cmp,
        "roofline_bound_kind": bound_kind,
        "roofline_provenance": {
            "formula": "perfmodel" if by_operators else "legacy",
            **resolve_compute_peak_provenance(target),
            "memory_bandwidth_gbps": card.memory_bandwidth_gbps,
            "card": {"name": getattr(card, "name", ""), "gfx": getattr(card, "gfx", "")},
            "runtime_weight_dtype": rt.weight_dtype_tag,
            "runtime_weight_dtype_bytes": rt.weight_dtype_bytes,
            "runtime_activation_dtype_bytes": rt.activation_dtype_bytes,
            "quantization": rt.quantization,
            "dtype_source": rt.source,
            "effective_concurrency": shape.concurrency,
            "runtime_tp": target.num_gpus,
            "runtime_isl": shape.isl,
            "runtime_osl": shape.osl,
            "runtime_precision": precision,
            "runtime_framework": framework,
        },
    }
    if by_operators:
        record["perfmodel_breakdown"] = {
            "decode_tok_per_s": made.decode_tok_per_s,
            "prefill_tok_per_s": made.prefill_tok_per_s,
            "decode_mem_tok_per_s": made.decode_mem_tok_per_s,
            "decode_cmp_tok_per_s": made.decode_cmp_tok_per_s,
            "bound_kind": made.bound_kind,
            "hbm_bw_gbps": made.hbm_bw_gbps,
            "peak_tflops": made.peak_tflops,
            "ops": [
                {
                    "name": op.name, "flops": op.flops, "bytes_moved": op.bytes_moved, "ai": op.ai,
                    "time_s": op.time_s, "bound": op.bound, "pct_time": op.pct_time,
                }
                for op in made.ops[:MOST_OPS]
            ],  # fmt: skip
        }
    return record


def within_pct(record: Mapping[str, Any] | None, achieved: float | None) -> tuple[float | None, float | None]:
    """``achieved`` as a share of the record's ceiling, in percent: as reported (at most 100) and as it is. Both
    ``None`` with no ceiling or no figure. 1.x's rule (``within_roofline_pct``)."""
    peak = float((record or {}).get("theoretical_peak_tok_per_sec") or 0.0)
    if peak <= 0 or not achieved or achieved <= 0:
        return None, None
    raw = round(float(achieved) / peak * 100.0, 2)
    return min(raw, 100.0), raw


__all__ = ["MOST_OPS", "UNIT", "session_ceiling", "within_pct"]
