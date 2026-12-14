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

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hyperloom_common.gpu_card import GpuCard
from hyperloom.roofline._carried import server_arg_value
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
#: The launch's flags that name its precision; the record keeps what the first launch said of each.
PRECISION_FLAGS = ("--quantization", "--dtype")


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
    target = ComputeTarget(
        card=card, num_gpus=int(tp or 1), precision_tag=rt.compute_precision_tag or precision or "bf16"
    )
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
        peak, mem, cmp, bound_kind = (
            made.decode_tok_per_s,
            made.decode_mem_tok_per_s,
            made.decode_cmp_tok_per_s,
            made.bound_kind,
        )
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
            # The card as it was read, whole: a ceiling for another launch of this session is worked out from it
            # where the card itself cannot be read (``kept_ceiling``).
            "card": dataclasses.asdict(card) if dataclasses.is_dataclass(card) else {},
            "model_path": str(model_path),
            # What the launch said of its precision: another launch that says the same has this ceiling.
            **{"launch_" + flag.strip("-"): server_arg_value(server_args, flag) for flag in PRECISION_FLAGS},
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
                    "name": op.name,
                    "flops": op.flops,
                    "bytes_moved": op.bytes_moved,
                    "ai": op.ai,
                    "time_s": op.time_s,
                    "bound": op.bound,
                    "pct_time": op.pct_time,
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


def kept_ceiling(record: Mapping[str, Any] | None, server_args: str) -> dict[str, Any]:
    """The ceiling of another launch of the session whose ceiling is ``record``: the same model, card and point,
    served with ``server_args``. A launch that names the precision the first one did has the same ceiling, and the
    record itself is returned. One that names another (``--quantization``, ``--dtype``) has a ceiling of its own,
    worked out from the card the record holds and the model's files; with either missing there is none, and the
    reason says so. Never raises."""
    record = dict(record or {})
    if not record.get("available"):
        return record or _none("the session has no ceiling")
    held = record.get("roofline_provenance") or {}
    if all(
        server_arg_value(server_args, flag) == str(held.get("launch_" + flag.strip("-")) or "")
        for flag in PRECISION_FLAGS
    ):
        return record
    try:
        return session_ceiling(
            str(held.get("model_path") or ""), card=GpuCard(**held["card"]), framework=str(held.get("runtime_framework") or ""),
            tp=int(held["runtime_tp"]), concurrency=int(held["effective_concurrency"]), isl=int(held["runtime_isl"]),
            osl=int(held["runtime_osl"]), server_args=server_args, precision=str(held.get("runtime_precision") or ""),
        )  # fmt: skip
    except Exception as error:  # noqa: BLE001 - a record from another version, or with no card: no ceiling
        return _none(
            f"the kept launch names another precision, and its ceiling could not be worked out ({type(error).__name__})"
        )


# -- the record as Hyperloom 1.x's reports show it ---------------------------------------------------------------------

#: The share of the ceiling 1.x's close-out names as the target.
TARGET_RATIO = 0.70
#: Relative tolerance for treating two modelled ceilings as the same ceiling.
_CEILING_REL_TOL = 0.01
_CEILING_LABEL = "Roofline ceiling"


def snapshot(
    record: Mapping[str, Any] | None, *, snapshot_id: int, ts: str, achieved: float | None, framework: str
) -> dict[str, Any]:
    """One side of the comparison, with the keys of 1.x's roofline snapshot: the ceiling of ``record``, the
    ``achieved`` throughput of the whole server, and the share of the ceiling it is. What 1.x reads from a trace
    (the shares of the GPU's time, the top bottleneck, the top kernel) is ``None``: 2.0 takes no trace."""
    record = record or {}
    there = bool(record.get("available"))
    reported, raw = within_pct(record if there else None, achieved)

    def side(key: str) -> float | None:
        value = record.get(key) if there else None
        return float(value) if isinstance(value, (int, float)) and value > 0 else None

    out: dict[str, Any] = {
        "snapshot_id": snapshot_id,
        "ts": ts or "",
        "framework": str(framework or ""),
        "kernel_roofline_path": "",
        "compute_pct": None,
        "idle_pct": None,
        "comm_pct": None,
        "memcpy_pct": None,
        "top_bottleneck": None,
        "top_kernel": None,
        "theoretical_peak_tok_per_sec": side("theoretical_peak_tok_per_sec"),
        "roofline_mem_ceiling_tok_per_sec": side("roofline_mem_ceiling_tok_per_sec"),
        "roofline_cmp_ceiling_tok_per_sec": side("roofline_cmp_ceiling_tok_per_sec"),
        "roofline_bound_kind": str(record.get("roofline_bound_kind") or "unknown") if there else "unknown",
        "throughput_unit": str(record.get("throughput_unit") or UNIT),
        "achieved_tok_per_sec": float(achieved) if achieved and achieved > 0 else None,
        "within_roofline_pct": reported,
        "gap_to_roofline_pct": None if reported is None else round(100.0 - reported, 2),
        "within_roofline_pct_uncapped": raw,
        "roofline_ceiling_exceeded": bool(raw is not None and raw > 100.0),
    }
    for key in ("roofline_provenance", "perfmodel_breakdown"):
        if there and key in record:
            out[key] = record[key]
    return out


def _ceiling_of(side: Mapping[str, Any]) -> float | None:
    peak = side.get("theoretical_peak_tok_per_sec")
    return float(peak) if isinstance(peak, (int, float)) and peak > 0 else None


def ceilings_comparable(baseline: Mapping[str, Any], latest: Mapping[str, Any]) -> bool:
    """Whether both sides were measured against the same ceiling (1.x's rule: within one percent, or one is missing)."""
    first, last = _ceiling_of(baseline), _ceiling_of(latest)
    if first is None or last is None:
        return True
    return abs(first - last) <= max(first, last) * _CEILING_REL_TOL


def _delta(latest: object, baseline: object) -> float | None:
    if not isinstance(latest, (int, float)) or not isinstance(baseline, (int, float)):
        return None
    return round(latest - baseline, 2)


def comparison(baseline: Mapping[str, Any], latest: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """1.x's ``roofline_comparison``: one snapshot, or the baseline's and the latest's with their differences. The
    shares of the ceiling are compared only against one shared ceiling."""
    if latest is None or latest.get("snapshot_id") == baseline.get("snapshot_id"):
        return {"mode": "single_snapshot", "baseline": dict(baseline), "latest": dict(baseline)}
    comparable = ceilings_comparable(baseline, latest)
    return {
        "mode": "before_after",
        "baseline": dict(baseline),
        "latest": dict(latest),
        "ceilings_comparable": comparable,
        "delta": {
            "compute_pct": None,
            "idle_pct": None,
            "comm_pct": None,
            "top_kernel_efficiency_pct": None,
            "within_roofline_pct": _delta(latest.get("within_roofline_pct"), baseline.get("within_roofline_pct"))
            if comparable
            else None,
            "gap_to_roofline_pct": _delta(latest.get("gap_to_roofline_pct"), baseline.get("gap_to_roofline_pct"))
            if comparable
            else None,
        },
    }


def progress(
    record: Mapping[str, Any] | None, trajectory: Sequence[Mapping[str, Any]], gain_pct: float | None
) -> dict[str, Any]:
    """1.x's ``close.roofline_progress``: how far the session got against its ceiling. ``trajectory`` is the
    throughput curve, the baseline first, then each kept change."""
    record = record or {}
    ceiling = record.get("theoretical_peak_tok_per_sec") if record.get("available") else None
    ceiling = float(ceiling) if isinstance(ceiling, (int, float)) and ceiling > 0 else None
    target = round(ceiling * TARGET_RATIO, 4) if ceiling else None
    points = [dict(point) for point in trajectory]
    best = float(points[-1]["tput"]) if points else 0.0
    return {
        "ceiling_tok_per_sec": ceiling,
        "target_tok_per_sec": target,
        "ceiling_ratio_target": TARGET_RATIO,
        "ceiling_available": ceiling is not None,
        "trajectory": points,
        "baseline_tput": float(points[0]["tput"]) if points else 0.0,
        "current_best_tput": best,
        "cumulative_gain_pct": round(float(gain_pct or 0.0), 4),
        "current_best_pct_of_ceiling": round(best / ceiling * 100.0, 4) if ceiling and best > 0 else None,
        "current_best_pct_of_target": round(best / target * 100.0, 4) if target and best > 0 else None,
        "roofline_failure_streak": 0,
        "latest_snapshot_id": None,
        "trajectory_incomplete": False,
    }


def _pct(value: object) -> str:
    return f"{float(value):.1f}%" if isinstance(value, (int, float)) else "—"


def _tput(value: object) -> str:
    return f"{float(value):,.1f} tok/s" if isinstance(value, (int, float)) and value > 0 else "—"


def _signed(value: object) -> str:
    return "—" if not isinstance(value, (int, float)) else f"{'+' if value > 0 else ''}{value:.1f}"


def comparison_lines(held: Mapping[str, Any]) -> list[str]:
    """The report's ``## Roofline Comparison`` section for a comparison: what the ceiling is, the ceiling (or both,
    when the kept launch has one of its own), and 1.x's table. The rows 1.x fills from a trace say so in one line
    and show no figure."""
    baseline, latest, delta = held.get("baseline") or {}, held.get("latest") or {}, held.get("delta") or {}
    single = held.get("mode") != "before_after"
    sides = [baseline] if single else [baseline, latest]
    kind = baseline.get("roofline_bound_kind")
    basis = f"{kind}-bound" if kind in ("memory", "compute") else "modelled"
    lines = [
        "",
        "## Roofline Comparison",
        "",
        f"The **{_CEILING_LABEL}** is the {basis} ceiling of the served model at this session's point: a bound on "
        "the output throughput worked out from the model's operators and the card, not a measurement. A real run "
        "stays under it. **Within roofline %** is the measured throughput over the ceiling, and **Gap to roofline "
        "%** is the rest. The shares of the GPU's time and the top kernel need a trace, which this session did not "
        "take.",
        "",
    ]
    first, last = _ceiling_of(baseline), _ceiling_of(latest)
    if not single and first is not None and last is not None and not held.get("ceilings_comparable", True):
        lines += [
            f"**{_CEILING_LABEL} (Base):** {first:,.1f} tok/s",
            f"**{_CEILING_LABEL} (Opt):** {last:,.1f} tok/s",
            "",
            "The kept launch names another precision than the one the campaign began with, so it has a ceiling of "
            "its own: each side's share is of its own ceiling, and the difference is not given.",
            "",
        ]
    elif first is not None or last is not None:
        lines += [f"**{_CEILING_LABEL}:** {(first if first is not None else last):,.1f} tok/s", ""]

    def row(label: str, cells: list[str], change: object = None) -> str:
        return f"| {label} | {' | '.join(cells if single else [*cells, _signed(change)])} |"

    lines += (
        ["| Metric | Value |", "|--------|-------|"]
        if single
        else ["| Metric | Base | Opt | Δ |", "|--------|------|-----|---|"]
    )
    lines += [
        row(label, ["—" for _ in sides])
        for label in ("Compute %", "Idle %", "Comm %", "Top bottleneck", "Top kernel efficiency")
    ]
    lines.append(row("Achieved output_throughput", [_tput(side.get("achieved_tok_per_sec")) for side in sides]))
    for label, key in (("Within roofline %", "within_roofline_pct"), ("Gap to roofline %", "gap_to_roofline_pct")):
        lines.append(row(label, [_pct(side.get(key)) for side in sides], delta.get(key)))
    over = [name for name, side in zip(("Base", "Opt"), sides) if side.get("roofline_ceiling_exceeded")]
    if over:
        lines.append(
            row("Within roofline % (uncapped)", [_pct(side.get("within_roofline_pct_uncapped")) for side in sides])
        )
        lines += [
            "",
            f"> **Ceiling model exceeded ({', '.join(over)}):** the measured throughput is above the modelled "
            "ceiling, so **Within roofline %** is capped at 100% and the gap at 0%. The ceiling is understated: "
            "check the precision and the card's figures behind it before reading these shares.",
        ]
    return lines


__all__ = [
    "MOST_OPS",
    "PRECISION_FLAGS",
    "TARGET_RATIO",
    "UNIT",
    "ceilings_comparable",
    "comparison",
    "comparison_lines",
    "kept_ceiling",
    "progress",
    "session_ceiling",
    "snapshot",
    "within_pct",
]
