# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The sweep's curve: throughput against interactivity, both arms, a point a concurrency.

Carried from Hyperloom 1.x's chart of a concurrency sweep. It reads a sweep's summary (``sweep.py``) and draws each
arm on the pair of axes the comparison's metric is read on:

- **the output throughput** (a fixed workload): each user's output throughput against each GPU's;
- **an interactivity** (an AgentX session, compared on the p50 of normalized interactivity): that interactivity
  against each chip's total token throughput.

An arm's points are joined in the order of their concurrencies, and a concurrency only one arm measured is drawn
hollow. Nothing is drawn without matplotlib, which this tree does not install, or when no point has both of its
axes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom_common.coerce import optional_positive_float

OUTPUT = "output_throughput"
#: The interactivities a comparison may be on, and what the chart calls each.
INTERACTIVITY = {"e2e_norm_intvty_p50": "P50", "e2e_norm_intvty_p90": "P90"}
AGENTX = "agentx"

XY = Callable[[Mapping[str, Any], float], "tuple[float, float] | None"]


def _interactivity_xy(key: str) -> XY:
    """An interactivity against the total token throughput of each chip."""

    def point_xy(point: Mapping[str, Any], tp_eff: float) -> tuple[float, float] | None:
        intvty = optional_positive_float(point.get(key))
        total = optional_positive_float(point.get("total_token_throughput"))
        if intvty is None or total is None:
            return None
        return intvty, total / tp_eff

    return point_xy


def _output_xy(point: Mapping[str, Any], tp_eff: float) -> tuple[float, float] | None:
    """The output throughput of each user against the output throughput of each GPU."""
    tput = optional_positive_float(point.get(OUTPUT))
    conc = optional_positive_float(point.get("conc"))
    if tput is None or conc is None:
        return None
    return tput / conc, tput / tp_eff


@dataclass(frozen=True)
class _Axes:
    """The pair of axes a metric is plotted on."""

    point_xy: XY
    x_label: str
    y_label: str


def metric_of(summary: Mapping[str, Any]) -> str:
    """The metric the sweep was compared on, as its summary recorded it; the output throughput when it names none."""
    return str((summary.get("summary") or {}).get("metric") or "").strip() or OUTPUT


def axes_for(metric: str, tp_eff: float) -> _Axes:
    """The pair of axes ``metric`` is read on. Any metric but the output throughput is read against interactivity:
    its own when it is one, else the p90."""
    if metric != OUTPUT:
        key = metric if metric in INTERACTIVITY else "e2e_norm_intvty_p90"
        return _Axes(
            point_xy=_interactivity_xy(key),
            x_label=f"{INTERACTIVITY[key]} Interactivity  (tok/s/user)",
            y_label=f"Token Throughput per Chip  (tok/s/chip, tp={int(tp_eff)})",
        )
    return _Axes(
        point_xy=_output_xy,
        x_label="Interactivity  (output_throughput / concurrency,  tok/s/user)",
        y_label=f"Efficiency  (output_throughput / tp={int(tp_eff)},  tok/s/GPU)",
    )


@dataclass(frozen=True)
class Options:
    """What the chart's title names, and the tensor-parallel size the per-chip axes divide by."""

    model_label: str = ""
    gpu_label: str = ""
    tp: int = 1
    isl: int = 0
    osl: int = 0


def render(summary: Mapping[str, Any], out_path: str | Path, options: Options = Options()) -> Path | None:
    """Draw the curve of a sweep's summary as a PNG at ``out_path``. Returns the path, or ``None`` when there is
    nothing to draw, no matplotlib, or the file cannot be written."""
    try:
        return _render(summary, Path(out_path), options)
    except (ImportError, OSError):
        return None


def arm_series(
    points: Sequence[Mapping[str, Any]], tp_eff: float, axes: _Axes
) -> tuple[list[float], list[float], list[float | None]]:
    """One arm's x, y and concurrency series on ``axes``, in the order of the concurrencies.

    A ladder is walked by concurrency, and interactivity need not fall as it rises, so sorting by x would join the
    points in an order nobody ran them in. A point with no concurrency sorts last, by x. A point that lacks one of
    its axes is left out, not drawn at zero.
    """
    rows: list[tuple[float | None, float, float]] = []
    for point in points:
        xy = axes.point_xy(point, tp_eff)
        if xy is not None:
            rows.append((optional_positive_float(point.get("conc")), xy[0], xy[1]))
    rows.sort(key=lambda row: (row[0] is None, row[0] or 0.0, row[1]))
    return [row[1] for row in rows], [row[2] for row in rows], [row[0] for row in rows]


def unpaired(concs: Sequence[float | None], other: Sequence[float | None]) -> list[bool]:
    """Which of ``concs`` the other arm has no plotted point for; nothing is unpaired against an empty arm."""
    if not other:
        return [False] * len(concs)
    return [conc is not None and conc not in other for conc in concs]


@dataclass(frozen=True)
class _Arm:
    """One arm's series and how it is drawn."""

    name: str
    xs: list[float]
    ys: list[float]
    concs: list[float | None]
    color: str
    marker: str
    label_dy: int


def _draw_arm(ax: Any, arm: _Arm, other_concs: Sequence[float | None], bg: str) -> bool:
    """Draw one arm, each point labelled with its concurrency; whether some point is hollow because the other arm
    lacks its concurrency."""
    xs, ys, concs, color, marker = arm.xs, arm.ys, arm.concs, arm.color, arm.marker
    if not xs:
        return False
    ax.plot(xs, ys, f"{marker}-", color=color, linewidth=2, markersize=6, label=arm.name)
    single = unpaired(concs, other_concs)
    if any(single):
        # Hollow: the same concurrency has no point on the other arm, so there is nothing to compare it with.
        ax.plot(
            [x for x, alone in zip(xs, single) if alone],
            [y for y, alone in zip(ys, single) if alone],
            marker,
            markersize=6,
            markerfacecolor=bg,
            markeredgecolor=color,
            markeredgewidth=1.5,
            linestyle="none",
        )
    for x, y, conc in zip(xs, ys, concs):
        text = "" if conc is None else f"c={conc:g}"
        ax.annotate(
            f"{text} {y:.0f}".strip(), (x, y), textcoords="offset points", xytext=(0, arm.label_dy), ha="center",
            fontsize=7, color=color,
        )  # fmt: skip
    return any(single)


def title(options: Options, agentic: bool) -> str:
    """The chart's title. A replay takes its request shapes from its corpus, so it names no sequence lengths."""
    parts = [options.model_label or "Model"]
    if options.gpu_label:
        parts.append(options.gpu_label)
    if agentic:
        parts.append("Agentic")
    elif options.isl or options.osl:
        parts.append(f"ISL={options.isl} OSL={options.osl}")
    return "Concurrency Sweep — Throughput vs Interactivity\n" + " | ".join(parts)


def _render(summary: Mapping[str, Any], out_path: Path, options: Options) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tp_eff = float(max(options.tp, 1))
    axes = axes_for(metric_of(summary), tp_eff)
    bx, by, bc = arm_series((summary.get("baseline") or {}).get("points") or [], tp_eff, axes)
    ox, oy, oc = arm_series((summary.get("optimized") or {}).get("points") or [], tp_eff, axes)
    if not bx and not ox:
        return None

    bg, fg, grid_c = "#000000", "#E6E6E6", "#3A3A3A"
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    some_alone = False
    for arm, other_concs in (
        (_Arm("baseline", bx, by, bc, "#FF4C4C", "o", 8), oc),
        (_Arm("optimized", ox, oy, oc, "#FF8C00", "s", -14), bc),
    ):
        some_alone = _draw_arm(ax, arm, other_concs, bg) or some_alone
    if some_alone:
        ax.plot(
            [], [], "o", markerfacecolor=bg, markeredgecolor=fg, markeredgewidth=1.5, linestyle="none",
            label="hollow: concurrency measured by one arm only",
        )  # fmt: skip

    ax.set_xlabel(axes.x_label, fontsize=10, color=fg)
    ax.set_ylabel(axes.y_label, fontsize=10, color=fg)
    ax.set_title(title(options, summary.get("benchmark_mode") == AGENTX), fontsize=11, color=fg)
    ax.grid(True, alpha=0.3, color=grid_c)
    ax.tick_params(colors=fg)
    for spine in ax.spines.values():
        spine.set_color(grid_c)
    legend = ax.legend(loc="upper right", fontsize=9, facecolor=bg, edgecolor=grid_c)
    for text in legend.get_texts():
        text.set_color(fg)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, format="png", facecolor=bg)
    plt.close(fig)
    return out_path


__all__ = ["Options", "arm_series", "axes_for", "metric_of", "render", "title", "unpaired"]
