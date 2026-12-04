# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The AgentX workload and grading blocks both prompts render."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Mapping

from hyperloom.common.agentx_workload import BACKEND_ENV, is_mlperf_backend
from hyperloom.common.agentx_objective import DECODE_SPEED_BELOW_ROOT, DECODE_SPEED_FLOOR_PCT, AgentXObjective
from hyperloom.common.perf_metric import is_agentx_mode
from hyperloom.inference_optimizer.grading import resolved_grading

# Percentiles rendered per axis, in order.
_RENDERED = ("p50", "p90", "p99")

# Reference docs surfaced only on AgentX runs. Gated here (keyed on the session's benchmark_mode, i.e.
# HYPERLOOM_AGENTX) rather than by an orchestration.md rule, so a synthetic run never lists a doc it should not act on.
AGENTX_ONLY_REFERENCES: frozenset[str] = frozenset({"agentx_serving", "speculative_decoding"})


def reference_out_of_mode(stem: str, benchmark_mode: str = "") -> bool:
    """Return whether an AgentX-only reference doc is out of scope for *benchmark_mode*.

    Only a concrete mode filters: an unscoped (``""``) render still lists every doc.
    """
    if stem not in AGENTX_ONLY_REFERENCES:
        return False
    return bool(str(benchmark_mode or "").strip()) and not is_agentx_mode(benchmark_mode)


def _shape_row(label: str, dist: Mapping[str, Any] | None) -> str:
    """Render one sequence-length distribution as ``p50 .. p90 .. p99``."""
    dist = dist or {}
    parts = [f"{p} {int(dist[p]):,}" for p in _RENDERED if isinstance(dist.get(p), (int, float))]
    return f"- {label}: " + ("   ".join(parts) if parts else "(not measured)")


def corpus_lines(shape: Mapping[str, Any] | None) -> list[str]:
    """Describe the agentic corpus a session replays, from ``SharedState.agentx_corpus_shape``; ``[]`` when unset."""
    # One renderer for both prompts so the corpus numbers are never two copies of the same literals. The shape is
    # seeded from the canonical corpus at bootstrap.
    if not shape:
        return []
    lines = [
        "**Workload: AgentX agentic trace replay.** The corpus fixes the request",
        "shape, so the ISL/OSL carried in state are inert placeholders.",
    ]
    loader = str(shape.get("corpus_loader") or "").strip()
    entries = shape.get("corpus_entries")
    duration = shape.get("duration_s")
    corpus = f"- corpus: {loader or 'agentic traces'}"
    if isinstance(entries, (int, float)) and entries:
        corpus += f", {int(entries)} traces"
    if isinstance(duration, (int, float)) and duration:
        corpus += f", {int(duration)}s window"
    lines.append(corpus)
    lines.append(_shape_row("input/req ", shape.get("isl")))
    lines.append(_shape_row("output/req", shape.get("osl")))
    hit = shape.get("prefix_cache_hit")
    if isinstance(hit, (int, float)) and hit:
        lines.append(f"- prefix cache hit ~{hit:.1%}, so prefill compute is far below the input count")
    return lines


def grading_lines(grading: Mapping[str, Any] | None = None, backend: str = "") -> list[str]:
    """Describe what an AgentX KEEP is decided on, from the session's recorded ``grading`` and ``agentx_backend``."""
    if is_mlperf_backend({BACKEND_ENV: backend}):
        return [
            "**Graded on output token throughput** — the MLPerf agentic harness replays a",
            "fixed trajectory set and publishes no per-request interactivity, so a KEEP is",
            "an output-throughput gain that holds the smoke accuracy of the baseline.",
        ]
    on_intvty, _ = resolved_grading(SimpleNamespace(grading=dict(grading or {}), framework="", benchmark_mode="agentx"))
    if not on_intvty:
        return [
            "**Graded on output token throughput** — this session was seeded on that axis,",
            "so a KEEP is an output-throughput gain; interactivity is measured, not graded.",
        ]
    objective = AgentXObjective.P50_INTERACTIVITY
    guards = " and ".join(f"{guard.name} (`{guard.metric}`)" for guard in objective.guards)
    return [
        "**Graded on E2E normalised interactivity P50** — the median of",
        "`OSL_i / E2EL_i` in tok/s/user. InferenceX ranks submissions on the P90 of the",
        "same family; the median is what Hyperloom decides KEEP on.",
        f"KEEP needs >=+{objective.bar_pct:g}% on it while {guards} each hold inside the noise band,",
        f"and P50 decode speed within {DECODE_SPEED_FLOOR_PCT:g}% of the baseline's (`{DECODE_SPEED_BELOW_ROOT}`).",
        "Anything short of all of them is REVERT. Output token throughput is still measured, and is",
        "neither the objective nor a guard.",
    ]


def agentx_session_lines(shape: Mapping[str, Any] | None, grading: Mapping[str, Any] | None, backend: str) -> list[str]:
    """The two blocks as one paragraph run, for the session context an orchestrator prompt opens with.

    The blank lines are the separators that run renders with; a prompt that lays the blocks out itself calls the
    two renderers.
    """
    return [
        "",
        *corpus_lines(shape),
        "",
        *grading_lines(grading, backend),
    ]
