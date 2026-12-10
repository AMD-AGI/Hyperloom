# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Data schemas for experiment tracking."""

from __future__ import annotations

from dataclasses import dataclass, field

EXPERIMENT_RUNNING = "running"
EXPERIMENT_COMPLETED = "completed"
EXPERIMENT_INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class CampaignSegment:
    """Where an experiment sits in a campaign; the empty segment is a standalone experiment."""

    campaign_id: str = ""
    segment_index: int = 0
    parent_experiment_id: str = ""


@dataclass
class Experiment:
    """A complete development experiment spanning multiple iterations."""

    experiment_id: str
    baseline_wall_ms: float | None = None
    campaign_id: str = ""
    segment_index: int = 0
    parent_experiment_id: str = ""
    status: str = ""
    started_at: str = ""
    iteration_count: int = 0

    # NEW: total LLM token spend for the whole run, summed from terminal
    # provider usage records (see agent_backends/usage.py). Canonical
    # keys: input_tokens / output_tokens / cache_creation_input_tokens /
    # cache_read_input_tokens / total_cost_usd / cost_available / cost_source /
    # calls. Empty until the loop finishes (or when no agent ran), so an external
    # caller can distinguish unavailable provider pricing from a real zero cost.
    llm_usage: dict = field(default_factory=dict)

    # Remote experience KB observability for forge-loop: selected warm-start
    # solution, apply outcome, write-back reason, and written slugs.
    kb_experience: dict = field(default_factory=dict)
    # Last validated KEEP committed by forge-loop. This is persisted before
    # post-KEEP profiling so an external timeout owner can recover the best
    # source and measurements even when the loop never writes its final result.
    checkpoint: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> Experiment:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
