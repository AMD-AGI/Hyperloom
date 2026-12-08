# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The attention TP shard forge-fuse stamps into its harness comes from the session's attention DP size."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hyperloom.inference_optimizer import roofline_ceiling
from hyperloom.orchestrator.kernel._forge_lane_budget import _fusion_attn_tp_size


def _attn_tp(monkeypatch: pytest.MonkeyPatch, server_args: str, tp: int = 8) -> int:
    monkeypatch.setattr(
        roofline_ceiling, "resolve_runtime_workload", lambda state, arm: SimpleNamespace(server_args=server_args)
    )
    return _fusion_attn_tp_size(SimpleNamespace(), tp=tp)


@pytest.mark.parametrize(
    ("server_args", "attn_tp"),
    [
        ("--mem-fraction-static 0.8", 8),
        ("--attn-dp-size 8", 1),
        ("--attn-dp-size 2", 4),
        ("--attn-dp-size=4", 2),
        ("--attention-data-parallel-size 4", 2),
        ("--enable-dp-lm-head", 8),
        ("--enable-dp-lm-head --attn-dp-size 2", 4),
        ("--attn-dp-size 1", 8),
        ("--enable-dp-attention --data-parallel-size 4", 2),
        ("--enable-dp-attention --dp-size=2", 4),
        ("--enable-dp-attention", 1),
    ],
)
def test_the_attention_tp_shard_is_tp_over_the_attention_dp_size(monkeypatch, server_args, attn_tp):
    assert _attn_tp(monkeypatch, server_args) == attn_tp
