# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A direction's optional ``ops``: the op names it targets, as the host's profile names them, kept wherever the
direction goes."""

from __future__ import annotations

from arbor import directions
from arbor.directions import mapgen


def _line(*entries) -> str:
    import json

    return "DIRECTIONS: " + json.dumps(list(entries))


def test_ops_are_read_deduplicated_and_optional():
    p = directions.parse_agent_lines(
        _line(
            {
                "id": "m-qknorm-rope",
                "kind": "increment",
                "title": "Fuse q/k-norm and RoPE",
                "rank": 1,
                "ops": ["aten::rms_norm", " aten::rms_norm ", "rotary_embedding"],
            },
            {"id": "m-attn", "kind": "increment", "title": "Unified attention", "rank": 2},
        )
    )
    assert p.errors == []
    by = {e["id"]: e for e in p.new_map}
    assert by["m-qknorm-rope"]["ops"] == ["aten::rms_norm", "rotary_embedding"]
    assert "ops" not in by["m-attn"]


def test_an_op_that_is_not_a_name_is_refused():
    p = directions.parse_agent_lines(_line({"id": "m-x", "kind": "increment", "title": "X", "ops": ["gemm", 3]}))
    assert p.new_map is None and any("ops 3" in e for e in p.errors)


def test_ops_travel_with_a_share():
    p = directions.parse_agent_lines(
        _line(
            {"id": "m-a", "kind": "increment", "title": "A", "rank": 1, "ops": ["moe_gemm"]},
            {"id": "m-b", "kind": "increment", "title": "B", "rank": 2, "ops": ["attention"]},
        )
    )
    shares = directions.split(p.new_map, 2)
    assert sorted(e["ops"][0] for share in shares for e in share) == ["attention", "moe_gemm"]


def test_a_generated_map_gives_each_direction_its_familys_ops():
    profile = {
        "unit": "percent",
        "source": "PRELUDE",
        "shares": {
            "fused_moe_kernel": 40.0,
            "moe_align_block_size": 5.0,
            "flash_attn_decode": 30.0,
            "nccl_all_reduce": 10.0,
        },
    }
    dirs, _ = mapgen.generate(profile)
    with_ops = [d for d in dirs if d.get("ops")]
    assert with_ops and all(set(d["ops"]) <= set(profile["shares"]) for d in with_ops)
    assert {op for d in dirs for op in d.get("ops", [])} <= set(profile["shares"])
