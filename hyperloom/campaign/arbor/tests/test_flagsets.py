# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.execute.flagsets: a campaign's server flags and environment as maps, and their three-way merge."""

from __future__ import annotations

from arbor.execute.flagsets import (
    FlagConflict,
    flags_from_workspace,
    flags_to_workspace,
    merge_flag_sets,
    merge_flags,
    parse_server_flags,
    render_server_flags,
    workspace_from_session,
)


def test_flag_merges():
    base = {"--max-num-seqs": "8", "--block-size": "64"}
    assert merge_flags(base, {**base, "--max-num-seqs": "16"}, {**base, "--enable-x": True}) == {
        "--block-size": "64",
        "--enable-x": True,
        "--max-num-seqs": "16",
    }
    assert merge_flags(base, {**base, "--block-size": "32"}, {**base, "--block-size": "32"})["--block-size"] == "32"
    gone = merge_flags(base, base, {"--max-num-seqs": "8"})
    assert gone == {"--max-num-seqs": "8"}
    assert merge_flags(base, {**base, "--block-size": "32"}, {**base, "--block-size": "128"}) == FlagConflict(
        ("--block-size",)
    )
    sets = merge_flag_sets(
        {"server_env": {"A": "1"}}, {"server_env": {"A": "2"}}, {"server_env": {"A": "3"}, "server_flags": {"--x": "1"}}
    )
    assert sets == FlagConflict(("server_env.A",))


def test_server_flags_round_trip_through_maps():
    text = (
        "--tokenizer-mode hf --language-model-only --dtype bfloat16 --max-num-seqs 128 "
        '--compilation-config \'{"cudagraph_mode": "FULL_AND_PIECEWISE"}\' --gpu-memory-utilization=0.90'
    )
    m = parse_server_flags(text)
    assert m["--language-model-only"] is True and m["--gpu-memory-utilization"] == "0.90"
    assert m["--compilation-config"] == '{"cudagraph_mode": "FULL_AND_PIECEWISE"}'
    assert parse_server_flags(render_server_flags(m)) == m
    ws = {"server_env": {"VLLM_ROCM_USE_AITER": 1}, "server_flags": text}
    assert flags_from_workspace(flags_to_workspace(flags_from_workspace(ws))) == flags_from_workspace(ws)
    assert flags_from_workspace(ws)["server_env"] == {"VLLM_ROCM_USE_AITER": "1"}


def test_a_sessions_workspace_config_reads_in_either_shape():
    bare = {"server_env": {"A": "1"}, "server_flags": "--tp 4"}
    # The driver's mirror (arbor/cluster/handoff.py) wraps it.
    wrapped = {"workspace_config": bare, "seed_digest": "d", "job": "7", "at": 1.0}
    assert workspace_from_session(bare) == bare
    assert workspace_from_session(wrapped) == bare
    assert flags_from_workspace(workspace_from_session(wrapped))["server_env"] == {"A": "1"}
    for junk in (None, [], {}, {"workspace_config": None}, {"job": "7"}):
        assert workspace_from_session(junk) is None
