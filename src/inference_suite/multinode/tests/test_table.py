# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The PD default table composes the per-role launch for a model and refuses models it has no row for."""

from __future__ import annotations

import pytest

from inference_suite.frameworks import Framework
from inference_suite.multinode.engines import compose_pd_table
from inference_suite.multinode.table import SGLANG_TABLE, RoleShape, TableError, TableQuery, _rows, compose_sglang


def test_qwen35_matches_the_hyperloom_baseline() -> None:
    """The per-role args Hyperloom's ``baseline_args.py`` composed for Qwen3.5-397B-A17B-FP8 at TP 8."""
    hit = compose_sglang(TableQuery("Qwen3.5-397B-A17B-FP8", RoleShape(8), RoleShape(8)))
    graph = [str(n) for n in range(1, 129)]
    base = [
        *("--decode-log-interval", "1000", "--log-level", "warning", "--watchdog-timeout", "3600"),
        *("--load-balance-method", "round_robin", "--kv-cache-dtype", "fp8_e4m3", "--attention-backend", "aiter"),
        *("--disaggregation-transfer-backend", "mori", "--moe-dense-tp-size", "1"),
    ]
    assert list(hit.prefill.args) == [
        *("--tp-size", "8", *base, "--mem-fraction-static", "0.8", "--max-running-requests", "128"),
        *("--chunked-prefill-size", "262144", "--cuda-graph-bs", *graph, "--disable-radix-cache"),
    ]
    assert list(hit.decode.args) == [
        *("--tp-size", "8", *base, "--mem-fraction-static", "0.85", "--max-running-requests", "128"),
        *("--cuda-graph-bs", *graph, "--prefill-round-robin-balance"),
    ]


def test_dp_attention_is_the_attention_dp_size() -> None:
    hit = compose_sglang(TableQuery("DeepSeek-R1", RoleShape(8, dp=True), RoleShape(16, dp=True)))

    for role, size in ((hit.prefill, "8"), (hit.decode, "16")):
        args = list(role.args)
        assert args[args.index("--attn-dp-size") + 1] == size
        assert args.count("--attn-dp-size") == 1
        assert "--enable-dp-lm-head" in args
        assert "--dp-size" not in args and "--enable-dp-attention" not in args


def test_no_row_composes_a_flag_sglang_removed() -> None:
    names = [key for key in _rows(SGLANG_TABLE) if not key.startswith("_")]
    for name in names:
        for shape in (RoleShape(8), RoleShape(8, ep=True), RoleShape(8, dp=True), RoleShape(8, ep=True, dp=True)):
            hit = compose_sglang(TableQuery(name, shape, shape))
            for role in (hit.prefill, hit.decode):
                assert not {"--enable-dp-attention", "--disable-cuda-graph"} & set(role.args), (name, shape)


def test_unknown_model_is_refused() -> None:
    with pytest.raises(TableError, match="no row"):
        compose_sglang(TableQuery("NoSuchModel", RoleShape(8), RoleShape(8)))


def test_agentic_keeps_the_prefill_radix_cache() -> None:
    hit = compose_sglang(TableQuery("DeepSeek-R1", RoleShape(8), RoleShape(8), agentic=True))
    assert "--disable-radix-cache" not in hit.prefill.args


def test_a_launch_composes_the_rows_of_its_framework_and_only_a_framework_member_has_rows() -> None:
    query = TableQuery("Qwen3.5-397B-A17B-FP8", RoleShape(8), RoleShape(8))

    assert compose_pd_table(Framework.SGLANG, query) == compose_sglang(query)
    with pytest.raises(TableError, match="no atom row Qwen3.5-397B-A17B-FP8"):
        compose_pd_table(Framework.ATOM, query)
    with pytest.raises(TableError, match="the PD table has no vllm rows"):
        compose_pd_table(Framework.VLLM, query)
    with pytest.raises(AttributeError):
        compose_pd_table("sglang", query)
