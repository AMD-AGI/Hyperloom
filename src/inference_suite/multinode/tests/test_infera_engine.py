# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The infera engine command writes DP attention as ``--attn-dp-size`` whichever spelling the role's args use."""

from __future__ import annotations

import re
import shlex

import pytest

from inference_suite.multinode.infera_engine import EngineHost, sglang_argv


def _argv(extra: str, tp: int = 8) -> list[str]:
    host = EngineHost("/models/x", tp, 30000, "10.0.0.2")
    return sglang_argv(host, shlex.split(extra))


@pytest.mark.parametrize(
    ("extra", "size"),
    [
        ("--enable-dp-attention", "8"),
        ("--enable-dp-attention --enable-dp-lm-head", "8"),
        ("--dp-size 8 --enable-dp-attention --enable-dp-lm-head", "8"),
        ("--enable-dp-attention --dp-size=4", "4"),
        ("--data-parallel-size 2 --enable-dp-attention", "2"),
        ("--dp 4 --dp-size 2 --enable-dp-attention", "2"),
        ("--enable-dp-attention --attn-dp-size 4", "4"),
        ("--enable-dp-attention --attention-data-parallel-size=4", "4"),
        ("--enable-dp-lm-head", "8"),
        ("--enable-dp-lm-head --attn-dp-size 2", "2"),
    ],
)
def test_dp_attention_is_one_attention_dp_size(extra, size):
    argv = _argv(extra)
    sizes = re.findall(r"--(?:attn-dp-size|attention-data-parallel-size)[= ](\d+)", " ".join(argv))
    assert sizes == [size]
    assert "--enable-dp-attention" not in argv and "--dp-size" not in argv and "--data-parallel-size" not in argv


@pytest.mark.parametrize("extra", ["--dp-size 2", "--mem-fraction-static 0.8", ""])
def test_args_without_dp_attention_get_no_attention_dp_size(extra):
    assert "--attn-dp-size" not in _argv(extra)


def test_a_plain_data_parallel_size_stays():
    argv = _argv("--dp-size 2")
    assert argv[argv.index("--dp-size") + 1] == "2"


def test_a_single_gpu_host_runs_no_attention_dp():
    argv = _argv("--enable-dp-attention --enable-dp-lm-head", tp=1)
    assert "--attn-dp-size" not in argv and "--enable-dp-attention" not in argv


def test_the_other_flags_keep_their_order():
    argv = _argv("--mem-fraction-static 0.8 --dp-size 8 --enable-dp-attention --chunked-prefill-size 8192")
    tail = argv[argv.index("--mem-fraction-static") :]
    assert tail[:4] == ["--mem-fraction-static", "0.8", "--chunked-prefill-size", "8192"]
    assert tail[4:6] == ["--attn-dp-size", "8"]
