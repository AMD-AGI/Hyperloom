# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The operator's layer on a base launch: what its words alone refuse, how it is laid over the base and the launches
its source publishes per concurrency, and what the resolved base refuses of it."""

from __future__ import annotations

from dataclasses import replace

import pytest

from hyperloom.common.launch_credentials import redact_credential_env
from hyperloom.inference_optimizer.operator_layer import (
    OperatorLayerRefused,
    operator_env,
    operator_server_args,
    with_operator_layer,
)
from hyperloom.measure.tests.bundle_factory import base_launch
from inference_suite.contracts import GoldenAcceptance, GoldenCurve, Redacted, SourcePointLaunch

GOLDEN = GoldenAcceptance(
    value=3.48,
    method="match-expected",
    token_mode="real-draft-token",
    spec_method="EAGLE",
    draft_length=3,
    curve=GoldenCurve(repo="https://github.com/org/curves", commit="e" * 40, path="al.json", sha256="f" * 64),
    draft_model="lmsys/draft",
    args=("--speculative-algorithm", "EAGLE"),
    env={"SGLANG_SIMULATE_ACC_METHOD": "match-expected"},
)


def test_server_args_are_kept_one_flag_each_the_last_value_winning() -> None:
    args = operator_server_args("sglang", "--kv-cache-dtype fp8 --enable-torch-compile --kv-cache-dtype=fp8_e4m3")

    assert args == "--kv-cache-dtype=fp8_e4m3 --enable-torch-compile"


@pytest.mark.parametrize(
    ("framework", "server_args", "named"),
    [
        ("vllm", "--enforce-eager; rm -rf /", "--server-args contains shell control characters"),
        ("vllm", "serve --enforce-eager", "--server-args must be argv-like flags"),
        ("vllm", "--api-key sk-live", "--server-args passes a credential in --api-key"),
        ("vllm", "--api-key=sk-live", "--server-args passes a credential in --api-key"),
        ("vllm", "--tensor-parallel-size 4", "--server-args sets --tensor-parallel-size, the topology"),
        ("sglang", "--tp 4 --ep-size=2", "--server-args sets --ep-size, --tp, the topology"),
    ],
    ids=["shell", "bare-word", "credential", "credential-joined", "tp", "tp-and-ep"],
)
def test_server_args_no_base_may_take_are_refused_naming_the_option(
    framework: str, server_args: str, named: str
) -> None:
    with pytest.raises(ValueError, match=named) as refused:
        operator_server_args(framework, server_args)

    assert "sk-live" not in str(refused.value)


def test_extra_env_entries_are_split_at_their_first_equals_sign() -> None:
    assert operator_env(["SGLANG_USE_AITER=1", "EMPTY=", "OPTS=a=b"]) == {
        "SGLANG_USE_AITER": "1",
        "EMPTY": "",
        "OPTS": "a=b",
    }


@pytest.mark.parametrize(
    ("entry", "named"),
    [
        ("SGLANG_USE_AITER", "--extra-env takes NAME=VALUE, got 'SGLANG_USE_AITER'"),
        ("1BAD=1", "--extra-env takes NAME=VALUE, got '1BAD'"),
        ("TP=4", "--extra-env sets TP, which the session or the runner owns"),
        ("LD_PRELOAD=/lib/hook.so", "--extra-env sets LD_PRELOAD"),
        ("NOTE=ghp_" + "a" * 36, "--extra-env gives NOTE a value that reads as a credential"),
    ],
    ids=["no-equals", "bad-name", "workload-key", "loader", "secret-value"],
)
def test_extra_env_no_base_may_take_is_refused_naming_the_option(entry: str, named: str) -> None:
    with pytest.raises(ValueError, match=named) as refused:
        operator_env([entry])

    assert "ghp_" not in str(refused.value)


def test_a_flag_of_the_layer_replaces_the_bases_and_the_rest_are_appended() -> None:
    base = base_launch()
    assert ("--mem-fraction-static", "0.8") == base.args[1:3] and base.env == {"SGLANG_USE_AITER": "1"}

    laid = with_operator_layer(
        base, "--mem_fraction_static=0.5 --kv-cache-dtype fp8_e4m3", {"SGLANG_USE_AITER": "0", "NCCL_IB_GID_INDEX": "3"}
    )

    assert laid.args == (
        "--trust-remote-code",
        "--tensor-parallel-size",
        "1",
        "--mem_fraction_static",
        "0.5",
        "--kv-cache-dtype",
        "fp8_e4m3",
    )
    assert laid.env == {"SGLANG_USE_AITER": "0", "NCCL_IB_GID_INDEX": "3"}
    assert laid.source == base.source and laid.topology == base.topology
    assert laid.digest() != base.digest()
    assert laid.warnings[:-1] == base.warnings
    assert "--server-args --mem_fraction_static=0.5 --kv-cache-dtype fp8_e4m3" in laid.warnings[-1]
    assert "--extra-env NCCL_IB_GID_INDEX=3 SGLANG_USE_AITER=0" in laid.warnings[-1]


def test_the_same_layer_gives_the_same_digest_and_an_empty_one_leaves_the_base_as_it_is() -> None:
    base = base_launch()
    layer = ("--kv-cache-dtype fp8_e4m3", {"NCCL_IB_GID_INDEX": "3"})

    assert with_operator_layer(base, *layer).digest() == with_operator_layer(base, *layer).digest()
    assert with_operator_layer(base, "", {}) is base


def test_the_launch_the_source_publishes_at_each_concurrency_takes_the_layer_but_no_credential() -> None:
    base = base_launch()
    launches = (
        SourcePointLaunch(4, ("--tensor-parallel-size", "1", "--cuda-graph-max-bs", "4"), {"A": "at-4"}),
        SourcePointLaunch(64, ("--tensor-parallel-size", "1", "--cuda-graph-max-bs", "64"), {"A": "at-64"}),
    )
    base = replace(base, point=replace(base.point, source_concs=(4, 64), source_launches=launches))

    laid = with_operator_layer(base, "--cuda-graph-max-bs 16", {"A": "operator", "HF_TOKEN": "hf_value"})

    for launch in laid.point.source_launches:
        assert launch.args == ("--tensor-parallel-size", "1", "--cuda-graph-max-bs", "16")
        assert launch.env == {"A": "operator"}
    frozen = redact_credential_env(laid)
    assert isinstance(frozen.env["HF_TOKEN"], Redacted) and "hf_value" not in str(frozen.to_document())
    assert "HF_TOKEN" in laid.warnings[-1] and "hf_value" not in laid.warnings[-1]


@pytest.mark.parametrize(
    ("server_args", "env", "named"),
    [
        ("--port 9000", {}, "--server-args sets --port, which the runner sets on every round"),
        ("--enable-metrics", {}, "--server-args sets --enable-metrics, which the runner sets on every round"),
        ("--model-path /other", {}, "--server-args sets --model-path, which the runner sets on every round"),
        ("", {"HIP_VISIBLE_DEVICES": "0"}, "--extra-env sets HIP_VISIBLE_DEVICES, which the runner sets"),
    ],
    ids=["port", "metrics", "model", "device-mask"],
)
def test_a_layer_that_sets_what_the_runner_owns_is_refused_naming_the_option(
    server_args: str, env: dict[str, str], named: str
) -> None:
    with pytest.raises(OperatorLayerRefused, match=named):
        with_operator_layer(base_launch(), server_args, env)


def test_a_layer_that_sets_what_the_golden_layer_owns_is_refused_only_on_a_base_that_has_one() -> None:
    base = base_launch()
    layer = ("--speculative-num-steps 3", {"SGLANG_SIMULATE_ACC_LEN": "2"})

    assert "--speculative-num-steps" in with_operator_layer(base, *layer).args
    with pytest.raises(
        OperatorLayerRefused,
        match="--server-args sets --speculative-num-steps and --extra-env sets SGLANG_SIMULATE_ACC_LEN, which the"
        " base's golden layer owns",
    ):
        with_operator_layer(replace(base, golden_al=GOLDEN), *layer)
