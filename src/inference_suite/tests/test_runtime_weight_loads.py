# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How many weight loads a launch runs, counted only where its flags and its checkpoint settle it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inference_suite.runtime.weight_loads import weight_loads

_SGLANG = ("python", "-m", "sglang.launch_server", "--tp", "8")


def _checkpoint(root: Path, name: str, architecture: str) -> str:
    path = root / name
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"architectures": [architecture]}), encoding="utf-8")
    return str(path)


@pytest.fixture
def deepseek_v4(tmp_path) -> str:
    return _checkpoint(tmp_path, "dsv4", "DeepseekV4ForCausalLM")


def test_a_launch_without_a_draft_runs_one_load(deepseek_v4) -> None:
    assert weight_loads(_SGLANG, deepseek_v4) == 1
    assert weight_loads((*_SGLANG, "--speculative-algorithm", "NONE"), deepseek_v4) == 1


@pytest.mark.parametrize("algorithm", ["NGRAM", "ngram", "UNO"])
def test_an_algorithm_that_builds_no_draft_runner_runs_one_load(deepseek_v4, algorithm) -> None:
    assert weight_loads((*_SGLANG, "--speculative-algorithm", algorithm), deepseek_v4) == 1


@pytest.mark.parametrize(
    "flags",
    [
        ("--speculative-algorithm", "EAGLE"),
        ("--speculative_algorithm=NEXTN",),
        ("--speculative-algo", "EAGLE"),
        ("--speculative-algo=eagle3",),
        ("--speculative-al", "STANDALONE"),
        ("--speculative-algorithm", "NONE", "--speculative-algo", "EAGLE"),
    ],
)
def test_every_spelling_of_the_flag_counts_the_draft(deepseek_v4, flags) -> None:
    assert weight_loads((*_SGLANG, *flags, "--speculative-eagle-topk", "1"), deepseek_v4) == 2


def test_deepseek_v4_built_in_mtp_waits_for_its_draft_load(deepseek_v4) -> None:
    flags = ("--speculative-algorithm", "EAGLE", "--speculative-eagle-topk", "1", "--speculative-num-steps", "3")
    assert weight_loads((*_SGLANG, *flags), deepseek_v4) == 2, "the measured case: target, then one draft load"


def test_multi_layer_eagle_runs_one_draft_load_per_step(deepseek_v4) -> None:
    flags = ("--speculative-algorithm", "EAGLE", "--enable-multi-layer-eagle", "--speculative-num-steps", "3")
    assert weight_loads((*_SGLANG, *flags), deepseek_v4) == 4
    abbreviated = ("--speculative-algo", "NEXTN", "--enable-multi", "--speculative-num-steps=3")
    assert weight_loads((*_SGLANG, *abbreviated), deepseek_v4) == 4, "argparse takes any unambiguous prefix"
    assert (
        weight_loads((*_SGLANG, "--speculative-algo", "EAGLE3", "--enable-m", "--speculative-num-s", "2"), deepseek_v4)
        == 3
    )


@pytest.mark.parametrize(
    "flags",
    [
        ("--speculative-algorithm", "EAGLE", "--enable-multi-layer-eagle"),
        (
            "--speculative-algorithm",
            "EAGLE",
            "--enable-multi-layer-eagle",
            "--speculative-num-steps",
            "3",
            "--speculative-ad",
        ),
    ],
)
def test_multi_layer_eagle_with_no_known_step_count_reads_until_ready(deepseek_v4, flags) -> None:
    assert weight_loads((*_SGLANG, *flags), deepseek_v4) is None


@pytest.mark.parametrize("architecture", ["MiMoV2ForCausalLM", "Step3p5ForCausalLM", "GigaChat35ForCausalLM"])
def test_a_model_sglang_turns_multi_layer_by_architecture_reads_until_ready(tmp_path, architecture) -> None:
    model = _checkpoint(tmp_path, "model", architecture)
    assert weight_loads((*_SGLANG, "--speculative-algorithm", "EAGLE"), model) is None
    assert weight_loads((*_SGLANG, "--speculative-algorithm", "NEXTN"), model) is None
    assert weight_loads((*_SGLANG, "--speculative-algorithm", "NGRAM"), model) == 1


def test_an_unreadable_checkpoint_config_reads_until_ready(tmp_path) -> None:
    assert weight_loads((*_SGLANG, "--speculative-algorithm", "EAGLE"), str(tmp_path / "missing")) is None
    assert weight_loads((*_SGLANG, "--speculative-algorithm", "STANDALONE"), str(tmp_path / "missing")) == 2


def test_a_draft_sglang_runs_as_frozen_kv_mtp_or_cannot_read_reads_until_ready(tmp_path, deepseek_v4) -> None:
    gemma = _checkpoint(tmp_path, "gemma", "Gemma4AssistantForCausalLM")
    nextn = _checkpoint(tmp_path, "nextn", "DeepseekV3ForCausalLMNextN")
    eagle = (*_SGLANG, "--speculative-algorithm", "EAGLE")
    assert weight_loads((*eagle, "--speculative-draft-model-path", gemma), deepseek_v4) is None
    assert weight_loads((*eagle, "--speculative-draft-model", "org/Remote-NextN"), deepseek_v4) is None
    assert weight_loads((*eagle, "--speculative-draft-model-path", nextn), deepseek_v4) == 2


@pytest.mark.parametrize(
    "flags",
    [
        ("--speculative-algorithm", "DSPARK"),
        ("--speculative-algorithm=dspark",),
        ("--speculative-algo", "DSPARK", "--speculative-dspark-block-size", "5"),
        ("--speculative_algorithm", "DSPARK", "--speculative_dspark_block_size=8", "--speculative-num-steps", "4"),
    ],
)
def test_dspark_runs_one_draft_load_whatever_its_speculative_flags(deepseek_v4, flags) -> None:
    assert weight_loads((*_SGLANG, *flags), deepseek_v4) == 2


def test_the_measured_dspark_launch_stops_after_its_draft_load(tmp_path) -> None:
    flash = _checkpoint(tmp_path, "dsv4-flash", "DeepseekV4ForCausalLM")
    argv = (
        "python",
        "-m",
        "sglang.launch_server",
        "--model-path",
        flash,
        "--tp",
        "2",
        "--speculative-algorithm",
        "DSPARK",
        "--speculative-dspark-block-size",
        "5",
    )
    assert weight_loads(argv, flash) == 2, "the measured case: target, then the DSpark draft, on every rank"


@pytest.mark.parametrize("algorithm", ["DFLASH", "MY_PLUGIN"])
def test_an_algorithm_whose_runners_are_not_known_reads_until_ready(deepseek_v4, algorithm) -> None:
    assert weight_loads((*_SGLANG, "--speculative-algorithm", algorithm), deepseek_v4) is None


def test_a_launch_that_takes_its_flags_from_a_config_file_reads_until_ready(deepseek_v4) -> None:
    assert weight_loads((*_SGLANG, "--config", "server.yaml"), deepseek_v4) is None
