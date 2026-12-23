# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``real_acceptance``: a launch's args and env with only their acceptance simulation taken out, the draft kept."""

from __future__ import annotations

import json

import pytest

from inference_suite.golden import real_acceptance

_DRAFT = {"method": "eagle3", "model": "/models/draft", "num_speculative_tokens": 3}
_SIMULATION = {"rejection_sample_method": "synthetic", "synthetic_acceptance_length": 2.75}


def test_on_sglang_the_simulation_env_goes_and_the_speculative_flags_stay():
    args, env = real_acceptance(
        ("--speculative-algorithm", "EAGLE", "--speculative-num-steps", "3"),
        {"SGLANG_SIMULATE_ACC_LEN": "2.5", "SGLANG_SIMULATE_ACC_METHOD": "match-expected", "SGLANG_OTHER": "1"},
    )

    assert args == ("--speculative-algorithm", "EAGLE", "--speculative-num-steps", "3")
    assert env == {"SGLANG_OTHER": "1"}


def test_on_vllm_the_synthetic_sampler_goes_from_the_speculative_config_and_the_draft_stays():
    args, _ = real_acceptance(
        ("--tensor-parallel-size", "8", "--speculative-config", json.dumps({**_DRAFT, **_SIMULATION})), {}
    )

    assert args == ("--tensor-parallel-size", "8", "--speculative-config", json.dumps(_DRAFT, separators=(",", ":")))


def test_on_vllm_a_rejection_sampler_that_is_not_synthetic_is_the_drafts_own_and_stays():
    spec = {**_DRAFT, "rejection_sample_method": "strict", "synthetic_acceptance_length": 2.75}
    args, _ = real_acceptance(("--speculative-config", json.dumps(spec)), {})

    assert json.loads(args[1]) == {**_DRAFT, "rejection_sample_method": "strict"}


def test_per_key_speculative_config_flags_that_simulate_go_and_the_others_stay():
    args, env = real_acceptance(
        (
            "--speculative-config", json.dumps(_DRAFT),
            "--speculative-config.rejection_sample_method", "synthetic",
            "--speculative-config.synthetic-acceptance-length", "2.75",
            "--speculative-config.draft_tensor_parallel_size", "1",
        ),
        {"SGLANG_SIMULATE_ACC_METHOD": "match-expected", "SGLANG_OTHER": "1"},
    )  # fmt: skip

    assert args == (
        "--speculative-config", json.dumps(_DRAFT, separators=(",", ":")),
        "--speculative-config.draft_tensor_parallel_size", "1",
    )  # fmt: skip
    assert env == {"SGLANG_OTHER": "1"}


@pytest.mark.parametrize("simulation", ["--spec-decode-acceptance-length", "--spec_decode_acceptance_rate"])
def test_on_atom_the_forced_acceptance_flag_goes_and_the_draft_stays(simulation: str):
    args, env = real_acceptance(
        ("--method", "mtp", "--num-speculative-tokens", "3", simulation, "0.75", "--draft-model", "/models/draft"),
        {},
    )

    assert args == ("--method", "mtp", "--num-speculative-tokens", "3", "--draft-model", "/models/draft")
    assert env == {}


def test_on_llama_server_the_synthetic_acceptance_options_and_their_env_go():
    args, env = real_acceptance(
        ("--model-draft", "/models/draft", "--spec-synth-acceptance", "0.8"),
        {"LLAMA_ARG_SPEC_SYNTH_ACCEPTANCE": "0.8", "LLAMA_ARG_CTX_SIZE": "8192"},
    )

    assert args == ("--model-draft", "/models/draft")
    assert env == {"LLAMA_ARG_CTX_SIZE": "8192"}
