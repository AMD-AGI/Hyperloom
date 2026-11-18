# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``--pin-server-args``: which flags a session pins, the operator's value each keeps, and what a resume does."""

from __future__ import annotations

import argparse
import os
from dataclasses import replace

import pytest

from hyperloom.common.session_files import PINNED_SERVER_ARGS_ENV
from hyperloom.inference_optimizer.cli.pinned_server_args import (
    PinError,
    PinSources,
    pin_names,
    resolve_pins,
    settle_pins,
)
from inference_suite.tests.test_base_launch_contract import _base as _recipe_base
from inference_suite.tests.test_user_file import _base as _reference_script_base


def _sources(framework: str = "vllm", server_args: str = "", base=None, max_model_len: int | None = None) -> PinSources:
    return PinSources(framework, server_args, base, max_model_len)


def test_pin_names_are_canonical_flag_names_in_order():
    assert pin_names("--max_model_len, max-num-seqs,Enforce-Eager") == (
        "max-model-len",
        "max-num-seqs",
        "enforce-eager",
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [("max-model-len=4096", "without its value"), ("max-model-len,", "without its value"), ("a,--a", "pinned twice")],
)
def test_a_pin_list_naming_a_value_an_empty_entry_or_a_flag_twice_is_refused(text, message):
    with pytest.raises(argparse.ArgumentTypeError, match=message):
        pin_names(text)


def test_a_pin_keeps_the_last_value_the_operators_server_args_give_it_in_any_spelling():
    sources = _sources(server_args="--max-num-seqs 64 --max_num_seqs=128 --enforce-eager")

    assert resolve_pins(("max-num-seqs", "enforce-eager"), sources) == "--max-num-seqs 128 --enforce-eager"


def test_the_server_args_outrank_the_reference_script_which_outranks_an_explicit_max_model_len():
    script = replace(_reference_script_base(), args=("--context-length", "65536", "--chunked-prefill-size", "4096"))
    sources = _sources("sglang", "--chunked-prefill-size 8192", script, max_model_len=1024)

    assert resolve_pins(("chunked-prefill-size", "max-model-len"), sources) == (
        "--chunked-prefill-size 8192 --context-length 65536"
    )


def test_a_recipe_base_is_not_the_operators_launch():
    recipe = replace(_recipe_base(), args=("--context-length", "65536"))

    with pytest.raises(PinError, match="does not set it"):
        resolve_pins(("max-model-len",), _sources("sglang", base=recipe))


def test_an_explicit_max_model_len_pins_the_flag_vllm_and_atom_launch_it_as():
    assert resolve_pins(("max-model-len",), _sources("vllm", max_model_len=131072)) == "--max-model-len 131072"
    assert resolve_pins(("max-model-len",), _sources("atom", max_model_len=131072)) == "--max-model-len 131072"


def test_sglang_derives_its_context_so_max_model_len_alone_cannot_pin_it():
    with pytest.raises(PinError, match=r"cannot pin --context-length.*derived by the run"):
        resolve_pins(("max-model-len",), _sources("sglang", max_model_len=131072))


def test_a_flag_the_operator_did_not_set_cannot_be_pinned():
    with pytest.raises(PinError, match=r"cannot pin --max-num-seqs: the operator's launch does not set it"):
        resolve_pins(("max-num-seqs",), _sources(max_model_len=4096))


def test_a_framework_without_a_server_has_nothing_to_pin():
    with pytest.raises(PinError, match="launches no server"):
        resolve_pins(("max-model-len",), _sources("xdit"))


def test_a_leg_that_pins_exports_and_returns_the_operators_values(monkeypatch):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")

    pins = settle_pins(("max-model-len",), _sources(max_model_len=131072), recorded="--max-model-len 4096")

    assert pins == "--max-model-len 131072"
    assert os.environ[PINNED_SERVER_ARGS_ENV] == pins


def test_a_resume_that_does_not_pin_keeps_the_recorded_pins(monkeypatch):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")

    pins = settle_pins(None, _sources(server_args="--max-num-seqs 128"), recorded="--max-num-seqs 128")

    assert pins == "--max-num-seqs 128"
    assert os.environ[PINNED_SERVER_ARGS_ENV] == pins


def test_a_resume_whose_server_args_change_a_pinned_flag_is_refused_until_it_pins_again(monkeypatch):
    with pytest.raises(SystemExit, match="--max-num-seqs 128 is pinned; this leg sets --max-num-seqs 64"):
        settle_pins(None, _sources(server_args="--max-num-seqs 64"), recorded="--max-num-seqs 128")


def test_an_unpinned_leg_clears_pins_a_shell_carried_over(monkeypatch):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "--max-model-len 4096")

    assert settle_pins(None, _sources()) == ""
    assert PINNED_SERVER_ARGS_ENV not in os.environ


def test_pinning_a_flag_the_operator_did_not_set_ends_the_run(monkeypatch):
    with pytest.raises(SystemExit, match="--pin-server-args: cannot pin --max-num-seqs"):
        settle_pins(("max-num-seqs",), _sources())
