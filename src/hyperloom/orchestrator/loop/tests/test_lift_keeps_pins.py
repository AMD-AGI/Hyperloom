# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A keep the lift stores leaves the next round a launch that serves every pinned server flag."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.common.perf_metric import GRADED_OUTPUT
from hyperloom.inference_optimizer.grid_server_args import compose_server_args
from hyperloom.rounds.tests.test_suite_config import _base, _materialized
from hyperloom.rounds.workload.workload_envs import LaunchLayer
from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.orchestrator.state.shared_state import SharedState
from inference_suite.contracts.launch import Launch

#: A harness flag the lift drops from what it keeps unless a pin reads it.
_PIN = "--no-enable-prefix-caching"
_OTHER = "--max-num-batched-tokens 4096"
_VARIANT = "--max-num-seqs 128"


def _coord(tmp_path: Path) -> Coordinator:
    coord = Coordinator.__new__(Coordinator)
    coord.session_dir = tmp_path
    coord.shared_state = SharedState(
        baseline_tput=1000.0,
        current_best={"tput": 1000.0, "extra_server_args": ""},
        model_path="/models/m",
        framework="vllm",
        operator_pinned_args=_PIN,
        grading={"objective": GRADED_OUTPUT},
    )
    return coord


def _winner(mode: str, inherited: str) -> dict:
    """An explore winner as explore records it: a delta stacked on the previous best, or the replace snapshot a
    removal persists, which carries the args the round launched with -- the seeded base's and the operator's. A
    ``restated`` winner removes the pinned flag and sets it again at the pinned value."""
    if mode == "stacked":
        return {"name": "v1", "candidate_extra_server_args": _VARIANT, "extra_server_args": _VARIANT}
    removal, variant = (["--max-num-batched-tokens"], _VARIANT) if mode == "replace" else ([_PIN], f"{_PIN} {_VARIANT}")
    launched = compose_server_args(inherited_args=inherited, variant_extra_args=variant, remove_args=removal)
    return {
        "name": "v1",
        "candidate_extra_server_args": variant,
        "extra_server_args": launched,
        "remove_args": removal,
        "args_mode": "replace",
    }


_RESOLVED = _base("vllm")


@pytest.mark.parametrize("mode", ["stacked", "replace", "restated"])
@pytest.mark.parametrize(
    ("base", "operator_args"),
    [(_RESOLVED, f"{_PIN} {_OTHER}"), (replace(_RESOLVED, args=(*_RESOLVED.args, _PIN)), _OTHER)],
    ids=["server-args", "base-launch"],
)
def test_a_kept_winner_leaves_the_next_round_serving_the_pin(tmp_path, monkeypatch, mode, base, operator_args):
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    coord = _coord(tmp_path)
    inherited = " ".join((*base.args, operator_args))

    assert coord.writeback.lift_to_current_best("explore", 1200.0, _winner(mode, inherited))

    kept = coord.writeback.current_best_launch_config()
    next_round = LaunchLayer(
        extra_server_args=f"{kept['extra_server_args']} --block-size 32",
        remove_args=kept["remove_args"],
        args_mode=kept["args_mode"],
    )
    launch = _materialized(
        tmp_path, monkeypatch, next_round, framework="vllm", operator_args=operator_args, pinned=(_PIN,), base=base
    )
    assert isinstance(launch, Launch), launch


def test_the_lift_refuses_a_keep_whose_launch_drops_a_pin(tmp_path):
    """A replace snapshot that never met a round's composition -- GEAK's, a replayed one -- launches only its argv."""
    coord = _coord(tmp_path)
    before = dict(coord.shared_state.current_best)
    winner = {
        "name": "v1",
        "candidate_extra_server_args": _VARIANT,
        "extra_server_args": _VARIANT,
        "args_mode": "replace",
    }

    assert not coord.writeback.lift_to_current_best("geak_e2e", 1200.0, winner)

    assert coord.shared_state.current_best == before
    assert coord.shared_state.optimization_stack == []


@pytest.mark.parametrize(
    ("variant", "kept"),
    [("--max-num-seqs 64", False), ("--max-num-se 64", False), ("--max-num-batched-tokens 8192", True)],
    ids=["sets-it", "abbreviates-it", "leaves-it"],
)
def test_the_lift_refuses_a_keep_that_sets_a_flag_pinned_unset(tmp_path, variant, kept):
    coord = _coord(tmp_path)
    coord.shared_state.operator_pinned_args = ""
    coord.shared_state.operator_pinned_unset = "--max-num-seqs"
    winner = {"name": "v1", "candidate_extra_server_args": variant, "extra_server_args": variant}

    assert coord.writeback.lift_to_current_best("explore", 1200.0, winner) is kept
    assert bool(coord.shared_state.optimization_stack) is kept


@pytest.mark.parametrize("shell", [None, "4096"], ids=["no-shell-export", "stale-shell-export"])
@pytest.mark.parametrize(("session_context", "kept"), [(8192, True), (4096, False)], ids=["pinned", "other"])
def test_a_replaced_launch_naming_no_context_flag_is_read_at_the_sessions_context(
    tmp_path, monkeypatch, shell, session_context, kept
):
    """vLLM's launcher passes ``--max-model-len $MAX_MODEL_LEN`` to args naming no context flag, and a round renders
    ``MAX_MODEL_LEN`` from the session's recorded context, never from the shell."""
    if shell is None:
        monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    else:
        monkeypatch.setenv("MAX_MODEL_LEN", shell)
    coord = _coord(tmp_path)
    coord.shared_state.operator_pinned_args = "--max-model-len 8192"
    coord.shared_state.max_model_len = session_context
    winner = {
        "name": "v1",
        "candidate_extra_server_args": _VARIANT,
        "extra_server_args": _VARIANT,
        "args_mode": "replace",
    }

    assert coord.writeback.lift_to_current_best("geak_e2e", 1200.0, winner) is kept
