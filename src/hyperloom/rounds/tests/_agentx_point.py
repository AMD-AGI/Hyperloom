# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An AgentX session base with a golden layer, and an AgentX point composed on it the way the baseline composes one:
the session base and its golden layer seeded in place of the recipe's argv, the slot's own layer applied above."""

from __future__ import annotations

from dataclasses import replace

from hyperloom.launch.frozen_base import ServerBase
from hyperloom.launch.tests._frozen_base import session_base
from hyperloom.rounds.agentx_point import LaunchChanges, apply_launch_changes, seed_session_base
from inference_suite.contracts import BaseLaunch, GoldenAcceptance, GoldenCurve, Workload

_MODEL_PATH = "/models/glm"
_BASE_ARGS = ("--kv-cache-dtype", "fp8_e4m3", "--mem-fraction-static", "0.8")
_BASE_ENV = {"SGLANG_USE_AITER": "1"}
_GOLDEN = GoldenAcceptance(
    value=3.48,
    method="match-expected",
    token_mode="real-draft-token",
    spec_method="EAGLE",
    draft_length=3,
    curve=GoldenCurve(repo="https://github.com/org/curves", commit="e" * 40, path="al.json", sha256="f" * 64),
    args=("--speculative-algorithm", "EAGLE", "--speculative-num-steps", "3"),
    env={"SGLANG_SIMULATE_ACC_LEN": "3.48"},
)
_SLOT_LAYER = LaunchChanges(
    args="--cuda-graph-max-bs 64 --mem-fraction-static 0.85",
    env={"AITER_LOG_TUNED_CONFIG": "1"},
    remove_args=["--kv-cache-dtype"],
    unset_env=["SGLANG_USE_AITER"],
)


def agentx_base(golden: GoldenAcceptance | None = _GOLDEN) -> BaseLaunch:
    base = session_base(_BASE_ARGS, _BASE_ENV, golden)
    return replace(base, query=replace(base.query, workload=Workload.AGENTX, isl=None, osl=None))


def agentx_point(base: BaseLaunch, layer: LaunchChanges = _SLOT_LAYER) -> dict:
    golden = base.golden_al
    server_base = ServerBase(
        args=" ".join((*base.args, *(golden.args if golden else ()))),
        env={**base.env, **(golden.env if golden else {})},
    )
    bench = {
        "framework": "sglang",
        "model": "org/model",
        "agentx": {"enabled": True},
        "envs": {"TP": "1", "CONC": "8", "MODEL_PATH": _MODEL_PATH, "RUN_EVAL": "false"},
    }
    seed_session_base(bench, server_base)
    apply_launch_changes(bench, layer, accepted=True)
    return {"benchmark": bench}
