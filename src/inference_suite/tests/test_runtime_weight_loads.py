# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How many weight loads a launch runs, counted only where its flags and its checkpoint settle it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inference_suite.runtime.weight_loads import weight_loads

_SGLANG = ("python", "-m", "sglang.launch_server", "--tp", "8")
_V4 = "DeepseekV4ForCausalLM"
#: Each argument of the launch named here is replaced by the path of that checkpoint, made for the case.
_DRAFTS = {"{gemma}": "Gemma4AssistantForCausalLM", "{nextn}": "DeepseekV3ForCausalLMNextN"}
_EAGLE = ("--speculative-algorithm", "EAGLE")
_TOPK = ("--speculative-eagle-topk", "1")
_MULTI = ("--speculative-algorithm", "EAGLE", "--enable-multi-layer-eagle")
_MEASURED_DSPARK = ("python", "-m", "sglang.launch_server", "--model-path", "{model}", "--tp", "2")


def _case(flags: tuple[str, ...], loads: int | None, case: str, architecture: str | None = _V4, head=_SGLANG):
    """A launch of ``head`` and ``flags`` on a checkpoint of ``architecture`` (``None``: no readable checkpoint)."""
    return pytest.param((*head, *flags), architecture, loads, id=case)


_CASES = [
    _case((), 1, "no-draft"),
    _case(("--speculative-algorithm", "NONE"), 1, "algorithm-NONE"),
    *(_case(("--speculative-algorithm", name), 1, f"no-draft-runner-{name}") for name in ("NGRAM", "ngram", "UNO")),
    _case(("--speculative-algorithm", "EAGLE", *_TOPK), 2, "spelling-algorithm"),
    _case(("--speculative_algorithm=NEXTN", *_TOPK), 2, "spelling-underscores-and-equals"),
    _case(("--speculative-algo", "EAGLE", *_TOPK), 2, "spelling-prefix"),
    _case(("--speculative-algo=eagle3", *_TOPK), 2, "spelling-prefix-and-equals"),
    _case(("--speculative-al", "STANDALONE", *_TOPK), 2, "spelling-shorter-prefix"),
    _case(("--speculative-algorithm", "NONE", "--speculative-algo", "EAGLE", *_TOPK), 2, "spelling-the-last-counts"),
    _case((*_EAGLE, *_TOPK, "--speculative-num-steps", "3"), 2, "measured-dsv4-mtp-target-then-one-draft"),
    _case((*_MULTI, "--speculative-num-steps", "3"), 4, "multi-layer-one-draft-load-per-step"),
    _case(
        ("--speculative-algo", "NEXTN", "--enable-multi", "--speculative-num-steps=3"),
        4,
        "multi-layer-argparse-takes-any-unambiguous-prefix",
    ),
    _case(("--speculative-algo", "EAGLE3", "--enable-m", "--speculative-num-s", "2"), 3, "multi-layer-eagle3"),
    _case(_MULTI, None, "multi-layer-no-step-count"),
    _case((*_MULTI, "--speculative-num-steps", "3", "--speculative-ad"), None, "multi-layer-adaptive-steps"),
    *(
        _case(
            ("--speculative-algorithm", algorithm),
            loads,
            f"multi-layer-by-architecture-{architecture}-{algorithm}",
            architecture,
        )
        for architecture in ("MiMoV2ForCausalLM", "Step3p5ForCausalLM", "GigaChat35ForCausalLM")
        for algorithm, loads in (("EAGLE", None), ("NEXTN", None), ("NGRAM", 1))
    ),
    _case(_EAGLE, None, "unreadable-checkpoint-EAGLE", None),
    _case(("--speculative-algorithm", "STANDALONE"), 2, "unreadable-checkpoint-STANDALONE", None),
    _case((*_EAGLE, "--speculative-draft-model-path", "{gemma}"), None, "draft-frozen-kv-mtp"),
    _case((*_EAGLE, "--speculative-draft-model", "org/Remote-NextN"), None, "draft-that-cannot-be-read"),
    _case((*_EAGLE, "--speculative-draft-model-path", "{nextn}"), 2, "draft-nextn"),
    _case(("--speculative-algorithm", "DSPARK"), 2, "dspark"),
    _case(("--speculative-algorithm=dspark",), 2, "dspark-lower-case-equals"),
    _case(("--speculative-algo", "DSPARK", "--speculative-dspark-block-size", "5"), 2, "dspark-block-size"),
    _case(
        ("--speculative_algorithm", "DSPARK", "--speculative_dspark_block_size=8", "--speculative-num-steps", "4"),
        2,
        "dspark-num-steps",
    ),
    _case(
        ("--speculative-algorithm", "DSPARK", "--speculative-dspark-block-size", "5"),
        2,
        "measured-dspark-target-then-the-draft-on-every-rank",
        head=_MEASURED_DSPARK,
    ),
    *(_case(("--speculative-algorithm", name), None, f"runners-not-known-{name}") for name in ("DFLASH", "MY_PLUGIN")),
    _case(("--config", "server.yaml"), None, "flags-from-a-config-file"),
]


def _checkpoint(root: Path, name: str, architecture: str) -> str:
    path = root / name
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"architectures": [architecture]}), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize(("argv", "architecture", "loads"), _CASES)
def test_a_launch_runs_the_weight_loads_its_flags_and_checkpoint_settle(tmp_path, argv, architecture, loads) -> None:
    model = str(tmp_path / "missing") if architecture is None else _checkpoint(tmp_path, "model", architecture)
    paths = {"{model}": model, **{name: _checkpoint(tmp_path, name[1:-1], made) for name, made in _DRAFTS.items()}}

    assert weight_loads(tuple(paths.get(arg, arg) for arg in argv), model) == loads
