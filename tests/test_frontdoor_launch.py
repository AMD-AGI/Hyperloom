# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The base launch: a frozen ``base_launch.json``, the operator's own launch file, or one resolved for the run,
becomes the server's flags and environment, with ``--server-args`` and ``--extra-env`` after it."""

from __future__ import annotations

import hashlib
import json

import pytest

from hyperloom.frontdoor import Refused, flags, launch
from hyperloom.frontdoor.card import Card

CARD = Card(label="testcard", gfx="gfx950", memory_mib=1000, count=8)


def _campaign(*argv, environ=None):
    return flags.campaign(
        flags.parse(["-m", "/models/m", "--gpu-type", "testcard", *argv], environ or {}), environ or {}
    )


def _resolve(*argv, environ=None, recorded=None):
    return launch.resolve(_campaign(*argv), environ or {}, recorded=recorded, card=CARD)


def _record(tmp_path, **fields):
    document = {"schema": launch.SCHEMA, "framework": "vllm", "entrypoint": ["vllm", "serve"], "args": [], "env": {}}
    document.update(fields)
    path = tmp_path / "base_launch.json"
    path.write_text(json.dumps(document))
    return str(path)


# -- resolved by the suite ---------------------------------------------------------------------------------------------


def test_with_no_reference_the_base_launch_is_resolved_and_the_command_line_s_come_after(suite):
    got = _resolve("--framework", "vllm", "--server-args", "--max-num-seqs 256", "--extra-env", "A=1")
    assert (got.flags, got.env, got.tp, got.kind) == (
        "--base-flag 1 --max-num-seqs 256",
        {"BASE": "1", "A": "1"},
        1,
        "default_table",
    )
    assert got.document["schema"] == launch.SCHEMA and got.document["args"] == [
        "--base-flag",
        "1",
        "--tensor-parallel-size",
        "1",
    ]
    assert _resolve().flags == "--base-flag 1 --tp-size 1"  # nothing given at all: the resolved launch alone


def test_the_suite_is_asked_for_the_campaign_s_model_card_and_point(suite):
    _resolve(
        "--framework", "vllm", "--conc", "8", "--isl", "512", "--osl", "64", recorded={"ep": 2, "gpus_per_node": 4}
    )
    assert suite.queries == [
        {"model_id": "m", "framework": "vllm", "board": "testcard", "workload": "fixed", "concurrencies": [8], "tp": None,
         "ep": 2, "isl": 512, "osl": 64, "gfx": "gfx950", "memory_mib": 1000},
    ]  # fmt: skip
    (argv,) = suite.calls
    assert argv[0] == "resolve" and argv[argv.index("--gpus") + 1] == "4" and "--user-file" not in argv
    _resolve("--tp", "2", recorded={"inferencex_commit": "abcdef1"})
    assert suite.queries[-1]["tp"] == 2
    argv = suite.calls[-1]
    assert argv[argv.index("--gpus") + 1] == "8" and argv[argv.index("--inferencex-commit") + 1] == "abcdef1"


def test_the_operator_s_own_launch_file_is_read_by_the_suite(suite, tmp_path):
    script = tmp_path / "launch.sh"
    script.write_text("#!/bin/bash\nvllm serve /m --port 8000\n")
    got = _resolve("--framework", "vllm", "--reference-script", str(script))
    argv = suite.calls[-1]
    assert argv[argv.index("--user-file") + 1] == str(script) and got.kind == "user_file"


def test_a_run_the_suite_resolves_nothing_for_is_refused_with_what_it_said(suite, tmp_path):
    suite.state["fail"] = "no source serves the query\nthe default table has no row for it\n"
    with pytest.raises(Refused) as refused:
        _resolve()
    assert refused.value.lines == [
        "no base launch could be resolved for this run:", "no source serves the query", "the default table has no row for it",
    ]  # fmt: skip
    with pytest.raises(Refused, match="is not a file"):
        _resolve("--reference-script", str(tmp_path / "none.json"))


def test_without_a_card_s_label_the_run_is_refused(suite):
    campaign = flags.campaign(flags.parse(["-m", "/models/m"], {}), {})
    with pytest.raises(Refused, match="pass --gpu-type"):
        launch.resolve(campaign, {}, card=Card())
    assert suite.calls == []


@pytest.mark.parametrize(
    "model,asked",
    [
        ("/models/dir/Qwen3-8B/", "Qwen3-8B"),
        ("Qwen/Qwen3-8B", "Qwen/Qwen3-8B"),
        ("/cache/hub/models--Qwen--Qwen3-8B/snapshots/0123abc", "Qwen/Qwen3-8B"),
        ("./local/model", "model"),
    ],
)
def test_recipes_are_asked_for_the_model_by_its_hub_id_when_its_path_says_one(model, asked):
    assert launch.model_id(model) == asked


def test_the_suite_s_real_command_is_run_from_this_tree(monkeypatch):
    seen = {}

    def run(argv, env, **kwargs):
        seen["argv"], seen["env"] = argv, env

    monkeypatch.setattr(launch.subprocess, "run", run)
    launch.run_suite(["resolve", "--help"], {"PYTHONPATH": "/elsewhere"})
    assert seen["argv"][1:] == ["-m", "inference_suite", "resolve", "--help"]
    first, second = seen["env"]["PYTHONPATH"].split(":")
    assert (launch.Path(first) / "inference_suite" / "__main__.py").is_file() and second == "/elsewhere"


# -- a frozen base launch ----------------------------------------------------------------------------------------------


def test_a_frozen_launch_is_taken_as_it_is_and_the_suite_is_not_asked(suite, tmp_path):
    path = _record(tmp_path, args=["--max-num-seqs", "256"], env={"A": "1"})
    got = _resolve("--framework", "vllm", "--reference-script", path)
    assert (got.flags, got.env, got.kind) == ("--max-num-seqs 256", {"A": "1"}, "frozen")
    assert got.document == json.loads(open(path).read()) and suite.calls == []
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"schema": "something-else/1"}))
    _resolve("--framework", "vllm", "--reference-script", str(other))
    assert "--user-file" in suite.calls[-1]  # a JSON file that is no base launch is the operator's own launch file


def test_a_base_launch_loses_what_the_engine_places_and_keeps_the_rest_in_order(tmp_path):
    path = _record(
        tmp_path,
        args=["/models/elsewhere", "--host", "0.0.0.0", "--port=8000", "--served-model-name", "a", "b",
              "--tensor-parallel-size", "2", "--max-num-seqs", "256", "--trust-remote-code",
              "--override", '{"a": 1}', "--gpu-memory-utilization=0.9", "--mine", "x"],
        env={"VLLM_ROCM_USE_AITER": "1", "CUDA_VISIBLE_DEVICES": "0,1", "MINE": "x", "N": 3},
        golden_al={"args": ["--speculative-config", '{"n":5}'], "env": {"GOLDEN": "1"}},
        runner_owned={"args": ["--mine"], "env": ["MINE"]},
    )  # fmt: skip
    got = _resolve("--framework", "vllm", "--reference-script", path)
    assert launch.split_words(got.flags) == [
        "--max-num-seqs", "256", "--trust-remote-code", "--override", '{"a": 1}', "--gpu-memory-utilization=0.9",
        "--speculative-config", '{"n":5}',
    ]  # fmt: skip
    assert got.env == {"VLLM_ROCM_USE_AITER": "1", "N": "3", "GOLDEN": "1"}
    assert got.tp == 2


def test_server_args_and_extra_env_come_after_the_base_launch_s(tmp_path):
    path = _record(tmp_path, args=["--max-num-seqs", "256"], env={"A": "1", "B": "2"})
    got = _resolve(
        "--framework", "vllm", "--reference-script", path, "--server-args", "--max-num-seqs 64", "--extra-env", "B=3"
    )
    assert got.flags == "--max-num-seqs 256 --max-num-seqs 64"
    assert got.env == {"A": "1", "B": "3"}


def test_the_tensor_parallel_size_is_the_flag_s_else_the_launch_s(suite, tmp_path):
    path = _record(tmp_path, args=["--tensor-parallel-size", "4", "--x", "1"])
    assert _resolve("--framework", "vllm", "--reference-script", path).tp == 4
    assert _resolve("--framework", "vllm", "--reference-script", path, "--tp", "4").tp == 4
    with pytest.raises(Refused, match="--tp 2 differs"):
        _resolve("--framework", "vllm", "--reference-script", path, "--tp", "2")
    assert _resolve("--framework", "vllm", "--tp", "8").tp == 8
    assert _resolve("--framework", "vllm").tp == 1
    with pytest.raises(Refused, match="not a whole number"):
        _resolve("--framework", "vllm", "--server-args", "--tensor-parallel-size many")


def test_sglang_reads_its_size_from_the_flags_so_the_launch_names_it(suite, tmp_path):
    assert _resolve("--tp", "2").flags == "--base-flag 1 --tp-size 2"
    assert _resolve("--server-args", "--x 1 --tp-size 1").flags == "--base-flag 1 --tp-size 1 --x 1 --tp-size 1"
    path = _record(tmp_path, framework="sglang", entrypoint=["python", "-m", "sglang.launch_server"], args=["--x", "1"])
    got = _resolve("--reference-script", path, "--tp", "2")
    assert (got.flags, got.tp) == ("--x 1 --tp-size 2", 2)


def test_a_launch_for_another_framework_or_another_entrypoint_is_refused(tmp_path):
    path = _record(tmp_path, args=["--x", "1"])
    with pytest.raises(Refused, match="is for vllm"):
        _resolve("--framework", "sglang", "--reference-script", path)
    path = _record(tmp_path, entrypoint=["python3", "-m", "vllm.entrypoints.openai.api_server"], args=["--x", "1"])
    with pytest.raises(Refused, match="starts the server with"):
        _resolve("--framework", "vllm", "--reference-script", path)


def test_max_model_len_is_added_for_vllm_when_the_launch_names_none(suite):
    assert _resolve("--framework", "vllm", "--max-model-len", "8192").flags == "--base-flag 1 --max-model-len 8192"
    # One word that starts with a dash is given as --server-args=<word>, as in 1.x: the parser reads it as a flag.
    same = _resolve("--framework", "vllm", "--server-args=--max-model-len=8192", "--max-model-len", "8192")
    assert same.flags == "--base-flag 1 --max-model-len=8192"
    with pytest.raises(Refused, match="differs from the launch's, 4096"):
        _resolve("--framework", "vllm", "--server-args", "--max-model-len 4096", "--max-model-len", "8192")
    with pytest.raises(Refused, match="vLLM's flag"):
        _resolve("--max-model-len", "8192")


def test_a_value_the_record_keeps_as_a_hash_is_this_process_s_own_when_it_is_the_same(tmp_path):
    digest = hashlib.sha256(b"secret").hexdigest()
    path = _record(tmp_path, args=["--x", "1"], env={"HF_TOKEN": {"sha256": digest}})
    assert _resolve("--framework", "vllm", "--reference-script", path, environ={"HF_TOKEN": "secret"}).env == {
        "HF_TOKEN": "secret"
    }
    for environ in ({}, {"HF_TOKEN": "another"}):
        with pytest.raises(Refused, match="keeps HF_TOKEN's value as a hash"):
            _resolve("--framework", "vllm", "--reference-script", path, environ=environ)


def test_a_gpu_mask_and_an_empty_launch_are_refused(suite, tmp_path):
    with pytest.raises(Refused, match="CUDA_VISIBLE_DEVICES"):
        _resolve("--framework", "vllm", "--extra-env", "CUDA_VISIBLE_DEVICES=1")
    path = _record(tmp_path, args=["--port", "8000"])
    with pytest.raises(Refused, match="leaves no server flag"):
        _resolve("--framework", "vllm", "--reference-script", path)


@pytest.mark.parametrize(
    "words",
    [
        ["--a", "1"],
        ["--json", '{"a": 1, "b": [2]}'],
        ["--name=it's here"],
        ["--chat-template", "/p/with space.jinja"],
        ["--neg", "-1"],
    ],
)
def test_words_joined_are_split_back_to_the_same_words(words):
    assert launch.split_words(launch.join_words(words)) == words


def test_words_group_by_flag():
    assert launch.groups(["/m", "--a", "1", "2", "--b=3", "--c", "-1"]) == [
        ("", ["/m"]), ("--a", ["--a", "1", "2"]), ("--b", ["--b=3"]), ("--c", ["--c", "-1"]),
    ]  # fmt: skip
