# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The base launch: a frozen ``base_launch.json`` and ``--server-args`` become the server's flags and environment."""

from __future__ import annotations

import hashlib
import json

import pytest

from hyperloom.frontdoor import Refused, flags, launch


def _campaign(*argv, environ=None):
    return flags.campaign(flags.parse(["-m", "/models/m", *argv], environ or {}), environ or {})


def _record(tmp_path, **fields):
    document = {"schema": launch.SCHEMA, "framework": "vllm", "entrypoint": ["vllm", "serve"], "args": [], "env": {}}
    document.update(fields)
    path = tmp_path / "base_launch.json"
    path.write_text(json.dumps(document))
    return str(path)


def test_server_args_alone_are_the_launch():
    got = launch.resolve(_campaign("--framework", "vllm", "--server-args", "--max-num-seqs 256", "--extra-env", "A=1"), {})
    assert (got.flags, got.env, got.tp, got.record) == ("--max-num-seqs 256", {"A": "1"}, 1, None)


def test_a_run_with_no_launch_is_refused_with_the_two_ways_that_work():
    with pytest.raises(Refused) as refused:
        launch.resolve(_campaign(), {})
    assert "--reference-script" in refused.value.lines[0] and "--server-args" in refused.value.lines[0]


def test_a_reference_script_that_is_a_shell_script_or_missing_is_refused(tmp_path):
    script = tmp_path / "launch.sh"
    script.write_text("#!/bin/bash\nvllm serve /m --port 8000\n")
    with pytest.raises(Refused) as refused:
        launch.resolve(_campaign("--reference-script", str(script)), {})
    assert "not a frozen base launch" in refused.value.lines[0] and "yet" in refused.value.lines[1]
    with pytest.raises(Refused, match="is not a file"):
        launch.resolve(_campaign("--reference-script", str(tmp_path / "none.json")), {})
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"schema": "something-else/1"}))
    with pytest.raises(Refused, match="not a frozen base launch"):
        launch.resolve(_campaign("--reference-script", str(other)), {})


def test_a_frozen_launch_loses_what_the_engine_places_and_keeps_the_rest_in_order(tmp_path):
    path = _record(
        tmp_path,
        args=["/models/elsewhere", "--host", "0.0.0.0", "--port=8000", "--served-model-name", "a", "b",
              "--tensor-parallel-size", "2", "--max-num-seqs", "256", "--trust-remote-code",
              "--override", '{"a": 1}', "--gpu-memory-utilization=0.9", "--mine", "x"],
        env={"VLLM_ROCM_USE_AITER": "1", "CUDA_VISIBLE_DEVICES": "0,1", "MINE": "x", "N": 3},
        golden_al={"args": ["--speculative-config", '{"n":5}'], "env": {"GOLDEN": "1"}},
        runner_owned={"args": ["--mine"], "env": ["MINE"]},
    )  # fmt: skip
    got = launch.resolve(_campaign("--framework", "vllm", "--reference-script", path), {})
    assert launch.split_words(got.flags) == [
        "--max-num-seqs", "256", "--trust-remote-code", "--override", '{"a": 1}', "--gpu-memory-utilization=0.9",
        "--speculative-config", '{"n":5}',
    ]  # fmt: skip
    assert got.env == {"VLLM_ROCM_USE_AITER": "1", "N": "3", "GOLDEN": "1"}
    assert got.tp == 2 and str(got.record) == path


def test_server_args_and_extra_env_come_after_the_frozen_launch_s(tmp_path):
    path = _record(tmp_path, args=["--max-num-seqs", "256"], env={"A": "1", "B": "2"})
    got = launch.resolve(
        _campaign("--framework", "vllm", "--reference-script", path, "--server-args", "--max-num-seqs 64", "--extra-env", "B=3"), {}
    )
    assert got.flags == "--max-num-seqs 256 --max-num-seqs 64"
    assert got.env == {"A": "1", "B": "3"}


def test_the_tensor_parallel_size_is_the_flag_s_else_the_launch_s_else_1(tmp_path):
    path = _record(tmp_path, args=["--tensor-parallel-size", "4", "--x", "1"])
    assert launch.resolve(_campaign("--framework", "vllm", "--reference-script", path), {}).tp == 4
    assert launch.resolve(_campaign("--framework", "vllm", "--reference-script", path, "--tp", "4"), {}).tp == 4
    with pytest.raises(Refused, match="--tp 2 differs"):
        launch.resolve(_campaign("--framework", "vllm", "--reference-script", path, "--tp", "2"), {})
    assert launch.resolve(_campaign("--framework", "vllm", "--server-args", "--x 1", "--tp", "8"), {}).tp == 8
    with pytest.raises(Refused, match="not a whole number"):
        launch.resolve(_campaign("--framework", "vllm", "--server-args", "--tensor-parallel-size many"), {})


def test_sglang_reads_its_size_from_the_flags_so_the_launch_names_it(tmp_path):
    assert launch.resolve(_campaign("--server-args", "--x 1", "--tp", "2"), {}).flags == "--x 1 --tp 2"
    assert launch.resolve(_campaign("--server-args", "--x 1"), {}).flags == "--x 1 --tp 1"
    assert launch.resolve(_campaign("--server-args", "--x 1 --tp-size 4"), {}).flags == "--x 1 --tp-size 4"
    path = _record(tmp_path, framework="sglang", entrypoint=["python", "-m", "sglang.launch_server"], args=["--tp", "2", "--x", "1"])
    got = launch.resolve(_campaign("--reference-script", path), {})
    assert (got.flags, got.tp) == ("--tp 2 --x 1", 2)


def test_a_launch_for_another_framework_or_another_entrypoint_is_refused(tmp_path):
    path = _record(tmp_path, args=["--x", "1"])
    with pytest.raises(Refused, match="is for vllm"):
        launch.resolve(_campaign("--framework", "sglang", "--reference-script", path), {})
    path = _record(tmp_path, entrypoint=["python3", "-m", "vllm.entrypoints.openai.api_server"], args=["--x", "1"])
    with pytest.raises(Refused, match="starts the server with"):
        launch.resolve(_campaign("--framework", "vllm", "--reference-script", path), {})


def test_max_model_len_is_added_for_vllm_when_the_launch_names_none():
    assert launch.resolve(_campaign("--framework", "vllm", "--server-args", "--x 1", "--max-model-len", "8192"), {}).flags == (
        "--x 1 --max-model-len 8192"
    )
    # One word that starts with a dash is given as --server-args=<word>, as in 1.x: the parser reads it as a flag.
    same = _campaign("--framework", "vllm", "--server-args=--max-model-len=8192", "--max-model-len", "8192")
    assert launch.resolve(same, {}).flags == "--max-model-len=8192"
    with pytest.raises(Refused, match="differs from the launch's, 4096"):
        launch.resolve(_campaign("--framework", "vllm", "--server-args", "--max-model-len 4096", "--max-model-len", "8192"), {})
    with pytest.raises(Refused, match="vLLM's flag"):
        launch.resolve(_campaign("--server-args", "--x 1", "--max-model-len", "8192"), {})


def test_a_value_the_record_keeps_as_a_hash_is_this_process_s_own_when_it_is_the_same(tmp_path):
    digest = hashlib.sha256(b"secret").hexdigest()
    path = _record(tmp_path, args=["--x", "1"], env={"HF_TOKEN": {"sha256": digest}})
    campaign = _campaign("--framework", "vllm", "--reference-script", path)
    assert launch.resolve(campaign, {"HF_TOKEN": "secret"}).env == {"HF_TOKEN": "secret"}
    for environ in ({}, {"HF_TOKEN": "another"}):
        with pytest.raises(Refused, match="keeps HF_TOKEN's value as a hash"):
            launch.resolve(campaign, environ)


def test_a_gpu_mask_and_an_empty_launch_are_refused(tmp_path):
    with pytest.raises(Refused, match="CUDA_VISIBLE_DEVICES"):
        launch.resolve(_campaign("--framework", "vllm", "--server-args", "--x 1", "--extra-env", "CUDA_VISIBLE_DEVICES=1"), {})
    path = _record(tmp_path, args=["--port", "8000"])
    with pytest.raises(Refused, match="leaves no server flag"):
        launch.resolve(_campaign("--framework", "vllm", "--reference-script", path), {})


@pytest.mark.parametrize(
    "words",
    [["--a", "1"], ["--json", '{"a": 1, "b": [2]}'], ["--name=it's here"], ["--chat-template", "/p/with space.jinja"], ["--neg", "-1"]],
)
def test_words_joined_are_split_back_to_the_same_words(words):
    assert launch.split_words(launch.join_words(words)) == words


def test_words_group_by_flag():
    assert launch.groups(["/m", "--a", "1", "2", "--b=3", "--c", "-1"]) == [
        ("", ["/m"]), ("--a", ["--a", "1", "2"]), ("--b", ["--b=3"]), ("--c", ["--c", "-1"]),
    ]  # fmt: skip
