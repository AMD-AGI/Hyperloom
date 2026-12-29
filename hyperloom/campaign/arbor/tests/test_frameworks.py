# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The framework adapters (arbor/frameworks/): the registry, vLLM, SGLang, and the base.

test_frameworks_parity.py pins what the harness produces through them; these
test the adapters themselves, the SGLang launch included, which had no test of
its own before the move.
"""

from __future__ import annotations

import re

import pytest

from arbor import frameworks
from arbor.frameworks.base import KV_TRACE_PATH, FrameworkAdapter, env_prefix
from arbor.frameworks.sglang import SGLang
from arbor.frameworks.vllm import VLLM

# ── the registry ────────────────────────────────────────────────────────────


def test_names_sglang_first():
    assert frameworks.names() == ("sglang", "vllm")


@pytest.mark.parametrize(
    "arg,name",
    [
        ({"framework": "vllm"}, "vllm"),
        ({"framework": "VLLM"}, "vllm"),
        ("vllm", "vllm"),
        ({"framework": "sglang"}, "sglang"),
        ("SGLang", "sglang"),
        # No framework is SGLang, the harness's first.
        ({}, "sglang"),
        ({"framework": None}, "sglang"),
        ({"framework": ""}, "sglang"),
        (None, "sglang"),
    ],
)
def test_get_by_config_or_name(arg, name):
    fw = frameworks.get(arg)
    assert isinstance(fw, FrameworkAdapter) and fw.name == name


def test_an_unknown_name_is_kept_by_name_of_and_launched_as_sglang():
    """name_of keeps it, so armcheck can fall back on its own (to vLLM's pattern)."""
    assert frameworks.name_of({"framework": "MyEngine"}) == "myengine"
    assert frameworks.get({"framework": "myengine"}).name == "sglang"


def test_union_keeps_registry_order_and_each_item_once():
    assert frameworks.union("stop_patterns") == ("sglang.launch_server", "vllm serve")
    assert frameworks.union("post_grace_patterns") == ("VLLM::",)
    prefixes = frameworks.union("env_prefixes")
    assert len(prefixes) == len(set(prefixes)) == 16  # the shared stack once
    assert prefixes[0] == "SGLANG_" and prefixes[-1] == "VLLM_"
    assert frameworks.union("log_patterns") == VLLM.log_patterns


# ── vLLM ────────────────────────────────────────────────────────────────────


def test_vllm_serves_both_names_with_the_configs_tp():
    cmd = VLLM().serve_cmd({"model_path": "/m", "model_name": "m", "port": 8006, "tp": 8}, "--a 1")
    assert cmd == ("vllm serve /m --served-model-name m /m --host 0.0.0.0 --port 8006 --tensor-parallel-size 8 --a 1")


def test_vllm_registers_a_name_equal_to_the_path_once():
    assert "--served-model-name /m --host" in VLLM().serve_cmd({"model_path": "/m", "model_name": "/m"}, "")


def test_vllm_launch():
    assert VLLM().launch_cmd({"model_path": "/m", "model_name": "m"}, {"VLLM_X": "1"}, "--a") == (
        "nohup env VLLM_X=1 vllm serve /m --served-model-name m /m --host 0.0.0.0 --port 8888 "
        "--tensor-parallel-size 1 --a > /tmp/server.log 2>&1 & echo $!"
    )
    assert VLLM().help_cmd() == "vllm serve --help"


# ── SGLang ──────────────────────────────────────────────────────────────────


def test_sglang_serves_one_name_and_takes_tp_from_the_flags():
    cmd = SGLang().serve_cmd({"model_path": "/g", "model_name": "glm", "port": 30000, "tp": 8}, "--tp 8")
    assert cmd == (
        "python3 -m sglang.launch_server --model-path /g --served-model-name glm --host 0.0.0.0 --port 30000 --tp 8"
    )


def test_sglang_launch():
    cmd = SGLang().launch_cmd(
        {"model_path": "/g", "model_name": "glm"}, {"SGLANG_X": "a b", "_note": "x"}, "--enable-hierarchical-cache"
    )
    assert cmd == (
        "nohup env SGLANG_X='a b' python3 -m sglang.launch_server --model-path /g "
        "--served-model-name glm --host 0.0.0.0 --port 8888 "
        "--enable-hierarchical-cache > /tmp/server.log 2>&1 & echo $!"
    )
    assert SGLang().help_cmd() == "python3 -m sglang.launch_server --help"


def test_sglang_is_never_sigkilled_and_has_no_post_grace_sweep():
    assert SGLang.allow_sigkill is False
    assert SGLang.post_grace_patterns == ()


# ── what pgrep and pkill match ──────────────────────────────────────────────


@pytest.mark.parametrize(
    "fw,server",
    [
        (VLLM, "/usr/bin/python3 /usr/local/bin/vllm serve /m --port 8006"),
        (SGLang, "/usr/bin/python3 -m sglang.launch_server --model-path /g"),
    ],
)
def test_patterns_match_the_server_and_not_pgrep_itself(fw, server):
    """pgrep and pkill take a regex: the bracket matches the server, not pgrep's own line."""
    assert re.search(fw.server_pattern, server)
    assert not re.search(fw.server_pattern, f"pgrep -af {fw.server_pattern}")
    assert all(re.search(p, server) for p in fw.stop_patterns)


def test_vllms_post_grace_pattern_matches_its_leftovers():
    assert re.search(VLLM.post_grace_patterns[0], "VLLM::EngineCore")
    assert not re.search(VLLM.post_grace_patterns[0], "/usr/local/bin/vllm serve /m")


# ── the base ────────────────────────────────────────────────────────────────


def test_env_prefix_sorts_quotes_and_drops_notes():
    assert env_prefix({}) == ""
    assert env_prefix({"_note": "x"}) == ""
    assert env_prefix({"B": "a b", "A": 1, "C": "", "_n": "x"}) == "env A=1 B='a b' C='' "


def test_device_env_selects_with_rocr_and_hip_is_the_identity_on_its_list():
    """HIP indexes into ROCR's list: "0,1" there, never the cards again (a double filter). Set, because Ray (imported
    by vLLM 0.27 at start) refuses ROCR_VISIBLE_DEVICES alone."""
    env = {"HIP_VISIBLE_DEVICES": "0", "VLLM_X": "1"}
    got = FrameworkAdapter().device_env(env, "4,5")
    assert got == {"ROCR_VISIBLE_DEVICES": "4,5", "HIP_VISIBLE_DEVICES": "0,1", "VLLM_X": "1"}
    assert FrameworkAdapter().device_env({}, " 3 ") == {"ROCR_VISIBLE_DEVICES": "3", "HIP_VISIBLE_DEVICES": "0"}
    assert env == {"HIP_VISIBLE_DEVICES": "0", "VLLM_X": "1"}  # the caller's is not changed
    assert FrameworkAdapter().device_env(env, "") is env


def test_extra_env_is_the_hicache_trace():
    fw = FrameworkAdapter()
    assert fw.extra_env("--enable-hierarchical-cache --tp 8") == {"SGLANG_KV_TRACE_PATH": KV_TRACE_PATH}
    assert fw.extra_env("--tp 8") == {}


def test_both_frameworks_share_the_log_and_health_path():
    for fw in (VLLM(), SGLang()):
        assert (fw.server_log, fw.health_path) == ("/tmp/server.log", "/health")


def test_a_new_framework_writes_its_serve_command_and_help():
    """What an adapter must supply; the base wraps it into the harness's launch."""
    with pytest.raises(NotImplementedError):
        FrameworkAdapter().serve_cmd({}, "")
    with pytest.raises(NotImplementedError):
        FrameworkAdapter().help_cmd()

    class Toy(FrameworkAdapter):
        name = "toy"

        def serve_cmd(self, config, server_flags):
            return f"toy --port {config.get('port', 8888)} {server_flags}"

    assert Toy().launch_cmd({"port": 1}, {"A": "1"}, "--x") == (
        "nohup env A=1 toy --port 1 --x > /tmp/server.log 2>&1 & echo $!"
    )
