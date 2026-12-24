# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host's base launch, checked at Arbor's start (arbor/base_launch.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arbor import base_launch, component, frameworks

RUNNER_OWNED = {
    "args": ["--host", "--port", "--model-path", "--served-model-name", "--watchdog-timeout"],
    "env": ["ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "PORT", "HF_HOME"],
}


def _record(tmp_path: Path, **over) -> Path:
    doc = {
        "schema": base_launch.SCHEMA,
        "framework": "sglang",
        "entrypoint": ["python3", "-m", "sglang.launch_server"],
        "model": {"id": "org/model-q", "path": "/models/q"},
        "args": [
            "--tp",
            "1",
            "--chunked-prefill-size",
            "32768",
            "--mem-fraction-static",
            "0.85",
            "--host",
            "0.0.0.0",
            "--port",
            "30000",
            "--watchdog-timeout",
            "900",
        ],
        "env": {"SGLANG_USE_AITER": "1", "SGLANG_SIMULATE_ACC_LEN": "2.32", "HIP_VISIBLE_DEVICES": "0"},
        "runner_owned": RUNNER_OWNED,
        "digest": "sha256:abc",
    }
    doc.update(over)
    path = tmp_path / "base_launch.json"
    path.write_text(json.dumps(doc))
    return path


def _config(record: Path, **over) -> dict:
    config = {
        "framework": "sglang",
        "model_path": "/models/q",
        "model_name": "q",
        "port": 8006,
        "server_flags": "--tp 1 --mem-fraction-static 0.85 --chunked-prefill-size=32768",
        "server_env": {"SGLANG_USE_AITER": "1", "SGLANG_SIMULATE_ACC_LEN": "2.32"},
        "mode": "component",
        "component": {"base_launch": {"path": str(record), "digest": "sha256:abc"}},
    }
    for k, v in over.items():
        config[k] = v
    return config


def test_the_same_launch_passes_and_is_recorded(tmp_path):
    """Order, `--a=b`, the flags and variables the host or Arbor owns, and the pack's eval settings (MB's adapter puts
    GSM8K_MIN in server_env) do not count."""
    config = _config(_record(tmp_path))
    config["server_env"]["GSM8K_MIN"] = "0.5"
    doc, refused = base_launch.check(config)
    assert refused == []
    assert doc["same"] is True and doc["differences"] == [] and doc["record_digest"] == "sha256:abc"
    session = tmp_path / "session"
    written = base_launch.write(config, session)
    assert written["same"] is True
    assert json.loads((session / base_launch.HOST_LAUNCH_FILE).read_text())["entrypoint"] == [
        "python3",
        "-m",
        "sglang.launch_server",
    ]


def test_a_variable_only_arbor_sets_refuses_the_start(tmp_path):
    # Arbor's base set SGLANG_SIMULATE_ACC_TOKEN_MODE, the gate's did not.
    config = _config(_record(tmp_path))
    config["server_env"]["SGLANG_SIMULATE_ACC_TOKEN_MODE"] = "real-draft-token"
    _, refused = base_launch.check(config)
    assert refused == [
        "the launch differs from the host's base launch: the variable "
        "SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token is in Arbor's environment, not in the host's"
    ]


def test_a_flag_dropped_or_changed_on_one_side_refuses(tmp_path):
    # A flag removed from Arbor's launch file only.
    config = _config(
        _record(
            tmp_path,
            args=["--tp", "1", "--chunked-prefill-size", "32768", "--mem-fraction-static", "0.85", "--enable-x"],
        )
    )
    config["server_flags"] = "--tp 1 --mem-fraction-static 0.80 --chunked-prefill-size 32768"
    _, refused = base_launch.check(config)
    text = "\n".join(refused)
    assert "the flag --mem-fraction-static 0.80 is in Arbor's launch, not in the host's" in text
    assert "the flag --mem-fraction-static 0.85 is in the host's launch, not in Arbor's" in text
    assert "the flag --enable-x is in the host's launch, not in Arbor's" in text


def test_vllm_the_model_tp_spellings_and_json_values(tmp_path):
    spec = '{"method": "mtp", "num_speculative_tokens": 3, "rejection_sample_method": "synthetic"}'
    record = _record(
        tmp_path,
        framework="vllm",
        entrypoint=["vllm", "serve"],
        args=[
            "/models/q",
            "-tp",
            "4",
            "--speculative-config",
            '{"rejection_sample_method":"synthetic","num_speculative_tokens":3,"method":"mtp"}',
        ],
        env={"VLLM_ROCM_USE_AITER": "1"},
    )
    config = _config(
        record,
        framework="vllm",
        tp=4,
        server_flags=f"--speculative-config '{spec}'",
        server_env={"VLLM_ROCM_USE_AITER": "1"},
    )
    assert base_launch.check(config)[1] == []
    # MB names vLLM's TP in the flags too, so Arbor's command gives it twice: the same flag, once.
    config["server_flags"] = f"--tensor-parallel-size 4 --speculative-config '{spec}'"
    assert base_launch.check(config)[1] == []
    # MB writes a JSON value compact and unquoted; a POSIX split would strip its quotes.
    config["server_flags"] = (
        '--speculative-config {"method":"mtp","num_speculative_tokens":3,"rejection_sample_method":"synthetic"}'
    )
    assert base_launch.check(config)[1] == []
    config["server_flags"] = f"--speculative-config '{spec}'"
    config["tp"] = 8
    assert base_launch.check(config)[1] == [
        (
            "the launch differs from the host's base launch: the flag --tensor-parallel-size 8 is in Arbor's launch, "
            "not in the host's"
        ),
        (
            "the launch differs from the host's base launch: the flag --tensor-parallel-size 4 is in the host's launch, "
            "not in Arbor's"
        ),
    ]


def test_the_entrypoint_is_the_hosts_when_given(tmp_path):
    record = _record(tmp_path, entrypoint=["python3", "-m", "sglang.launch_server", "--enable-metrics"])
    config = _config(record)
    _, refused = base_launch.check(config)
    assert refused and "the entrypoint is 'python3 -m sglang.launch_server'" in refused[0]
    config["component"]["entrypoint"] = ["python3", "-m", "sglang.launch_server", "--enable-metrics"]
    assert base_launch.check(config)[1] == []
    assert (
        frameworks.get(config)
        .serve_cmd(config, "--tp 1")
        .startswith("python3 -m sglang.launch_server --enable-metrics --model-path /models/q ")
    )
    vllm = {"framework": "vllm", "model_path": "/m", "component": {"entrypoint": ["python3", "-m", "vllm.x"]}}
    assert frameworks.get(vllm).serve_cmd(vllm, "").startswith("python3 -m vllm.x /m ")
    # Without the key, the framework's own command, as before.
    assert frameworks.get({"framework": "vllm"}).entrypoint({"framework": "vllm"}) == "vllm serve"


def test_a_record_that_changed_or_does_not_read_refuses(tmp_path):
    config = _config(_record(tmp_path, digest="sha256:other"))
    assert "has digest 'sha256:other', not 'sha256:abc'" in base_launch.check(config)[1][0]
    config = _config(tmp_path / "missing.json")
    doc, refused = base_launch.check(config)
    assert len(refused) == 1 and "does not read" in refused[0] and doc["same"] is False
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "other/1"}))
    assert "is not a hyperloom-base-launch/1 record" in base_launch.check(_config(bad))[1][0]


def test_secrets_are_masked_and_knobs_are_not(tmp_path):
    config = _config(_record(tmp_path))
    config["server_env"].update(
        HF_TOKEN="hf_abc",
        ANTHROPIC_CUSTOM_HEADERS="k: v",
        AWS_SECRET_ACCESS_KEY="s",
        VLLM_MAX_NUM_BATCHED_TOKENS="8192",
        SGLANG_SIMULATE_ACC_TOKEN_MODE="real-draft-token",
    )
    doc, refused = base_launch.check(config)
    for k in ("HF_TOKEN", "ANTHROPIC_CUSTOM_HEADERS", "AWS_SECRET_ACCESS_KEY"):
        assert doc["env"][k].startswith("<masked sha256:"), k
    assert "hf_abc" not in json.dumps(doc) and "hf_abc" not in "\n".join(refused)
    assert doc["env"]["VLLM_MAX_NUM_BATCHED_TOKENS"] == "8192"
    assert doc["env"]["SGLANG_SIMULATE_ACC_TOKEN_MODE"] == "real-draft-token"


def test_no_record_named_checks_nothing(tmp_path):
    assert base_launch.check({"mode": "component", "component": {}}) == (None, [])
    written = base_launch.write({"mode": "component", "component": {}}, tmp_path)
    assert written is None
    assert not (tmp_path / base_launch.HOST_LAUNCH_FILE).exists()


@pytest.mark.parametrize(
    "block,error",
    [
        ({"base_launch": "x.json"}, "component.base_launch must be an object"),
        ({"base_launch": {"digest": "d"}}, "component.base_launch.path must name"),
        ({"entrypoint": "vllm serve"}, "component.entrypoint must be a non-empty list"),
        ({"entrypoint": []}, "component.entrypoint must be a non-empty list"),
    ],
)
def test_a_malformed_block_is_a_config_error(block, error):
    errors = component.config_errors({"mode": "component", "component": block})
    assert any(e.startswith(error) for e in errors), errors


def test_the_golden_layer_is_part_of_the_base(tmp_path):
    """With golden_al set, its args and env hold the golden keys, and the top level does not."""
    golden = {
        "value": 2.32,
        "method": "simulate",
        "args": ["--speculative-algorithm", "EAGLE"],
        "env": {"SGLANG_SIMULATE_ACC_LEN": "2.32"},
    }
    record = _record(tmp_path, env={"SGLANG_USE_AITER": "1"}, golden_al=golden)
    config = _config(record)
    config["server_flags"] += " --speculative-algorithm EAGLE"
    assert base_launch.check(config)[1] == []
    config["server_flags"] = config["server_flags"].replace(" --speculative-algorithm EAGLE", "")
    assert base_launch.check(config)[1] == [
        "the launch differs from the host's base launch: the flag --speculative-algorithm EAGLE is in the "
        "host's launch, not in Arbor's"
    ]
    config["server_flags"] += " --speculative-algorithm EAGLE"
    config["server_env"]["SGLANG_SIMULATE_ACC_LEN"] = "2.88"
    assert base_launch.check(config)[1] == [
        "the launch differs from the host's base launch: the variable SGLANG_SIMULATE_ACC_LEN is 2.88 in "
        "Arbor's environment and 2.32 in the host's"
    ]


def test_a_redacted_value_compares_by_its_digest(tmp_path):
    import hashlib

    digest = hashlib.sha256(b"s3cret-value").hexdigest()
    record = _record(
        tmp_path, env={"SGLANG_USE_AITER": "1", "SGLANG_SIMULATE_ACC_LEN": "2.32", "VENDOR_LICENSE": {"sha256": digest}}
    )
    config = _config(record)
    config["server_env"]["VENDOR_LICENSE"] = "s3cret-value"
    assert base_launch.check(config)[1] == []
    config["server_env"]["VENDOR_LICENSE"] = "another"
    (difference,) = base_launch.check(config)[1]
    assert difference.endswith("in the host's") and f"<redacted sha256:{digest[:12]}>" in difference
    assert "another" in difference and "s3cret-value" not in difference


GOLDEN = {
    "value": 2.32,
    "method": "simulate",
    "args": ["--speculative-num-draft-tokens", "3"],
    "env": {"SGLANG_SIMULATE_ACC_LEN": "2.32", "SGLANG_SIMULATE_ACC_METHOD": "multinomial"},
}


def test_a_change_to_a_golden_key_is_named(tmp_path):
    """MB refuses a candidate that touches a key golden_al owns."""
    record = {"golden_al": GOLDEN}
    before = {
        "server_flags": "--tp 1 --speculative-num-draft-tokens 3",
        "server_env": {"SGLANG_SIMULATE_ACC_LEN": "2.32"},
    }
    assert base_launch.golden_changes(record, before, dict(before)) == []
    after = {
        "server_flags": "--tp 2 --speculative-num-draft-tokens=5",
        "server_env": {"SGLANG_SIMULATE_ACC_LEN": "2.32", "SGLANG_SIMULATE_ACC_METHOD": "uniform", "OTHER": "1"},
    }
    assert base_launch.golden_changes(record, before, after) == [
        "the golden flag --speculative-num-draft-tokens: 3 -> 5",
        "the golden variable SGLANG_SIMULATE_ACC_METHOD: (not set) -> uniform",
    ]
    assert base_launch.golden_changes({}, before, after) == []  # no golden layer: nothing is the host's


def test_the_harness_reverts_a_golden_change_in_component_mode_only(tmp_path):
    import subprocess

    from arbor.execute.workspace import HOST
    from arbor.policy.claude_loop import _golden_changes

    def git(*args):
        subprocess.run(["git", *args], cwd=ws, check=True, capture_output=True)

    ws = tmp_path / "ws"
    (ws / "arbor").mkdir(parents=True)
    git("init", "-q"), git("config", "user.email", "t@t"), git("config", "user.name", "t")
    cfg = ws / "arbor" / "config.json"
    cfg.write_text(json.dumps({"server_flags": "--speculative-num-draft-tokens 3", "server_env": {}}))
    git("add", "-A"), git("commit", "-qm", "seed")
    cfg.write_text(json.dumps({"server_flags": "--speculative-num-draft-tokens 6", "server_env": {}}))
    git("commit", "-qam", "iter-1: more draft tokens")
    record = _record(tmp_path, golden_al=GOLDEN)
    config = _config(record)
    assert _golden_changes(config, HOST, str(ws)) == ["the golden flag --speculative-num-draft-tokens: 3 -> 6"]
    assert _golden_changes({k: v for k, v in config.items() if k != "mode"}, HOST, str(ws)) == []  # standalone
    assert _golden_changes(_config(tmp_path / "missing.json"), HOST, str(ws)) == []  # no record to read


def test_arbor_s_own_value_may_be_redacted(tmp_path):
    """A host writes the record's redacted form into Arbor's server_env too (arbor/secret_env.py): the two digests
    compare, a plain value in the record compares by its digest, and host_launch.json shows the digest only."""
    import hashlib

    digest = hashlib.sha256(b"s3cret-value").hexdigest()
    base_env = {"SGLANG_USE_AITER": "1", "SGLANG_SIMULATE_ACC_LEN": "2.32"}
    config = _config(_record(tmp_path, env={**base_env, "VENDOR_LICENSE": {"sha256": digest}}))
    config["server_env"]["VENDOR_LICENSE"] = {"sha256": digest}
    doc, refused = base_launch.check(config)
    assert refused == [] and doc["env"]["VENDOR_LICENSE"] == f"<redacted sha256:{digest[:12]}>"
    other = hashlib.sha256(b"another").hexdigest()
    config["server_env"]["VENDOR_LICENSE"] = {"sha256": other}
    (difference,) = base_launch.check(config)[1]
    assert f"<redacted sha256:{other[:12]}>" in difference and f"<redacted sha256:{digest[:12]}>" in difference
    config = _config(_record(tmp_path, env={**base_env, "VENDOR_LICENSE": "s3cret-value"}))
    config["server_env"]["VENDOR_LICENSE"] = {"sha256": digest}
    assert base_launch.check(config)[1] == []
