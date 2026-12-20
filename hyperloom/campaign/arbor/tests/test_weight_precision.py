# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The weights' precision is the campaign's: a change to it is found, and reverted
before the server starts."""

from __future__ import annotations

import json
import subprocess

from arbor.execute.workspace import HOST
from arbor.measure import precision
from arbor.policy.claude_loop import _weight_precision_changes

BASE = "--tensor-parallel-size 1 --max-num-seqs 64 --kv-cache-dtype auto"


def test_a_weight_quantization_added_is_a_change():
    # BF16 weights served as FP8 per channel.
    assert precision.changes(BASE, BASE + " --quantization fp8_per_channel") == [
        "--quantization: (not set) -> fp8_per_channel"]
    assert precision.changes(BASE, BASE + " -q=mxfp4") == ["--quantization: (not set) -> mxfp4"]


def test_removing_changing_or_reconfiguring_weight_precision_is_a_change():
    quantized = BASE + " --quantization fp8"
    assert precision.changes(quantized, BASE)                                   # de-quantized
    assert precision.changes(quantized, BASE + " --quantization mxfp8")        # another format
    assert precision.changes(BASE, BASE + " --quantization-config '{\"a\": 1}'")
    assert precision.changes(BASE, BASE + " --online_quant_config '{\"global_quant_config\": \"ptpc_fp8\"}'")
    assert precision.changes(BASE, BASE + " --dtype float16")
    assert precision.changes(BASE + " --model-path /models/a-bf16", BASE + " --model-path /models/a-fp8")


def test_intermediates_and_unchanged_weight_flags_are_not():
    assert precision.changes(BASE, BASE.replace("--kv-cache-dtype auto", "--kv-cache-dtype fp8")) == []
    assert precision.changes(BASE, BASE + " --enable-aiter-allreduce-fusion --attention-backend aiter") == []
    quantized = "--quantization fp8 " + BASE
    assert precision.changes(quantized, BASE + " --quantization=fp8 --max-num-seqs 128") == []   # same weights


def test_the_harness_reads_the_last_commit_of_arbor_config(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q"), git("config", "user.email", "t@t"), git("config", "user.name", "t")
    (tmp_path / "arbor").mkdir()
    config = tmp_path / "arbor" / "config.json"
    config.write_text(json.dumps({"server_flags": BASE, "server_env": {}}))
    git("add", "-A"), git("commit", "-qm", "seed")
    config.write_text(json.dumps({"server_flags": BASE + " --kv-cache-dtype fp8", "server_env": {}}))
    git("commit", "-qam", "iter-1: an FP8 KV cache")
    assert _weight_precision_changes(HOST, str(tmp_path)) == []
    config.write_text(json.dumps({"server_flags": BASE + " --quantization fp8_per_channel", "server_env": {}}))
    git("commit", "-qam", "iter-2: FP8 weights")
    assert _weight_precision_changes(HOST, str(tmp_path)) == ["--quantization: (not set) -> fp8_per_channel"]


def test_the_spellings_a_parser_reads_as_a_listed_flag():
    # Four forms vLLM or SGLang read as a listed flag.
    assert precision.changes(BASE, BASE + " -qfp8_per_channel") == ["--quantization: (not set) -> fp8_per_channel"]
    assert precision.changes(BASE, BASE + " --dty float16") == ["--dtype: (not set) -> float16"]
    assert precision.changes(BASE, BASE + " --quantization_config '{\"a\": 1}'") == [
        "--quantization-config: (not set) -> {\"a\":1}"]
    assert precision.changes(BASE, BASE + " --quantization-config.linear fp8_per_channel") == [
        "--quantization-config: (not set) -> .linear fp8_per_channel"]
    # A prefix several listed flags share counts for each of them: the cautious reading.
    assert {c.split(":")[0] for c in precision.changes(BASE, BASE + " --quant fp8")} == {
        "--quantization", "--quantization-config", "--quantization-param-path", "--quantize-and-serve"}


def test_one_setting_under_two_spellings_is_one_setting():
    root = BASE + " --quantization fp8"
    assert precision.changes(root, BASE + " -q fp8 --quantization fp8") == []
    assert precision.changes(root, BASE + " --quantization=fp8") == []


def test_the_flags_toolbox_added_and_the_overrides():
    assert precision.changes(BASE, BASE + " --revision abc123") == ["the checkpoint's revision: (not set) -> abc123"]
    for flag in ("--modelopt-quant fp8", "--torchao-config int4wo-128", "--quantize-and-serve", "--config c.yaml"):
        assert precision.changes(BASE, f"{BASE} {flag}"), flag
    # An override that touches only the context length is not a precision change; one that names a dtype is.
    assert precision.changes(BASE, BASE + " --hf-overrides '{\"max_position_embeddings\": 65536}'") == []
    assert precision.changes(BASE, BASE + " --hf-overrides '{\"torch_dtype\": \"float16\"}'") == [
        "--hf-overrides (compression_config, dtype, quantization_config, torch_dtype): (not set) -> torch_dtype=\"float16\""]
    assert precision.changes(BASE, BASE + " --json-model-override-args '{\"text_config\": {\"quantization_config\": {}}}'")
    assert precision.changes(BASE, BASE + " --hf-overrides.torch_dtype float16")
    assert precision.changes(BASE, BASE + " --hf-overrides.rope_scaling.factor 2") == []


def test_what_the_copy_of_toolbox_adds():
    """Arbor reads launches with Hyperloom toolbox's module; a few of its cases."""
    assert precision.changes(BASE, BASE + " --mode speed") == []                         # an option, not a prefix
    assert precision.changes(BASE, BASE + " --load-format safetensors") == []            # speed only
    assert precision.changes(BASE, BASE + " --load-format flash_rl") == ["--load-format: (not set) -> flash_rl"]
    assert precision.changes(BASE, BASE + " --hf-overrides '{\"compression_config\": {}}'")
    assert precision.changes(BASE, BASE + " --hf-overrides.x -qfp8") == [
        "--hf-overrides.x -qfp8: read one way by vLLM and another by argparse (write --flag.key=value)"]


def test_the_copy_is_unedited():
    from pathlib import Path
    text = (Path(precision.__file__).parent / "weight_precision.py").read_text()
    assert text.startswith("# Copied from AMD-AGI/Hyperloom ") and "scripts/sync_weight_precision.py" in text
    # The header names the module by its path below Hyperloom's package, whose folder has had more than one name.
    assert ":toolbox/weight_precision.py by " in text.splitlines()[0]
    assert "from arbor.measure._hyperloom_shim import" in text and "from hyperloom" not in text
