# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The HF repo id a ``--model`` value names."""

from __future__ import annotations

import json

import pytest

from hyperloom.common.model_paths import hf_cache_repo_id, hf_repo_id, model_key, model_name


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("deepseek-ai/DeepSeek-R1-0528", "deepseek-ai/DeepSeek-R1-0528"),
        ("deepseek-ai/DeepSeek-R1-0528/", "deepseek-ai/DeepSeek-R1-0528"),
        ("DeepSeek-R1-0528", None),
        ("/models/DeepSeek-R1-0528", None),
        ("./DeepSeek-R1-0528", None),
        ("~/DeepSeek-R1-0528", None),
        ("", None),
        (None, None),
    ],
)
def test_hf_repo_id_of_a_value_that_is_no_directory(model, expected):
    assert hf_repo_id(model) == expected


@pytest.mark.parametrize(
    ("layout", "config", "expected"),
    [
        ("hub/models--deepseek-ai--DeepSeek-R1-0528/snapshots/abc", None, "deepseek-ai/DeepSeek-R1-0528"),
        ("models/R1", {"_name_or_path": "deepseek-ai/DeepSeek-R1-0528"}, "deepseek-ai/DeepSeek-R1-0528"),
        ("models/R1", {"_name_or_path": "/scratch/r1"}, None),
        ("models/R1", None, None),
    ],
)
def test_hf_repo_id_of_a_local_checkpoint_keeps_org_and_case(tmp_path, layout, config, expected):
    model = tmp_path / layout
    model.mkdir(parents=True)
    if config is not None:
        (model / "config.json").write_text(json.dumps(config))

    assert hf_repo_id(model) == expected


def test_a_relative_directory_shaped_like_a_repo_id_is_no_repo_id(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "org" / "repo").mkdir(parents=True)

    assert hf_repo_id("org/repo") is None


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("/mnt/hf_cache/models--Qwen--Qwen3-14B-FP8/snapshots/9a283b4a", "Qwen/Qwen3-14B-FP8"),
        ("/mnt/hf_cache/models--Qwen--Qwen3-14B-FP8", "Qwen/Qwen3-14B-FP8"),
        ("hub/models--gpt2/snapshots/abc/", "gpt2"),
        ("/data/models--archive/Qwen3-8B", None),
        ("/data/models--archive/Llama-3.1-8B", None),
        ("/mnt/hf_cache/models--deepseek-ai--DeepSeek-R1/snapshots/abc/mxfp4/DeepSeek-R1-MXFP4", None),
        ("Qwen/Qwen3-14B-FP8", None),
        ("/shared_nfs/hyperloom/models/Qwen3-14B-FP8", None),
        ("Qwen3-14B-FP8", None),
        ("", None),
        (None, None),
    ],
)
def test_hf_cache_repo_id_reads_the_cache_layout_from_the_path_alone(model, expected):
    """No such path exists here: the repo comes from the ``models--org--repo`` segment, not from the filesystem."""
    assert hf_cache_repo_id(model) == expected


SNAPSHOT = "/mnt/hf_cache/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7da0ab6c3e5a1f2b9d4c8e7a6b5c4d3"


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (SNAPSHOT, "DeepSeek-V4.1-Flash"),
        (SNAPSHOT + "/", "DeepSeek-V4.1-Flash"),
        ("hub/models--gpt2/snapshots/abc", "gpt2"),
        ("/shared_nfs/hyperloom/models/DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash"),
        ("/shared_nfs/hyperloom/models/DeepSeek-V4.1-Flash/", "DeepSeek-V4.1-Flash"),
        ("/shared_nfs/hyperloom/models/DeepSeek-V4.1-Flash/.", "DeepSeek-V4.1-Flash"),
        ("/data/models--archive/Qwen3-8B", "Qwen3-8B"),
        ("/data/models--archive/Llama-3.1-8B", "Llama-3.1-8B"),
        ("/mnt/hf_cache/models--deepseek-ai--DeepSeek-R1/snapshots/abc/mxfp4/DeepSeek-R1-MXFP4", "DeepSeek-R1-MXFP4"),
        ("deepseek-ai/DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash"),
        ("DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash"),
        ("", ""),
        (None, ""),
    ],
)
def test_a_model_goes_by_its_repo_name_when_its_path_is_a_cache_snapshot_and_by_its_last_component_otherwise(
    model, expected
):
    assert model_name(model) == expected


def test_two_snapshots_of_one_repo_are_one_model_and_any_other_value_is_its_own_key():
    other = SNAPSHOT.rsplit("/", 1)[0] + "/99aa00bb11cc22dd33ee44ff55aa66bb77cc88dd"
    assert model_key(SNAPSHOT) == model_key(other) == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert (
        model_key("/shared_nfs/hyperloom/models/DeepSeek-V4.1-Flash")
        == "/shared_nfs/hyperloom/models/DeepSeek-V4.1-Flash"
    )
    assert model_key(None) == ""


def test_models_below_a_directory_named_like_a_cache_repo_are_not_one_model():
    assert model_key("/data/models--archive/Qwen3-8B") != model_key("/data/models--archive/Llama-3.1-8B")
    assert model_key(
        "/mnt/hf_cache/models--deepseek-ai--DeepSeek-R1/snapshots/abc/mxfp4/DeepSeek-R1-MXFP4"
    ) != model_key("/mnt/hf_cache/models--deepseek-ai--DeepSeek-R1/snapshots/abc")
