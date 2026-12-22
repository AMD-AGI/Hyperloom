# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The HF repo id a ``--model`` value names."""

from __future__ import annotations

import json

import pytest

from hyperloom.common.model_paths import hf_cache_repo_id, hf_repo_id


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
