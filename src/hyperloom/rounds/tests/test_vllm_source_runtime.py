# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A vLLM launch runs from one source root."""

from __future__ import annotations


import pytest

from hyperloom.rounds.workload.framework_runtime import _apply_vllm_source_runtime


@pytest.mark.parametrize("switch", ["1", "true"])
def test_vllm_launch_uses_one_source_root(monkeypatch, switch) -> None:
    monkeypatch.setenv("HYPERLOOM_VLLM_IMAGE_SOURCE", switch)
    monkeypatch.setenv("FRAMEWORK_REPO_PATH", "/app/vllm")
    monkeypatch.setenv("PYTHONPATH", "/workspace:/opt/python")
    # The launch also writes the root into the process under these two names. Each is set before it is removed, so
    # that monkeypatch owns it: what is written into it ends with the test.
    for name in ("VLLM_REPO_PATH", "VLLM_DIR"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    bench = {"framework": "vllm"}
    envs: dict[str, str] = {}

    _apply_vllm_source_runtime(bench, envs)

    assert {key: envs[key] for key in ("FRAMEWORK_REPO_PATH", "VLLM_REPO_PATH", "VLLM_DIR")} == {
        "FRAMEWORK_REPO_PATH": "/app/vllm",
        "VLLM_REPO_PATH": "/app/vllm",
        "VLLM_DIR": "/app/vllm",
    }
    assert envs["PYTHONPATH"] == "/app/vllm:/workspace:/opt/python"


def test_non_vllm_launch_is_unchanged(monkeypatch) -> None:
    monkeypatch.setenv("HYPERLOOM_VLLM_IMAGE_SOURCE", "1")
    monkeypatch.setenv("FRAMEWORK_REPO_PATH", "/app/vllm")
    envs = {"PYTHONPATH": "/original"}

    _apply_vllm_source_runtime({"framework": "sglang"}, envs)

    assert envs == {"PYTHONPATH": "/original"}
