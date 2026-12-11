# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the small helpers inside ``kernel.request_handlers``."""

from __future__ import annotations

import sys
import types

import pytest

from hyperloom.common.codex_session import (
    CODEX_SANDBOX_MODE_ENV,
)
from hyperloom.frameworks.framework_paths import resolve_known_source_prefixes
from hyperloom.orchestrator.kernel import serving_log_evidence as serving_log_evidence


_FUSION_PROVIDER_ENV_KEYS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "CLAUDE_MODEL",
    "CODEX_MODEL",
    CODEX_SANDBOX_MODE_ENV,
)
_OPENAI_ONLY_ENV = {
    "OPENAI_BASE_URL": "https://gateway.invalid/Unified/v1",
    "OPENAI_API_KEY": "openai-side-key",
}
_ANTHROPIC_ONLY_ENV = {
    "ANTHROPIC_BASE_URL": "https://gateway.invalid/Anthropic",
    "ANTHROPIC_API_KEY": "anthropic-side-key",
}


def _pin_fusion_provider_env(monkeypatch, shape):
    """Set one exact provider shape without inheriting the developer's gateway."""
    for key in _FUSION_PROVIDER_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    for key, value in shape.items():
        monkeypatch.setenv(key, value)


#: Each payload the GEMM lane handed the forge command builder in the running test.
_FORGE_GEMM_PAYLOADS: list[dict] = []


#: A candidate server.log must now carry an aiter dispatch line; these tests
#: are about priority order, so every candidate gets one.
_AITER_LINE = (
    "shape is M:128, N:512, K:4096 dtype='torch.bfloat16' otype='torch.bfloat16' "
    "bias=False, scaleAB=False, bpreshuffle=False found padded_M: 128, N:512, "
    "K:4096 is tuned on cu_num = 256 in /tmp/aiter_configs/bf16_tuned_gemm.csv, "
    "libtype is opus, kernel name is opus_gemm\n"
)


def _ensure_torch_module(monkeypatch):
    try:
        import torch
    except ModuleNotFoundError:
        torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(device_count=lambda: 0),
        )
        monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


class TestReusableSourceRootsAtom:
    """atom layout prefixes participate in cross-task kernel reuse alongside aiter/sglang/vllm."""

    @pytest.mark.parametrize(
        "layout",
        ["/opt/venv/lib/python3.10/site-packages/atom/", "/opt/venv/lib/python3.12/site-packages/atom/"],
        ids=["python-3.10", "python-3.12"],
    )
    def test_includes_the_atom_wheel_layouts(self, layout):
        assert any(layout in r for r in resolve_known_source_prefixes())
