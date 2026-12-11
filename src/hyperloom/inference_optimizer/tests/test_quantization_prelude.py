"""Tests for the --quantize quantization prelude."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from hyperloom_common.env import EnvValueError, env_bool


@pytest.fixture(autouse=True)
def _enable_quant_by_default(monkeypatch):
    """Default the deterministic master switch ON so CLI-hook tests reach the adapter."""
    monkeypatch.setenv("HYPERLOOM_QUANTIZE_ENABLED", "1")


# fakes


def _fake_result(status: str, qdir: str | None, *, final="x", eval_gap=None, run_dir: str | None = None):
    """Build a stand-in for quantization_agent.QuantSkillRunResult."""
    assessment = types.SimpleNamespace(final=final, eval_gap=eval_gap)
    return types.SimpleNamespace(
        status=status,
        quantized_model_dir=Path(qdir) if qdir else None,
        assessment=assessment,
        run_dir=Path(run_dir) if run_dir else None,
    )


def _patch_quantize(monkeypatch: pytest.MonkeyPatch, result):
    """Replace quantize_via_prompt with an async stub that records its call and returns ``result``."""
    import hyperloom.agents.quantization as quantization_agent

    calls: list[dict] = []

    async def _fake(prompt, **kwargs):
        calls.append({"prompt": prompt, **kwargs})
        return result

    monkeypatch.setattr(quantization_agent, "quantize_via_prompt", _fake)
    return calls


# Group A2 — scheme registry


# Group A3 — arch-constrained schemes


# Group B — adapter status mapping


# Group D — deterministic env switch ($HYPERLOOM_QUANTIZE_ENABLED)


def test_an_unreadable_quantize_switch_is_not_silently_off(monkeypatch):
    """Publishing an unquantized model as quantized is worse than refusing to start."""
    monkeypatch.setenv("HYPERLOOM_QUANTIZE_ENABLED", "bogus")
    with pytest.raises(EnvValueError, match="HYPERLOOM_QUANTIZE_ENABLED"):
        env_bool("HYPERLOOM_QUANTIZE_ENABLED")
