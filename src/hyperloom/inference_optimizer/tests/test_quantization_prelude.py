"""Tests for the --quantize quantization prelude."""

from __future__ import annotations

import asyncio
import types
from pathlib import Path

import pytest

from hyperloom_common.env import EnvValueError, env_bool
from hyperloom.orchestrator.phases import quantization_request_handlers as qrh
from hyperloom.orchestrator.phases import quantization_schemes as qs


@pytest.fixture(autouse=True)
def _enable_quant_by_default(monkeypatch):
    """Default the deterministic master switch ON so CLI-hook tests reach the adapter."""
    monkeypatch.setenv("HYPERLOOM_QUANTIZE_ENABLED", "1")


@pytest.fixture(autouse=True)
def _restore_model_path(monkeypatch):
    """The prelude exports the quantized model as ``$MODEL_PATH``; no later test may see it."""
    monkeypatch.delenv("MODEL_PATH", raising=False)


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


def test_resolve_scheme_none_returns_none():
    assert qs.resolve_scheme_prompt(None) is None
    assert qs.resolve_scheme_prompt("none") is None


# Group A3 — arch-constrained schemes


def test_an_arch_with_an_fp4_rate_offers_every_scheme():
    """gfx950 is every board of that die, the MI350X as much as the MI355X."""
    assert qs.supported_schemes("gfx950") == list(qs.SUPPORTED_SCHEMES)


@pytest.mark.parametrize("gfx", ["gfx942", "gfx1201", "gfx1100", "gfx1151", "gfx9999"])
def test_an_arch_without_an_fp4_rate_offers_no_fp4_scheme(gfx):
    s = qs.supported_schemes(gfx)
    assert "fp8" in s and "ptpc_fp8" in s
    assert not qs.FP4_SCHEMES & set(s)


@pytest.mark.parametrize("scheme", sorted(qs.FP4_SCHEMES))
def test_validate_scheme_fp4_on_gfx942_raises_naming_the_arch(scheme):
    with pytest.raises(qs.SchemeNotSupportedError, match="gfx942"):
        qs.validate_scheme(scheme, "gfx942")


@pytest.mark.parametrize(
    ("scheme", "gfx"),
    [
        pytest.param("mxfp4", "gfx950", id="mxfp4-on-gfx950"),
        pytest.param("mxfp4_fp8", "gfx950", id="mxfp4_fp8-on-gfx950"),
        pytest.param("fp8", "gfx942", id="fp8-on-gfx942"),
        pytest.param("fp8", "gfx950", id="fp8-on-gfx950"),
        pytest.param("fp8", "", id="fp8-on-empty-arch"),
        pytest.param("fp8", None, id="fp8-on-no-arch"),
        pytest.param(None, "gfx942", id="no-scheme"),
        pytest.param("none", "gfx942", id="none-scheme"),
    ],
)
def test_validate_scheme_accepts(scheme, gfx):
    qs.validate_scheme(scheme, gfx)


@pytest.mark.parametrize("gfx", ["", None])
def test_an_unknown_arch_constrains_nothing(gfx):
    """A session that read no card cannot know the scheme is unsupported, so it does not refuse it."""
    qs.validate_scheme("mxfp4", gfx)
    assert qs.supported_schemes(gfx) == list(qs.SUPPORTED_SCHEMES)


def test_validate_scheme_unknown_raises_valueerror():
    with pytest.raises(ValueError):
        qs.validate_scheme("bogus", "gfx950")


# Group B — adapter status mapping


def test_adapter_success_returns_quantized_dir(tmp_path, monkeypatch):
    from hyperloom.agents.quantization import QuantSkillRunOptions

    calls = _patch_quantize(monkeypatch, _fake_result("success", str(tmp_path / "q"), final=None, eval_gap=0.01))
    out = asyncio.run(qrh.run_quantization_prelude_async(prompt="fp8", source_model="/models/src", workspace=tmp_path))
    assert out == str(tmp_path / "q")
    # source model + export dir folded into the effective prompt; the export dir is inside the run's own directory.
    assert "/models/src" in calls[0]["prompt"]
    assert "`quantized/` in your workspace" in calls[0]["prompt"]
    assert str(tmp_path) not in calls[0]["prompt"]
    assert "fp8" in calls[0]["prompt"]
    assert calls[0]["options"] == QuantSkillRunOptions(interactive=False)
    assert calls[0]["workspace"] == tmp_path


def test_adapter_partial_with_model_returns_dir(tmp_path, monkeypatch):
    _patch_quantize(monkeypatch, _fake_result("partial", str(tmp_path / "q"), final="eval_gap_exceeded"))
    out = asyncio.run(qrh.run_quantization_prelude_async(prompt="fp8", source_model="/m", workspace=tmp_path))
    assert out == str(tmp_path / "q")


def test_adapter_partial_without_model_exits_4(tmp_path, monkeypatch):
    _patch_quantize(monkeypatch, _fake_result("partial", None, final="must_validate_skipped"))
    with pytest.raises(SystemExit) as ei:
        asyncio.run(qrh.run_quantization_prelude_async(prompt="fp8", source_model="/m", workspace=tmp_path))
    assert ei.value.code == 4


def test_adapter_failed_exits_4(tmp_path, monkeypatch, capsys):
    run_dir = str(tmp_path / "runs" / "r1")
    _patch_quantize(monkeypatch, _fake_result("failed", None, final="exec_model_load_failed", run_dir=run_dir))
    with pytest.raises(SystemExit) as ei:
        asyncio.run(qrh.run_quantization_prelude_async(prompt="fp8", source_model="/m", workspace=tmp_path))
    assert ei.value.code == 4
    # The failure names the run directory that holds this run's diagnosis.
    assert run_dir in capsys.readouterr().err


# Group D — deterministic env switch ($HYPERLOOM_QUANTIZE_ENABLED)


def test_an_unreadable_quantize_switch_is_not_silently_off(monkeypatch):
    """Publishing an unquantized model as quantized is worse than refusing to start."""
    monkeypatch.setenv("HYPERLOOM_QUANTIZE_ENABLED", "bogus")
    with pytest.raises(EnvValueError, match="HYPERLOOM_QUANTIZE_ENABLED"):
        env_bool("HYPERLOOM_QUANTIZE_ENABLED")
