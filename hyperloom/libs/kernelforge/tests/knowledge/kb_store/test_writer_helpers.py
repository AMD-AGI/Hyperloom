"""Unit tests for experience_sink pure helpers (identity, signature, summary)."""

from __future__ import annotations

import pytest

from kernelforge.knowledge.kb_store.identity import source_resolution
from kernelforge.agent_backends import AgentRunResult
from kernelforge.agent_backends.structured_output import StructuredOutputError
from kernelforge.knowledge.kb_store import run_summary


# --------------------------------------------------------------------------- # resolve_operation
# --------------------------------------------------------------------------- #
def test_resolve_operation_prefers_compute_kernel(monkeypatch):
    monkeypatch.setattr(source_resolution, "derive_kernel_names", lambda _src: ["launch_wrapper", "my_gemm"])
    assert source_resolution.resolve_operation("src", "/p/f.py") == "my_gemm"


def test_resolve_operation_uses_first_when_all_launchers(monkeypatch):
    monkeypatch.setattr(source_resolution, "derive_kernel_names", lambda _src: ["launch_a", "main"])
    assert source_resolution.resolve_operation("src", "/p/f.py") == "launch_a"


def test_resolve_operation_propagates_a_name_derivation_defect(monkeypatch):
    def _boom(_src):
        raise RuntimeError("derivation defect")

    monkeypatch.setattr(source_resolution, "derive_kernel_names", _boom)
    with pytest.raises(RuntimeError, match="^derivation defect$"):
        source_resolution.resolve_operation("src", "/p/f.py", target_functions=["op_x"])


def test_resolve_operation_falls_back_to_target_then_stem(monkeypatch):
    monkeypatch.setattr(source_resolution, "derive_kernel_names", lambda _src: [])
    assert source_resolution.resolve_operation("", "/p/f.py", target_functions=["", " op_x "]) == "op_x"
    assert source_resolution.resolve_operation("", "/p/my_file.py", target_functions=[]) == "my_file"


def test_resolve_operation_fallback_is_order_independent(monkeypatch):
    # A producer and consumer may hand the same target-function set in different orders; the resolved op (and thus the
    # slug) must not depend on that order.
    monkeypatch.setattr(source_resolution, "derive_kernel_names", lambda _src: [])
    a = source_resolution.resolve_operation("", "/p/f.py", target_functions=["gemm_kernel", "epilogue_kernel"])
    b = source_resolution.resolve_operation("", "/p/f.py", target_functions=["epilogue_kernel", "gemm_kernel"])
    assert a == b
    # launchers/wrappers are de-prioritized even when they sort first
    c = source_resolution.resolve_operation("", "/p/f.py", target_functions=["launch_gemm", "gemm_kernel"])
    assert c == "gemm_kernel"


# --------------------------------------------------------------------------- # detect_backend_language
# --------------------------------------------------------------------------- #
def test_detect_backend_language_kernel_backend_wins():
    assert source_resolution.detect_backend_language("flydsl") == "flydsl"


def test_detect_backend_language_requires_kernel_backend():
    assert source_resolution.detect_backend_language("") == "unknown"


def test_detect_framework_standalone_is_unknown():
    assert source_resolution.detect_framework("/tmp/standalone/k.py") == "unknown"


def test_detect_framework_from_path():
    assert source_resolution.detect_framework("/repo/aiter/csrc/k.hip") == "aiter"
    assert source_resolution.detect_framework("/x/sglang/y/k.py") == "sglang"


def test_detect_framework_explicit_override_wins_over_path():
    # A flattened/scratch workspace can drop the 'vllm/' dir from the path; an explicit --framework must still yield
    # the right framework so the slug does not diverge between producer and consumer.
    assert (
        source_resolution.detect_framework(
            "/tmp/scratch/k.py",
            framework_override="vllm",
        )
        == "vllm"
    )


def test_detect_framework_canonicalizes_aiter_meta_owner():
    assert (
        source_resolution.detect_framework(
            "/tmp/flattened/kernel.py",
            framework_override="aiter_meta",
        )
        == "aiter"
    )


def test_detect_framework_standalone_sentinel_is_unknown():
    # Explicit 'standalone' == a framework-less file == undetected path.
    assert (
        source_resolution.detect_framework(
            "/x/vllm/y/k.py",
            framework_override="standalone",
        )
        == "unknown"
    )


# --------------------------------------------------------------------------- # LLM summary helpers
# --------------------------------------------------------------------------- #
def test_normalize_summary_defaults_and_category_clamp():
    assert run_summary.normalize_summary({}) == {
        "category": "others",
        "strategy": "",
        "recipe": "",
        "lessons": "",
    }
    out = run_summary.normalize_summary({"category": "GEMM", "strategy": " s ", "recipe": 5, "lessons": ""})
    assert out["category"] == "gemm"
    assert out["strategy"] == "s"
    assert out["recipe"] == ""


def test_summarize_run_reads_the_answer_it_asked_for(monkeypatch):
    """Read the summary back in its shape and forward the shared usage accumulator."""
    captured = {}

    async def reply(*_a, **kwargs):
        captured.update(kwargs)
        return AgentRunResult(
            structured_output={"category": "attention", "strategy": "tile", "recipe": "", "lessons": ""}
        )

    monkeypatch.setattr(run_summary, "_query_llm", reply)
    usage = object()
    out = run_summary.summarize_run(
        config=object(), workspace="/w", prompt=run_summary.summary_prompt("op", "d", "s"), usage=usage
    )
    assert out == {"category": "attention", "strategy": "tile", "recipe": "", "lessons": ""}
    assert captured["usage"] is usage


@pytest.mark.parametrize(
    "result",
    [
        AgentRunResult(text='{"category": "attention", "strategy": "tile"}'),
        AgentRunResult(text='{"category": "GEMM", "strategy": "", "recipe": "", "lessons": ""}'),
        AgentRunResult(text="no json here"),
    ],
    ids=["missing-fields", "category-not-in-vocabulary", "prose"],
)
def test_a_summary_in_no_usable_shape_is_no_summary(monkeypatch, result):
    """A summary the LLM did not give is not filed as an empty one."""

    async def reply(*_a, **_k):
        return result

    monkeypatch.setattr(run_summary, "_query_llm", reply)
    with pytest.raises(StructuredOutputError):
        run_summary.summarize_run(config=object(), workspace="/w", prompt="p")


def test_summary_prompt_truncates_inputs():
    prompt = run_summary.summary_prompt("op", "d" * 20000, "s" * 20000)
    assert prompt.count("d") <= run_summary.MAX_DIGEST_CHARS + 50
    assert "Operator under optimization: op" in prompt
