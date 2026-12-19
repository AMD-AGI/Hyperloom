# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for hyperloom.enablement.bringup.mandate (discovery + authoring)."""

from __future__ import annotations

from unittest.mock import patch

from hyperloom.common.failure_signature import (
    MISSING_MODEL_ARCH,
    FailureSignature,
    classify_failure,
)
from hyperloom.enablement.bringup.mandate import (
    ENABLEMENT_PATCH_INVARIANTS,
    ENABLEMENT_SETUP_GUIDANCE,
    _FRAMEWORK_ROOT_HINT,
    _ROCM_HIP_ROOT_HINT,
    _resolve_actual_root_hints,
    _resolve_package_version,
    build_enablement_ladder_book,
    build_mandate,
)


_ARCH_LOG = "ValueError: Model architecture 'Glm5ForCausalLM' is not supported"


def _mandate(sig: FailureSignature, **kw) -> str:
    return build_mandate("sglang", "zai-org/GLM-5", sig, **kw)


def _sig(log: str = "") -> FailureSignature:
    return classify_failure(log or _ARCH_LOG)


# --- authoring: build_mandate ----------------------------------------------


def test_mandate_always_lists_framework_and_rocm_hip_roots() -> None:
    """Default-on: both the framework and ROCm/HIP source roots are in scope."""
    with patch("hyperloom.enablement.bringup.mandate.resolve_kernel_search_roots", return_value=()):
        mandate = _mandate(_sig())
    assert _FRAMEWORK_ROOT_HINT in mandate
    assert _ROCM_HIP_ROOT_HINT in mandate


def test_mandate_rocm_hip_root_present_for_hip_failure() -> None:
    """A HIP failure still carries the ROCm/HIP source root family (always allowed)."""
    with patch(
        "hyperloom.enablement.bringup.mandate.resolve_kernel_search_roots",
        return_value=("/sgl-workspace/sglang/",),
    ):
        mandate = _mandate(_sig("RuntimeError: hipErrorNoBinaryForGpu"))
    assert _ROCM_HIP_ROOT_HINT in mandate


def test_task_description_carries_failure_context() -> None:
    """The rendered mandate embeds model, failure class, and symbol."""
    td = _mandate(_sig())
    assert "GLM-5" in td
    assert "missing_model_arch" in td
    assert "Glm5ForCausalLM" in td


def test_task_description_lists_secondary_failure_classes() -> None:
    """A signature with secondary_kinds renders the SECONDARY FAILURE CLASSES line."""
    sig = FailureSignature(
        kind=MISSING_MODEL_ARCH,
        confidence=0.9,
        offending_file="model.py",
        secondary_kinds=("import_error", "not_implemented"),
    )
    td = _mandate(sig)
    assert "SECONDARY FAILURE CLASSES" in td
    assert "import_error" in td
    assert "not_implemented" in td
    assert "OFFENDING FILE" in td


def test_mandate_authorizes_and_requires_recording_env_setup() -> None:
    """Q3: the mandate authorizes installs AND tells the specialist to record them."""
    td = _mandate(_sig())
    assert "ENVIRONMENT SETUP" in td
    assert "pip install" in td
    assert "setup_commands" in td
    assert ENABLEMENT_SETUP_GUIDANCE
    assert any("record" in g.lower() for g in ENABLEMENT_SETUP_GUIDANCE)


def test_invariants_present_and_mention_runnable_gate() -> None:
    """Every mandate carries the invariants; runnability (not perf) is explicit."""
    td = _mandate(_sig())
    assert all(inv in td for inv in ENABLEMENT_PATCH_INVARIANTS)
    assert any("RUNNABILITY" in inv for inv in ENABLEMENT_PATCH_INVARIANTS)


def test_mandate_names_no_callers_way_of_handing_a_result_in() -> None:
    """Where a source change goes and who runs an install is the caller's to say: ``patches_written`` and
    ``integrate_patch``, and a patch file checked against the installed tree, are not named."""
    td = _mandate(_sig())
    for mechanism in ("patches_written", "artifacts_written", "integrate_patch", "git apply"):
        assert mechanism not in td, mechanism
    assert "``proposal_set``" in td and "``setup_commands``" in td


def test_source_context_rendered_when_provided() -> None:
    """A non-empty source_context is injected under a SOURCE CONTEXT block."""
    ctx = "  100| def resolve_arch(name):\n  101|     raise ValueError(name)"
    td = _mandate(_sig(), source_context=ctx)
    assert "SOURCE CONTEXT (near offending site):" in td
    assert "raise ValueError(name)" in td


def test_source_context_omitted_when_empty() -> None:
    """No SOURCE CONTEXT block is rendered when context is empty/blank."""
    assert "SOURCE CONTEXT" not in _mandate(_sig(), source_context="   ")


# --- authoring: ladder book ------------------------------------------------


def test_ladder_book_renders_every_rung() -> None:
    """The book names every rung of the escalation ladder."""
    book = build_enablement_ladder_book()
    for rung in ("Rung 0", "Rung 1", "Rung 2", "Rung 3", "Rung 5"):
        assert rung in book, f"missing {rung}"


def test_ladder_book_states_two_axes() -> None:
    """The book teaches the diagnose-once / climb-as-needed mental model."""
    book = build_enablement_ladder_book()
    assert "DIAGNOSE ONCE" in book
    assert "climb" in book.lower()


def test_ladder_book_carries_kind_to_rung_table() -> None:
    """The advisory kind->rung entry table is present."""
    book = build_enablement_ladder_book()
    assert "RECOMMENDED ENTRY RUNG" in book
    assert "serve_flag" in book
    assert "hip_kernel_missing" in book
    assert "resource_constraint" in book


def test_ladder_book_folds_setup_and_progress_guidance() -> None:
    """The setup and progress guidance blocks are folded into the book."""
    book = build_enablement_ladder_book()
    assert "ENVIRONMENT SETUP" in book
    assert "PROGRESS DELIVERABLE" in book


def test_ladder_book_asks_for_another_version_and_a_build_without_saying_where_either_lands() -> None:
    """Both requests are named with their schema. Where a request is installed is the caller's to say, so the book
    says nothing about it."""
    book = build_enablement_ladder_book()
    assert "ANOTHER VERSION" in book and "``needs_runtime`` schema" in book
    assert "COMPILED BUILD" in book and "``needs_targeted_build`` schema" in book
    for one_callers in ("ENVIRONMENT THE SERVER RUNS IN", "NOT UNDONE", "shared environment is untouched", "NO source"):
        assert one_callers not in book


def test_ladder_book_personalizes_from_signature_kind() -> None:
    """A signature adds an advisory entry-rung hint naming its kind."""
    sig = classify_failure("ValueError: Model architecture 'Glm5ForCausalLM' is not supported")
    book = build_enablement_ladder_book(sig)
    assert "missing_model_arch" in book


def test_mandate_embeds_ladder_book() -> None:
    """The rendered mandate now carries the ladder methodology."""
    td = _mandate(_sig())
    assert "ENABLEMENT METHODOLOGY" in td
    assert "Rung 5" in td


# --- authoring: source-root / version injection ----------------------------


def _roots_sig() -> FailureSignature:
    return FailureSignature(kind=MISSING_MODEL_ARCH, confidence=0.9)


def test_returns_real_roots_when_probe_finds_something():
    with (
        patch(
            "hyperloom.enablement.bringup.mandate.resolve_kernel_search_roots",
            return_value=("/sgl-workspace/vllm/", "/opt/rocm/"),
        ),
        patch(
            "hyperloom.enablement.bringup.mandate.summarise_framework_root_discovery",
            return_value="vllm=ok",
        ),
    ):
        hints = _resolve_actual_root_hints("vllm")
    assert any("/sgl-workspace/vllm" in h for h in hints)
    assert any("vllm=ok" in h for h in hints)


def test_falls_back_to_generic_when_probe_empty():
    with patch(
        "hyperloom.enablement.bringup.mandate.resolve_kernel_search_roots",
        return_value=(),
    ):
        hints = _resolve_actual_root_hints("vllm")
    assert _FRAMEWORK_ROOT_HINT in hints
    assert _ROCM_HIP_ROOT_HINT in hints


def test_version_appended_when_package_installed():
    with (
        patch(
            "hyperloom.enablement.bringup.mandate.resolve_kernel_search_roots",
            return_value=("/sgl-workspace/vllm/",),
        ),
        patch(
            "hyperloom.enablement.bringup.mandate.summarise_framework_root_discovery",
            return_value="vllm=ok",
        ),
        patch(
            "hyperloom.enablement.bringup.mandate._resolve_package_version",
            return_value="0.9.1+rocm",
        ),
    ):
        hints = _resolve_actual_root_hints("vllm")
    assert any("0.9.1+rocm" in h for h in hints)


def test_version_hint_names_xdit_by_its_xfuser_package():
    with (
        patch(
            "hyperloom.enablement.bringup.mandate.resolve_kernel_search_roots",
            return_value=("/app/xDiT/",),
        ),
        patch(
            "hyperloom.enablement.bringup.mandate._resolve_package_version",
            side_effect=lambda package: "0.4.1" if package == "xfuser" else "",
        ),
    ):
        hints = _resolve_actual_root_hints("xdit")
    assert "(xfuser installed version: 0.4.1)" in hints


def test_a_framework_without_a_package_gets_no_version_hint():
    with patch(
        "hyperloom.enablement.bringup.mandate.resolve_kernel_search_roots",
        return_value=("/opt/rocm/",),
    ):
        hints = _resolve_actual_root_hints("custom")
    assert not any("installed version" in h for h in hints)


def test_an_absent_package_has_no_version():
    assert _resolve_package_version("hyperloom-no-such-distribution") == ""


def test_build_mandate_uses_resolved_roots_in_task_description():
    with (
        patch(
            "hyperloom.enablement.bringup.mandate.resolve_kernel_search_roots",
            return_value=("/sgl-workspace/vllm/", "/opt/rocm/"),
        ),
        patch(
            "hyperloom.enablement.bringup.mandate.summarise_framework_root_discovery",
            return_value="vllm=ok",
        ),
    ):
        mandate = build_mandate("vllm", "deepseek-v4", _roots_sig())
    assert "/sgl-workspace/vllm" in mandate


def test_build_mandate_falls_back_gracefully_when_no_roots():
    with patch(
        "hyperloom.enablement.bringup.mandate.resolve_kernel_search_roots",
        return_value=(),
    ):
        mandate = build_mandate("vllm", "deepseek-v4", _roots_sig())
    assert _FRAMEWORK_ROOT_HINT in mandate


def test_enablement_setup_guidance_in_mandate() -> None:
    """Q3: the authored mandate authorizes env setup and asks to record setup_commands."""
    m = build_mandate("vllm", "GLM-5.2", classify_failure("ValueError: weights were not initialized from checkpoint"))
    assert "ENVIRONMENT SETUP" in m
    assert "setup_commands" in m
    assert ENABLEMENT_SETUP_GUIDANCE


def test_enablement_progress_contract_in_mandate() -> None:
    """Serial-enablement contract: the mandate must tell the specialist that a patch which only ADVANCES the boot one step is a valid KEPT deliverable, so a large gap yields incremental progress instead of a wholesale empty exit."""
    from hyperloom.enablement.bringup.mandate import ENABLEMENT_PROGRESS_GUIDANCE

    m = build_mandate(
        "vllm",
        "deepseek-ai-DeepSeek-V4-Flash",
        classify_failure(
            "The checkpoint you are trying to load has model type `deepseek_v4` "
            "but Transformers does not recognize this architecture."
        ),
    )
    assert "PROGRESS DELIVERABLE" in m
    # The contract must explicitly permit an advance-one-step change and reserve an empty result for "cannot advance
    # even one step".
    assert "ADVANCES the boot" in m
    assert "Deliver nothing ONLY when" in m
    assert ENABLEMENT_PROGRESS_GUIDANCE
