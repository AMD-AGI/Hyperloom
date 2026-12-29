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
    _FRAMEWORK_ROOT_HINT,
    _METHOD_FILE,
    _ROCM_HIP_ROOT_HINT,
    _resolve_actual_root_hints,
    _resolve_package_version,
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


def test_mandate_states_the_failure_and_ends_with_the_shipped_methodology() -> None:
    """The round's own part names the model, the failure kind and its excerpt; the shared part is ``mandate.md``."""
    td = _mandate(_sig())
    assert "GLM-5" in td
    assert "FAILURE CLASS: missing_model_arch." in td
    assert "Glm5ForCausalLM" in td
    assert td.endswith(_METHOD_FILE.read_text(encoding="utf-8").rstrip("\n"))


# --- authoring: source-root / version injection ----------------------------


def _roots_sig() -> FailureSignature:
    return FailureSignature(kind=MISSING_MODEL_ARCH)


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


def test_build_mandate_keeps_the_rocm_hip_root_where_the_probe_found_only_the_framework():
    with patch(
        "hyperloom.enablement.bringup.mandate.resolve_kernel_search_roots",
        return_value=("/sgl-workspace/sglang/",),
    ):
        mandate = _mandate(_sig())
    assert _ROCM_HIP_ROOT_HINT in mandate


def test_build_mandate_falls_back_gracefully_when_no_roots():
    with patch(
        "hyperloom.enablement.bringup.mandate.resolve_kernel_search_roots",
        return_value=(),
    ):
        mandate = build_mandate("vllm", "deepseek-v4", _roots_sig())
    assert _FRAMEWORK_ROOT_HINT in mandate
