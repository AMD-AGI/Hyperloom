# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for hyperloom.common.failure_signature (failure classifier + request model)."""

from __future__ import annotations


from hyperloom.common.failure_signature import (
    HIP_KERNEL_MISSING,
    IMPORT_ERROR,
    MISSING_MODEL_ARCH,
    UNSUPPORTED_DTYPE,
    FailureSignature,
    _extract_offending_file,
    classify_failure,
    is_targeted_build_candidate,
    runnable_decision,
)


# --- classify_failure: kind detection --------------------------------------


# --- offending-file extraction ---------------------------------------------


# --- rule ordering ---------------------------------------------------------


# --- multi-signature (secondary_kinds) ------------------------------------


def test_stacked_import_error_masking_hip_symbol() -> None:
    """A stacked traceback (ImportError wrapping an undefined HIP symbol) keeps the actionable hip_kernel_missing as primary and surfaces import_error as a secondary kind rather than discarding it."""
    log = (
        "Traceback (most recent call last):\n"
        '  File "/opt/vllm/_custom_ops.py", line 5, in <module>\n'
        "ImportError: cannot import name '_C' from partially initialized module\n"
        "The above exception was the direct cause of the following:\n"
        "ImportError: /opt/vllm/_C.so: undefined symbol: _ZN4aiter8fmha_fwdEv"
    )
    sig = classify_failure(log)
    assert sig.kind == HIP_KERNEL_MISSING
    assert IMPORT_ERROR in sig.secondary_kinds
    assert HIP_KERNEL_MISSING not in sig.secondary_kinds
    assert sig.confidence > 0.85


def test_offending_file_prefers_frame_near_primary_hit() -> None:
    """With two matching rules, the offending file is taken near the primary (earlier, more-specific) hit rather than the last frame overall."""
    log = (
        "Traceback (most recent call last):\n"
        '  File "/opt/vllm/loader.py", line 3, in load\n'
        "RuntimeError: hipErrorNoBinaryForGpu: no kernel image is available\n"
        '  File "/opt/vllm/fallback.py", line 9, in retry\n'
        "ImportError: cannot import name '_C'"
    )
    sig = classify_failure(log)
    assert sig.kind == HIP_KERNEL_MISSING
    assert sig.offending_file == "/opt/vllm/loader.py"


# --- wire round-trip -------------------------------------------------------


# --- runnable_decision (the enablement gate) -------------------------------


def test_runnable_pass_with_correctness() -> None:
    """Served + correctness pass -> runs, reason mentions correctness."""
    runs, reason = runnable_decision(served=True, correctness_ok=True)
    assert runs is True
    assert "correctness" in reason


# --- New kinds: tokenizer_error, serve_flag, resource_constraint -----------


# --- is_targeted_build_candidate (Rung 5 eligibility) ----------------------


def test_targeted_build_candidate_hip_kernel_missing_kind() -> None:
    sig = FailureSignature(kind=HIP_KERNEL_MISSING, bridge_layer="")
    assert is_targeted_build_candidate(sig) is True


def test_targeted_build_candidate_native_dtype_from_symbol() -> None:
    sig = FailureSignature(
        kind=UNSUPPORTED_DTYPE,
        bridge_layer="framework",
        offending_symbol="aiter::fp4_moe",
    )
    assert is_targeted_build_candidate(sig) is True


def test_targeted_build_candidate_framework_python_gap_rejected() -> None:
    sig = FailureSignature(kind=MISSING_MODEL_ARCH, bridge_layer="framework")
    assert is_targeted_build_candidate(sig) is False


# --- _extract_offending_file -----------------------------------------------


def test_extract_offending_file_falls_back_to_last_traceback_frame() -> None:
    """With no ``near`` offset, the last traceback ``File "..."`` frame wins."""
    text = (
        "Traceback (most recent call last):\n"
        '  File "/opt/vllm/first.py", line 10, in boot\n'
        '  File "/opt/vllm/last.py", line 42, in load_model\n'
        "RuntimeError: boom"
    )
    assert _extract_offending_file(text) == "/opt/vllm/last.py"
