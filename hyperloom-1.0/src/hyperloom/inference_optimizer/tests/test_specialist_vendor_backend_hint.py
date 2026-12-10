# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ROOFLINE EVIDENCE names vendor-backend substitution for hot kernels an ATen op launches."""

from __future__ import annotations

from hyperloom.orchestrator.specialists.prompt_inputs import SpecialistPromptInputs
from hyperloom.orchestrator.prompts.roofline_evidence_section import (
    roofline_evidence_section,
    vendor_substitution_candidates,
)
from hyperloom.orchestrator.specialists.domains import get_domain


def _inp(hot_kernels: list[dict]) -> SpecialistPromptInputs:
    return SpecialistPromptInputs(
        domain=get_domain("framework_rewrite_specialist"),
        gap_canonical_id="local_explore",
        roofline_evidence={
            "analysis_md_path": "/sd/analysis.md",
            "roofline_snapshot_id": 2,
            "executive_summary": {},
            "hot_kernels_top15": hot_kernels,
        },
    )


def _sdpa_row(gpu_pct: float = 29.8) -> dict:
    return {
        "kernel_id": "k002",
        "name": "pytorch_flash::flash_fwd_kernel",
        "op": "aten::_scaled_dot_product_flash_attention",
        "module": "DoubleStreamBlock.Attention",
        "kernel_category": "Attention",
        "gpu_pct": gpu_pct,
    }


def test_hot_aten_op_is_a_substitution_candidate():
    """A material kernel an ``aten::`` op launches is surfaced with its module."""
    rows = vendor_substitution_candidates([_sdpa_row()])
    assert [row["op"] for row in rows] == ["aten::_scaled_dot_product_flash_attention"]


def test_immaterial_ops_are_not_candidates():
    """Sub-threshold ops stay out; the point is to redirect attention, not add noise."""
    glue = {
        "kernel_id": "k009",
        "name": "CatArrayBatchedCopy",
        "op": "aten::cat",
        "kernel_category": "Other",
        "gpu_pct": 1.66,
    }
    assert vendor_substitution_candidates([glue]) == []


def test_non_aten_kernels_are_not_candidates():
    """A vendor kernel a framework op launches directly has no backend left to swap."""
    row = {
        "kernel_id": "k003",
        "name": "fmha_v3_fwd_kernel",
        "op": "aiter::mha_fwd",
        "kernel_category": "Attention",
        "gpu_pct": 40.0,
    }
    assert vendor_substitution_candidates([row]) == []


def test_candidates_are_ordered_by_gpu_share():
    """The largest share leads, so the specialist reads the biggest lever first."""
    rows = vendor_substitution_candidates(
        [
            {"name": "Cijk_Alik_Bljk_BBS_BH", "op": "aten::addmm", "gpu_pct": 6.0, "kernel_category": "GEMM"},
            _sdpa_row(29.8),
        ]
    )
    assert [r["op"] for r in rows] == [
        "aten::_scaled_dot_product_flash_attention",
        "aten::addmm",
    ]


def test_section_renders_substitution_directive():
    """The rendered section states the rule, names the op, and points at the install roots."""
    text = "\n".join(roofline_evidence_section(_inp([_sdpa_row()])))

    assert "aten::_scaled_dot_product_flash_attention" in text
    assert "29.80%" in text
    # The rule the specialist was missing: the body is off-limits, the call site is not.
    assert "call site" in text.lower()
    assert "Section 7" in text
    # Discovery, not an answer key: no specific library is prescribed.
    assert "aiter" not in text.lower()


def test_section_omits_directive_without_candidates():
    """No material ATen op → no directive, so the section stays evidence-only."""
    text = "\n".join(
        roofline_evidence_section(_inp([{"name": "fmha_v3_fwd_kernel", "gpu_pct": 40.0, "source_file": "x.py"}]))
    )
    assert "call site" not in text.lower()


def test_section_still_renders_none_when_no_evidence():
    """Unchanged behaviour when there is no snapshot at all."""
    inp = SpecialistPromptInputs(
        domain=get_domain("framework_rewrite_specialist"),
        gap_canonical_id="local_explore",
        roofline_evidence={},
    )
    text = "\n".join(roofline_evidence_section(inp))
    assert "(none" in text
