# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The per-framework formats the digest reads (step annotations, kernel names, host-op inputs) and what it derives from
them: each phase's steps, the labels it gives graph-replayed kernels by name, and an op row's category, rewritability and
roofline."""

from __future__ import annotations

import pytest

from hyperloom.orchestrator.tests._fixtures import MI355X_CARD
from hyperloom.orchestrator.trace_analysis.hl_trace.digest import _labelled_by_name
from hyperloom.orchestrator.trace_analysis.hl_trace.kernel_shares import GpuEvent
from hyperloom.orchestrator.trace_analysis.hl_trace.ops import category, gemm_roofline, not_rewritable, op_rows
from hyperloom.orchestrator.trace_analysis.hl_trace.steps import DECODE, MIXED, PREFILL, read_steps, step_windows

_TENSILE = "Cijk_Alik_Bljk_BBS_BH_MT64x16x256_MI16x16x1_SN_K1"
_BF16 = ("(64,5120) c10::BFloat16", "(5120,1024) c10::BFloat16")


@pytest.mark.parametrize(
    ("annotation", "phase", "batch_size", "tokens"),
    [
        ("step[EXTEND bs=4 toks=8192 c_sq=8192 c_sqsq=0 c_sqsk=0 c_sk=0 forward_id=7]", PREFILL, 4, 8192),
        ("step[DECODE bs=64]", DECODE, 64, 0),
        (
            "step[MIXED bs=8 c=2 g=6 c_sq=4000 c_sk=4000 c_sqsq=0 c_sqsk=0 g_sq=6 g_sk=6 g_sqsq=6 g_sqsk=6]",
            MIXED,
            8,
            4000,
        ),
        ("step[VERIFY bs=1 forward_id=28703]", DECODE, 1, 0),
        ("execute_64_context_0(sq0sk0sqsq0sqsk0)_generation_64(sq64sk33598sqsq64sqsk33598)", DECODE, 64, 0),
        ("execute_912_context_2(sq869sk869sqsq378781sqsk378781)_generation_43(sq43sk21681)", MIXED, 45, 869),
        ("execute_2048_context_1(sq2048sk2048sqsq0sqsk0)_generation_0(sq0sk0sqsq0sqsk0)", PREFILL, 1, 2048),
        ("prefill[bs=2 tok=4096]", PREFILL, 2, 4096),
        ("decode[bs=32]", DECODE, 32, 0),
        ("eager_decode[bs=8]", DECODE, 8, 0),
    ],
)
def test_a_step_annotation_of_each_framework_gives_its_phase_batch_size_and_prompt_tokens(
    annotation: str, phase: str, batch_size: int, tokens: int
) -> None:
    (step,) = read_steps([{"cat": "user_annotation", "name": annotation, "ts": 10.0, "dur": 5.0}])

    assert (step.phase, step.batch_size, step.tokens) == (phase, batch_size, tokens)


def test_a_draft_step_runs_in_decode_but_only_its_target_step_is_counted() -> None:
    names = ("step[DRAFT bs=2 forward_id=1]", "step[VERIFY bs=2 forward_id=2]", "step[DECODE bs=2]")
    raw = [{"cat": "user_annotation", "name": name, "ts": 10.0 * i, "dur": 5.0} for i, name in enumerate(names)]

    steps = read_steps(raw)
    windows = step_windows([], steps, {})

    assert [step.draft for step in steps] == [True, False, False]
    assert windows.steps[DECODE] == 2 and windows.batch_sizes[DECODE] == {2: 2}


def test_the_drafters_prefill_runs_in_prefill_and_its_draft_extend_after_a_verify_in_decode() -> None:
    """EAGLE/MTP drafts a prefill after each target EXTEND, SGLang's only DRAFT step with ``toks=``; the draft-extend
    after each VERIFY (``DRAFT_EXTEND_V2``) carries ``c_sq=`` only and is decode."""
    names = ("step[EXTEND bs=2 toks=512]", "step[DRAFT bs=2 toks=512]", "step[DRAFT bs=2 c_sq=512]", "step[DRAFT bs=2]")
    raw = [{"cat": "user_annotation", "name": name, "ts": 10.0 * i, "dur": 5.0} for i, name in enumerate(names)]

    steps = read_steps(raw)
    windows = step_windows([], steps, {})

    assert [(step.phase, step.draft) for step in steps] == [
        (PREFILL, False),
        (PREFILL, True),
        (DECODE, True),
        (DECODE, True),
    ]
    assert (windows.steps[PREFILL], windows.tokens[PREFILL]) == (1, 512)


def test_a_replayed_kernel_is_labelled_by_name_only_when_its_eager_launches_ran_under_one_module_and_op() -> None:
    def kernel(name: str, op: str = "", module: str = "", correlation: int = 1) -> GpuEvent:
        return GpuEvent(("0", "7"), 0.0, 1.0, name, correlation=correlation, op=op, launcher=module)

    replay = 9
    known = [
        kernel("rms_norm_kernel", "vllm::rms_norm", "RMSNorm"),
        kernel(_TENSILE, "aten::mm", "QKVParallelLinear"),
        kernel(_TENSILE, "aten::mm", "RowParallelLinear"),
        kernel("fused_moe_kernel", "vllm::fused_moe", "FusedMoE", correlation=replay),
    ]
    unlabelled = [kernel(name, correlation=replay) for name in ("rms_norm_kernel", _TENSILE, "fused_moe_kernel")]

    labelled = _labelled_by_name([*known, *unlabelled], {replay})[len(known) :]

    assert [(e.op, e.launcher) for e in labelled] == [("vllm::rms_norm", "RMSNorm"), ("", ""), ("", "")]


def test_an_op_row_gets_its_category_rewritability_and_a_roofline_only_when_its_kernel_computes_a_gemm() -> None:
    def call(name: str, op: str, inputs: tuple[str, ...] = (), us: float = 10.0) -> GpuEvent:
        return GpuEvent(("0", "7"), 0.0, us, name, launcher="Linear", op=op, inputs=inputs)

    other = ("(32,5120) c10::BFloat16", "(5120,1024) c10::BFloat16")
    events = [
        *(call(_TENSILE, "aten::mm", _BF16) for _ in range(3)),
        call(_TENSILE, "aten::mm", other, us=40.0),
        call(f"{_TENSILE}_PostGSU4_VW1", "aten::mm", _BF16),
        call("splitk_reduce_kernel", "aten::mm", _BF16),
        call("elementwise_kernel", "aten::mm", _BF16),
        call("GemmaRMSNormKernel", "sgl_kernel::gemma_fused_add_rmsnorm", _BF16),
    ]
    rows = {row.kernel: row for row in op_rows(events, MI355X_CARD)}

    gemm = rows[_TENSILE]
    assert gemm.shapes == ((_BF16, 3), (other, 1))
    assert gemm.roofline == gemm_roofline(_BF16, 10.0, MI355X_CARD), "the most frequent shape's calls alone"
    for name in (f"{_TENSILE}_PostGSU4_VW1", "splitk_reduce_kernel", "elementwise_kernel"):
        assert (rows[name].category, rows[name].roofline) == ("GEMM", None), name
    assert (rows["GemmaRMSNormKernel"].category, rows["GemmaRMSNormKernel"].roofline) == ("Normalization", None)
    assert category("vllm::rms_norm", "flashinfer::norm::RMSNormKernel") == "Normalization"
    assert category("", "ck_tile::FmhaBatchPrefillWithPagedKVCacheKernel") == "Attention"
    assert category("", "aiter::pa_bf16_noquant_gqa8_1tg_4w") == "Attention"

    bf16 = gemm_roofline(_BF16, 10.0, MI355X_CARD)
    moved = 64 * 5120 * 2 + 5120 * 1024 * 2 + 64 * 1024 * 2
    assert bf16 is not None and bf16.bound == "memory"
    assert bf16.efficiency_percent == pytest.approx(100 * moved / 10e-6 / 8.0e12, abs=0.1)
    fp4 = gemm_roofline(("(64,2048) unsigned char", "(7168,2048) unsigned char"), 10.0, MI355X_CARD)
    assert fp4 is not None and fp4.tflops == pytest.approx(2 * 64 * 7168 * 4096 / 10e-6 / 1e12, abs=0.01)

    assert [
        bool(not_rewritable(label)) for label in (_TENSILE, "ncclDevKernel_AllReduce", "triton_poi_fused_add_0")
    ] == [
        True,
        True,
        True,
    ]
    assert not_rewritable("fused_moe_kernel") == ""
