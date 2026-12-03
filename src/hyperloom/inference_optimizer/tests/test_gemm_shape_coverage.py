# SPDX-FileCopyrightText: 2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for aiter tuned-GEMM shape alignment and coverage reporting."""

from __future__ import annotations

import json

import pytest

from hyperloom.orchestrator.kernel.gemm_shape_coverage import (
    aiter_padded_m_coarse,
    align_shapes_to_aiter_keys,
    fmoe_tuned_config_coverage,
    load_shapes_json,
    parse_aiter_consulted_tables,
    parse_aiter_fused_moe_dispatches,
    parse_aiter_shape_lookups,
    parse_aiter_shape_lookups_for_tables,
    tuned_config_coverage,
    tuned_csv_shapes,
    tuned_fmoe_csv_rows,
    _normalize_fmoe_q_dtype,
)


class TestAiterPadding:
    """The padding ladder must mirror ``csrc/py_itfs_cu/gemm_common.cu``."""

    def test_coarse_padding_is_next_pow2(self):
        assert aiter_padded_m_coarse(1, 5120) == 1
        assert aiter_padded_m_coarse(1076, 5120) == 2048
        assert aiter_padded_m_coarse(8192, 5120) == 8192
        # M > 8192 with a wide N clamps to 8192 rather than 16384.
        assert aiter_padded_m_coarse(9000, 5120) == 8192
        assert aiter_padded_m_coarse(9000, 1024) == 16384


class TestAlignShapes:
    def test_empty_and_invalid_input(self):
        assert align_shapes_to_aiter_keys([])[0] == []
        assert align_shapes_to_aiter_keys([(0, 5120, 5120)])[0] == []


class TestShapesJsonRoundTrip:
    def test_load_accepts_list_and_wrapped_forms(self, tmp_path):
        flat = tmp_path / "flat.json"
        flat.write_text(json.dumps([{"M": 8, "N": 16, "K": 32}]), encoding="utf-8")
        assert load_shapes_json(flat) == [(8, 16, 32)]

        wrapped = tmp_path / "wrapped.json"
        wrapped.write_text(json.dumps({"shapes": [{"m": 8, "n": 16, "k": 32}]}), encoding="utf-8")
        assert load_shapes_json(wrapped) == [(8, 16, 32)]

    def test_load_missing_file_is_empty(self, tmp_path):
        assert load_shapes_json(tmp_path / "nope.json") == []


class TestServerLogParsing:
    MISS = (
        "(EngineCore pid=1) [aiter] shape is M:8192, N:7168, K:5120, not found tuned "
        "config in /x/candidate.csv, will use default config!"
    )
    MISS_QUANT = (
        "[aiter] shape is M:512, N:5120, K:17408, q_dtype_w:torch.float8_e4m3fn, "
        "not found tuned config in /x/candidate.csv, will use default config!"
    )
    HIT = (
        "[aiter] shape is M:1082, N:5120, K:17408, found padded_M: 1088, N:5120, "
        "K:17408 is tuned on cu_num = 256 in /x/candidate.csv , kernel name is k!"
    )
    # Verbatim from a production Qwen3 vLLM server.log.
    HIT_WITH_KWARGS = (
        "(Worker_TP7 pid=380239) [aiter] shape is M:16384, N:4608, K:8192 "
        "dtype='torch.bfloat16' otype='torch.bfloat16' bias=False, scaleAB=False, "
        "bpreshuffle=False found padded_M: 8192, N:4608, K:8192 is tuned on "
        "cu_num = 256 in /shared_nfs/x/merged_tuned_dense_bf16.csv,"
    )

    def test_parses_misses_and_hits(self):
        missed, hit = parse_aiter_shape_lookups("\n".join([self.MISS, self.MISS_QUANT, self.HIT]))
        assert missed == {(8192, 7168, 5120), (512, 5120, 17408)}
        assert hit == {(1082, 5120, 17408)}

    def test_scopes_hits_to_the_table_that_served_them(self):
        assert parse_aiter_consulted_tables(self.HIT_WITH_KWARGS) == {"/shared_nfs/x/merged_tuned_dense_bf16.csv"}
        missed, hit = parse_aiter_shape_lookups_for_tables(self.HIT_WITH_KWARGS, ["candidate.csv"])
        assert missed == set()
        assert hit == set()

        missed, hit = parse_aiter_shape_lookups_for_tables(
            self.HIT_WITH_KWARGS,
            ["merged_tuned_dense_bf16.csv"],
        )
        assert missed == set()
        assert hit == {(16384, 4608, 8192)}


class TestFmoeDispatchParsing:
    _DISPATCH = (
        "(Worker_TP0 pid=1) [aiter] [fused_moe] using 2stage "
        "(kernelName1='ck_moe_stage1_tuned', kernelName2='ck_moe_stage2_tuned') "
        "for ('gfx950', 256, 64, 7168, 2048, 128, 8, 'ActivationType.Swiglu', "
        "'torch.bfloat16', 'torch.float8_e4m3fn', 'torch.float8_e4m3fn', "
        "'QuantType.per_1x128', True, False)"
    )
    _DEFAULT = (
        "(Worker_TP0 pid=1) [aiter] [fused_moe] using 2stage default for "
        "('gfx950', 256, 512, 6144, 512, 128, 4, 'ActivationType.Swiglu', "
        "'torch.bfloat16', 'torch.float4_e2m1fn_x2', 'torch.float4_e2m1fn_x2', "
        "'QuantType.per_1x32', True, False)"
    )

    def test_an_unquoted_activation_repr_matches_its_tuned_row(self, tmp_path):
        kn1 = "flydsl_moe1_afp4_wfp4_bf16_t128x128x256_bnt0_fp4"
        kn2 = "flydsl_moe2_layout_afp4_wfp4_bf16_t128x128x128_atomic_sbm128"
        line = (
            f"[aiter] [fused_moe] using 2stage (kernelName1='{kn1}', kernelName2='{kn2}') for "
            "('gfx950', 256, 16384, 6144, 2048, 64, 8, <ActivationType.Silu: 0>, 'torch.bfloat16', "
            "'torch.float4_e2m1fn_x2', 'torch.float4_e2m1fn_x2', 'QuantType.per_1x32', True, False)"
        )
        path = tmp_path / "tuned_fmoe.csv"
        path.write_text(
            "gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,"
            "q_dtype_a,q_dtype_w,q_type,use_g1u1,doweight_stage1,kernelId,us,"
            "kernelName1,kernelName2\n"
            "gfx950,256,16384,6144,2048,64,8,ActivationType.Silu,torch.bfloat16,"
            f"torch.float4_e2m1fn_x2,torch.float4_e2m1fn_x2,QuantType.per_1x32,1,0,1,10.0,{kn1},{kn2}\n",
            encoding="utf-8",
        )
        report = fmoe_tuned_config_coverage(tuned_fmoe_csv_rows(path), parse_aiter_fused_moe_dispatches(line))
        assert report["coverage_pct"] == 100.0

    def test_q_dtype_aliases_normalize_known_forms_only(self, tmp_path):
        assert _normalize_fmoe_q_dtype("torch.float8_e4m3fn") == "torch.float8_e4m3fn"
        assert _normalize_fmoe_q_dtype("torch.float8_e5m2") == "torch.float8_e5m2"
        assert _normalize_fmoe_q_dtype("torch.float8_e4m3fnuz") == "torch.float8_e4m3fnuz"
        assert _normalize_fmoe_q_dtype("torch.float4_e2m1fn_x2") == "torch.float4_e2m1fn_x2"
        assert _normalize_fmoe_q_dtype("fp4") == "torch.float4_e2m1fn_x2"
        assert _normalize_fmoe_q_dtype("torch.float8_e5m2fn") == "torch.float8_e5m2fn"

        path = tmp_path / "candidate_fmoe.csv"
        path.write_text(
            "gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,"
            "q_dtype_a,q_dtype_w,q_type,use_g1u1,doweight_stage1,kernelId,us,"
            "kernelName1,kernelName2\n"
            "gfx950,256,64,7168,2048,128,8,Swiglu,bf16,"
            "fp4,fp4,QuantType.per_1x128,1,0,1,10.0,"
            "ck_moe_stage1_tuned,ck_moe_stage2_tuned\n",
            encoding="utf-8",
        )
        rows = tuned_fmoe_csv_rows(path)
        assert rows[0]["q_dtype_a"] == "torch.float4_e2m1fn_x2"
        assert rows[0]["q_dtype_w"] == "torch.float4_e2m1fn_x2"


class TestTunedCsvCoverage:
    HEADER = "gfx,cu_num,M,N,K,libtype,kernelId,splitK,us,kernelName,tflops,bw,errRatio"

    def _csv(self, tmp_path, rows):
        path = tmp_path / "tuned.csv"
        body = "\n".join(f"gfx950,256,{m},{n},{k},ck,0,0,1.0,name,1,1,0" for m, n, k in rows)
        path.write_text(f"{self.HEADER}\n{body}\n", encoding="utf-8")
        return path

    def test_missing_file_is_empty(self, tmp_path):
        assert tuned_csv_shapes(tmp_path / "nope.csv") == set()

    def test_coverage_flags_an_unreachable_artifact(self, tmp_path):
        """Reproduces the observed failure: raw-M rows, drifted runtime M."""
        path = self._csv(tmp_path, [(1076, 5120, 17408), (4142, 5120, 5120)])
        report = tuned_config_coverage(
            tuned_csv_shapes(path),
            [(1082, 5120, 17408), (4112, 5120, 5120), (8192, 5120, 17408)],
        )
        assert report["covered"] == 0
        assert report["coverage_pct"] == 0.0
        assert report["tuned_rows"] == 2
        assert len(report["uncovered_sample"]) == 3

    def test_no_requested_shapes(self):
        report = tuned_config_coverage([(1, 2, 3)], [])
        assert report["requested"] == 0
        assert report["coverage_pct"] is None


class TestCoverageGateDoesNotBlockOnMissingEvidence:
    """The coverage report can block a KEEP, so it must never guess."""

    ENVS = {"AITER_CONFIG_GEMM": ""}
    LOOKUP_LINE = (
        "[aiter] shape is M:1082, N:5120, K:17408, not found tuned config in /x/candidate.csv, will use default config!"
    )
    HEADER = "gfx,cu_num,M,N,K,libtype,kernelId,splitK,us,kernelName,tflops,bw,errRatio"

    def _phase(self, tmp_path):
        from types import SimpleNamespace

        run_dir = tmp_path / "runs" / "integrate" / "integrate-gemm_tune_aiter_dense"
        run_dir.mkdir(parents=True)
        (run_dir / "server.log").write_text(self.LOOKUP_LINE + "\n", encoding="utf-8")
        return SimpleNamespace(session_dir=tmp_path)

    def _call(self, phase, csv_path):
        """Exercise the body directly, so a bound-method slip cannot fake a pass."""
        from hyperloom.orchestrator.phases.kernel import KernelPhase

        return KernelPhase._gemm_tuned_config_coverage_impl(phase, "aiter_dense", {"AITER_CONFIG_GEMM": str(csv_path)})

    @pytest.mark.parametrize("csv_text", ["", "a,b,c\n1,2,3\n"], ids=["empty", "no-shape-columns"])
    def test_unreadable_csv_is_undetermined_not_zero_coverage(self, tmp_path, csv_text):
        phase = self._phase(tmp_path)
        candidate = tmp_path / "candidate.csv"
        candidate.write_text(csv_text, encoding="utf-8")

        assert self._call(phase, candidate) is None

    def test_previous_candidate_hit_does_not_cover_current_candidate(self, tmp_path):
        """A stacked table's hit is not evidence that this candidate applied."""
        phase = self._phase(tmp_path)
        run_log = tmp_path / "runs" / "integrate" / "integrate-gemm_tune_aiter_dense" / "server.log"
        previous_hit = (
            "[aiter] shape is M:16384, N:4608, K:8192 dtype='torch.bfloat16' "
            "found padded_M: 8192, N:4608, K:8192 is tuned on cu_num = 256 "
            "in /x/previous.csv,"
        )
        current_miss = (
            "[aiter] shape is M:33, N:777, K:888, not found tuned config in /x/current.csv, will use default config!"
        )
        run_log.write_text("\n".join([previous_hit, current_miss]), encoding="utf-8")
        current = tmp_path / "current.csv"
        current.write_text(
            f"{self.HEADER}\ngfx950,256,999,777,888,ck,0,0,1.0,name,1,1,0\n",
            encoding="utf-8",
        )

        report = self._call(phase, current)

        assert report is not None
        assert report["artifact_applied"] is False
        assert report["coverage_pct"] == 0.0
        assert report["runtime_lookup_hit"] == 0
        assert report["runtime_lookup_miss"] == 1

    def test_unreadable_evidence_is_undetermined(self, tmp_path):
        """A log or CSV the body cannot read is undetermined rather than a block on the KEEP."""
        from types import SimpleNamespace

        from hyperloom.orchestrator.phases.kernel import KernelPhase

        def _boom(*_args, **_kwargs):
            raise PermissionError("server.log is not readable")

        phase = SimpleNamespace(
            session_dir=tmp_path,
            _gemm_tuned_config_coverage_impl=_boom,
        )

        assert KernelPhase._gemm_tuned_config_coverage(phase, "fmoe_ck", self.ENVS) is None


class TestSafeMtime:
    def test_missing_path_sorts_last_instead_of_raising(self, tmp_path):
        from hyperloom.orchestrator.kernel.gemm_shape_coverage import _safe_mtime

        assert _safe_mtime(tmp_path / "gone.log") == 0.0
