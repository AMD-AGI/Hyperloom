# SPDX-FileCopyrightText: 2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The tuned-config lookups read from an aiter server log."""

from __future__ import annotations

from hyperloom.rounds.aiter_shape_lookups import (
    parse_aiter_consulted_tables,
    parse_aiter_shape_lookups,
    parse_aiter_shape_lookups_for_tables,
)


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

    def test_parses_hit_with_dispatch_kwargs_between_k_and_padded_m(self):
        missed, hit = parse_aiter_shape_lookups(self.HIT_WITH_KWARGS)
        assert missed == set()
        assert hit == {(16384, 4608, 8192)}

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

    def test_hit_pattern_does_not_span_lines(self):
        """A miss on one line must not pair with a hit on the next."""
        missed, hit = parse_aiter_shape_lookups("\n".join([self.MISS, self.HIT_WITH_KWARGS]))
        assert missed == {(8192, 7168, 5120)}
        assert hit == {(16384, 4608, 8192)}

    def test_empty_log(self):
        assert parse_aiter_shape_lookups("") == (set(), set())

    def test_reports_which_table_the_runtime_consulted(self):
        """Observed on SGLang: the server resolves the bpreshuffle variant."""
        line = (
            "[aiter] shape is M:64, N:7168, K:5120, not found tuned config in "
            "/tmp/aiter_configs/a8w8_blockscale_bpreshuffle_tuned_gemm.csv, "
            "will use default config!"
        )
        assert parse_aiter_consulted_tables(line) == {"/tmp/aiter_configs/a8w8_blockscale_bpreshuffle_tuned_gemm.csv"}

    def test_consulted_tables_of_empty_log(self):
        assert parse_aiter_consulted_tables("") == set()
