# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the sglang dense BF16 tuner."""

from __future__ import annotations


from kernelforge.workflows.gemm_tune.tuners import sglang_dense_bf16 as sd
from kernelforge.tests.workflows.gemm_tune._sglang_dense_bf16_run import (
    _csv,
    _prep,
    _run,
)


def _row(m, n, k, libtype, us, tflops=750.0):
    return (
        f"gfx950,256,{m},{n},{k},False,torch.bfloat16,torch.bfloat16,False,False,"
        f"{libtype},438410,0,{us},knl,0.0,{tflops},3000.0"
    )


# ── script resolution: the gradlib path is gone for good ─────────────────────


# ── the one flag that decides whether anything gets tuned at all ─────────────


# ── aiter's --timeout ends a chunk before its process is killed ─────────────


class TestDerivedShapesUnderACap:
    """With FORGE_DEMAND_MAX_SHAPES set, the derived cross product is trimmed to it."""

    def test_untouched_when_the_product_already_fits(self):
        m = [1, 8, 64, 512]
        assert sd._fit_m_values_to_budget(m, 4, 16) == m
        assert sd._fit_m_values_to_budget(m, 4, 999) == m

    def test_trims_m_not_nk(self):
        m = list(range(1, 23))
        out = sd._fit_m_values_to_budget(m, 4, 8)
        # 8 shapes across 4 NK pairs leaves 2 M values -- every matmul keeps an entry, which dropping NK pairs instead
        # would not give.
        assert len(out) == 2
        assert 4 * len(out) <= 8

    def test_keeps_both_ends_of_the_range(self):
        m = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
        out = sd._fit_m_values_to_budget(m, 2, 8)
        assert out[0] == 1 and out[-1] == 512
        assert out == sorted(out)
        assert len(set(out)) == len(out)

    def test_samples_across_the_range_rather_than_truncating(self):
        m = list(range(1, 21))
        out = sd._fit_m_values_to_budget(m, 1, 5)
        # Evenly spaced over the whole list, not the first five.
        assert out == [1, 6, 11, 15, 20]
        assert out[:2] != m[:2]

    def test_one_m_per_nk_keeps_the_largest(self):
        # With room for a single M per matmul, prefill is the one that cannot be served by a padded lookup from below.
        assert sd._fit_m_values_to_budget([1, 16, 128, 1024], 8, 8) == [1024]

    def test_degenerate_inputs_are_passed_through(self):
        m = [1, 2, 3]
        assert sd._fit_m_values_to_budget(m, 0, 4) == m
        assert sd._fit_m_values_to_budget(m, 2, 0) == m
        assert sd._fit_m_values_to_budget([], 4, 2) == []


# ── row count, not exit code, decides the outcome ────────────────────────────


class TestRejectedArgument:
    """A rejected flag is a failure, not an empty run."""

    _STDERR = (
        "usage: gemm_a16w16_tune.py [-h] ...\ngemm_a16w16_tune.py: error: unrecognized arguments: --with-hipblaslt\n"
    )

    def test_rejection_outranks_the_row_count(self, tmp_path, monkeypatch):
        # Even if a stale CSV from an earlier run is lying around, a rejected argument means this invocation searched
        # the wrong space.
        _prep(
            tmp_path,
            monkeypatch,
            rc=2,
            stderr=self._STDERR,
            tuned_rows=[_row(1, 4096, 4096, "hipblaslt", 9.36)],
        )
        res = _run(tmp_path)
        assert res.status == "failed" and res.error_class == "unsupported_argument"


# ── "no baseline" is not "no gain" ───────────────────────────────────────────


class TestUnverifiedShapes:
    def test_profile_defaults_ignore_non_torch_rows(self, tmp_path):
        p = tmp_path / "p.csv"
        p.write_text(
            _csv(
                [
                    _row(1, 4096, 4096, "hipblaslt", 9.0),
                    _row(1, 4096, 4096, "torch", 12.0),
                    _row(1, 4096, 4096, "torch", 11.0),
                ]
            ),
            encoding="utf-8",
        )
        # Only torch rows count, and the best of them wins.
        assert sd._parse_profile_defaults(p) == {(1, 4096, 4096): 11.0}

    def test_parse_survives_a_missing_file(self, tmp_path):
        assert sd._parse_profile_defaults(tmp_path / "nope.csv") == {}
        assert sd._parse_tuner_results(tmp_path / "nope.csv") == []
