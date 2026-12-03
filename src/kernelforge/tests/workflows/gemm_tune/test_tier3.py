# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the generated-tuner tier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kernelforge.workflows.gemm_tune.router import TunerSpec
from kernelforge.workflows.gemm_tune.tier3 import (
    build_mandate,
    contract,
    coverage_gaps,
    judge_candidates,
    time_paired,
    validate_output_csv,
)
from kernelforge.workflows.gemm_tune.tier3.coverage import CoverageGap
from kernelforge.workflows.gemm_tune.tier3.referee import ShapeHarness
from kernelforge.workflows.gemm_tune.tier3.dispatch import MAX_MOE_MEAN_ERROR, MOE_CORRECTNESS_TRIALS, MOE_TABLE


def _demand(table="odd_tuned_gemm.csv", tuner=None, misses=40, keys=7):
    return {
        "demands": [
            {
                "table": table,
                "tuner": tuner,
                "env_var": "AITER_CONFIG_ODD",
                "key_schema": ["M", "N", "K"],
                "logged_fields": ["M", "N", "K"],
                "miss_count": misses,
                "distinct_keys": keys,
            }
        ]
    }


class TestCoverageGaps:
    def test_routing_is_the_one_kind_that_stays_out(self):
        report = {
            "demands": [
                {"table": "none.csv", "tuner": None, "miss_count": 5},
                {"table": "unrouted.csv", "tuner": "a8w8", "miss_count": 9},
                {"table": "declined.csv", "tuner": "fmoe_ck", "miss_count": 7},
            ]
        }
        specs = [TunerSpec("fmoe_ck", skip_reason="script is missing")]
        gaps = coverage_gaps(report, specs)
        assert [g.table for g in gaps if not g.warrants_generated_tuner] == ["unrouted.csv"]
        assert {g.table for g in gaps if g.warrants_generated_tuner} == {"none.csv", "declined.csv"}

    def test_a_skip_that_is_an_answer_is_not_a_gap(self):
        # The capability exists and said no.
        for reason in (
            "FP4 GEMM is not supported on gfx942",
            "No GEMM shapes available: needs --untuned-csv",
            "Model is not MoE; fmoe_ck tuner not applicable",
            "1-stage ASM kernels are already at peak performance",
            "moe_intermediate_size not set in model config",
        ):
            specs = [TunerSpec("fmoe_ck", skip_reason=reason)]
            assert coverage_gaps(_demand(tuner="fmoe_ck"), specs) == [], reason

    def test_no_demand_means_nothing_is_missing(self):
        assert coverage_gaps(None, [TunerSpec("a8w8")]) == []
        assert coverage_gaps({"demands": []}, []) == []

    def test_gaps_are_ordered_by_how_much_was_asked_for(self):
        report = {
            "demands": [
                {"table": "small.csv", "tuner": None, "miss_count": 3},
                {"table": "big.csv", "tuner": None, "miss_count": 900},
            ]
        }
        assert [g.table for g in coverage_gaps(report, [])] == ["big.csv", "small.csv"]


class TestMandate:
    def _mandate(self):
        gap = CoverageGap(
            table="odd_tuned_gemm.csv",
            tuner=None,
            env_var="AITER_CONFIG_ODD",
            key_schema=["M", "N", "K"],
            miss_count=40,
            reason="no tuner is registered for odd_tuned_gemm.csv",
        )
        return build_mandate(
            gap,
            [{"M": 16, "N": 1536, "K": 7168}, {"M": 1024, "N": 1536, "K": 7168}],
            gpu="MI355X (gfx950)",
            framework="sglang",
        )

    def test_the_brief_names_the_shapes_and_the_reason(self):
        text = self._mandate().render()
        assert "M=16, N=1536, K=7168" in text
        assert "no tuner is registered" in text

    def _moe_mandate(self):
        gap = CoverageGap(
            table=MOE_TABLE,
            tuner="fmoe_ck",
            env_var="AITER_CONFIG_FMOE",
            key_schema=["token", "model_dim"],
            miss_count=36,
            reason="fmoe_ck produced empty output",
        )
        return build_mandate(gap, [{"token": 512, "model_dim": 6144}])

    def test_the_moe_rule_reaches_the_machine_readable_form(self):
        d = self._moe_mandate().to_dict()
        assert d["correctness_trials"] == MOE_CORRECTNESS_TRIALS
        assert d["max_relative_error"] == MAX_MOE_MEAN_ERROR
        assert json.loads(json.dumps(d))["max_relative_error_definition"].startswith("mean|got - ref|")


class TestContract:
    def _mandate(self):
        gap = CoverageGap(table="t.csv", tuner=None, key_schema=["M", "N", "K"])
        return build_mandate(gap, [{"M": 16, "N": 1536, "K": 7168}])

    def _write(self, tmp_path, header, rows):
        p = tmp_path / "out.csv"
        p.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
        return p

    _HDR = "M,N,K,backend,config,default_us,tuned_us,improved"

    def test_a_wrong_header_is_named(self, tmp_path):
        p = self._write(tmp_path, "M,N,K,us", ["16,1536,7168,8.2"])
        (v, *_) = validate_output_csv(p, self._mandate())
        assert v.where == "header"

    def test_a_missing_demanded_shape_is_reported(self, tmp_path):
        p = self._write(tmp_path, self._HDR, ["32,1536,7168,x,c=1,11.1,8.2,True"])
        problems = [str(v) for v in validate_output_csv(p, self._mandate())]
        assert any("have no row" in s for s in problems)

    def test_non_positive_and_non_numeric_times_are_rejected(self, tmp_path):
        p = self._write(
            tmp_path,
            self._HDR,
            [
                "16,1536,7168,x,c=1,0,8.2,True",
                "17,1536,7168,x,c=1,abc,8.2,True",
            ],
        )
        problems = [str(v) for v in validate_output_csv(p, self._mandate())]
        assert any("not a positive time" in s for s in problems)
        assert any("not a number" in s for s in problems)

    def test_a_comma_in_config_would_break_the_csv(self, tmp_path):
        p = self._write(tmp_path, self._HDR, ['16,1536,7168,x,"a,b",11.1,8.2,True'])
        problems = [str(v) for v in validate_output_csv(p, self._mandate())]
        assert any("comma" in s for s in problems)

    def test_duplicate_shapes_are_reported(self, tmp_path):
        row = "16,1536,7168,x,c=1,11.1,8.2,True"
        p = self._write(tmp_path, self._HDR, [row, row])
        problems = [str(v) for v in validate_output_csv(p, self._mandate())]
        assert any("duplicate" in s for s in problems)

    def test_missing_and_empty_files(self, tmp_path):
        assert validate_output_csv(tmp_path / "nope.csv", self._mandate())
        p = self._write(tmp_path, self._HDR, [])
        assert any("no rows" in str(v) for v in validate_output_csv(p, self._mandate()))

    def test_candidates_are_capped_and_sanitised(self, tmp_path):
        p = tmp_path / "c.json"
        p.write_text(
            json.dumps(
                {
                    "16x1536x7168": [{"backend": "a"}] * 9,
                    "bad": "not a list",
                    "one": {"backend": "solo"},
                }
            ),
            encoding="utf-8",
        )
        out = contract.load_candidates(p, self._mandate())
        assert len(out["16x1536x7168"]) == 5
        assert out["one"] == [{"backend": "solo"}]
        assert "bad" not in out

    def test_unreadable_candidates_yield_nothing(self, tmp_path):
        assert contract.load_candidates(tmp_path / "nope.json", self._mandate()) == {}


class _Clock:
    """A deterministic stand-in for a device, so the protocol itself is testable."""

    def __init__(self, costs):
        self.costs = list(costs)
        self.now = 0.0
        self.i = 0

    def call(self, cost):
        def _fn():
            self.now += cost() if callable(cost) else cost

        return _fn

    def perf_counter(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = _Clock([])
    monkeypatch.setattr("kernelforge.workflows.gemm_tune.tier3.referee.time.perf_counter", c.perf_counter)
    return c


class TestReferee:
    def test_interference_on_one_side_only_is_refused(self, clock):
        # One clean baseline window and four disturbed ones.
        from kernelforge.workflows.gemm_tune.tier3 import referee

        calls = {"n": 0}

        def noisy_baseline():
            calls["n"] += 1
            # Warmup runs first and is not measured; the first *sampled* window is the quiet one.
            if calls["n"] <= referee.WARMUP_CALLS:
                return 1e-6
            sample = (calls["n"] - referee.WARMUP_CALLS - 1) // referee.CALLS_PER_SAMPLE
            return 1e-6 if sample == 0 else 9e-6

        t = time_paired(clock.call(noisy_baseline), clock.call(2e-6), repeats=5)
        assert not t.usable
        assert "unstable" in t.reason and "contradicts" in t.reason

    def test_a_candidate_that_raises_is_data_not_a_crash(self, clock):
        def boom():
            raise RuntimeError("kernel refused this shape")

        t = time_paired(clock.call(1e-6), boom, repeats=3)
        assert not t.usable and "RuntimeError" in t.reason

    def test_a_candidate_that_fails_after_warmup_is_data_not_a_crash(self, clock):
        from kernelforge.workflows.gemm_tune.tier3 import referee

        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] > referee.WARMUP_CALLS:
                raise RuntimeError("kernel faulted mid-timing")

        t = time_paired(clock.call(1e-6), flaky, repeats=3)
        assert (t.usable, t.reason) == (False, "RuntimeError: kernel faulted mid-timing")

    def test_an_undispatchable_candidate_is_recorded_not_dropped(self, clock):
        j = judge_candidates(
            "s",
            [{"backend": "unknown"}],
            ShapeHarness(
                baseline=clock.call(1e-6),
                dispatch=lambda c: None,
            ),
        )
        assert j.best is None
        assert j.timings[0][1].reason == "not dispatchable"

    def test_the_fastest_of_several_wins(self, clock):
        costs = {"a": 4e-6, "b": 1e-6, "c": 2e-6}
        j = judge_candidates(
            "s",
            [{"n": k} for k in costs],
            ShapeHarness(
                baseline=clock.call(8e-6),
                dispatch=lambda c: clock.call(costs[c["n"]]),
            ),
        )
        assert j.best == {"n": "b"}
        assert j.improved

    def test_no_improvement_is_said_plainly(self, clock):
        j = judge_candidates(
            "s",
            [{"n": "a"}],
            ShapeHarness(
                baseline=clock.call(1e-6),
                dispatch=lambda c: clock.call(4e-6),
            ),
        )
        assert not j.improved
        assert j.best_timing.speedup == pytest.approx(0.25)


@pytest.mark.parametrize("bad", ["", "16x1536", "16x1536x7168x4", "16xNx7168", "not-a-shape"])
def test_shape_key_rejects_a_shape_it_cannot_turn_into_m_n_k(bad: str) -> None:
    """It used to answer ``()`` here, which helped nobody."""
    from kernelforge.workflows.gemm_tune.tier3.dispatch import shape_key

    with pytest.raises(ValueError, match="MxNxK"):
        shape_key(bad)


class TestAWinHasToClearTheNoise:
    """Require a speedup above the measured 1.00925x null-comparison noise."""

    def test_the_timing_is_still_reported_when_it_falls_short(self, clock):
        """Refusing to call it a win is not the same as hiding the number."""
        j = judge_candidates(
            "s",
            [{"n": "a"}],
            ShapeHarness(
                baseline=clock.call(1.002e-6),
                dispatch=lambda c: clock.call(1e-6),
            ),
        )
        assert not j.improved
        assert j.to_dict()["best_timing"]["speedup"] == pytest.approx(1.002)


class TestTheAuthorIsToldWhatACandidateHasToLookLike:
    """Expose the exact backend, config, and shape vocabulary accepted by dispatch."""

    def _gap(self, table="bf16_tuned_gemm.csv"):
        return CoverageGap(
            table=table,
            tuner="sglang_dense_bf16",
            env_var="AITER_CONFIG_GEMM_BF16",
            key_schema=["M", "N", "K"],
            miss_count=40,
            reason="sglang_dense_bf16 produced nothing landable",
        )

    def _brief(self, table="bf16_tuned_gemm.csv"):
        return build_mandate(self._gap(table), [{"M": 16, "N": 1536, "K": 7168}]).render()

    def test_every_backend_the_referee_can_run_is_named_in_the_brief(self):
        from kernelforge.workflows.gemm_tune.tier3.dispatch import DENSE_BF16_BACKENDS

        text = self._brief()
        for backend in DENSE_BF16_BACKENDS:
            assert backend in text, f"{backend} is dispatchable but the author is never told"


class TestTheAuthoringSessionHasSomewhereItIsAllowedToWrite:
    """Run writable authoring sessions in an isolated git repository."""

    def _work_dir(self, tmp_path):
        d = tmp_path / "tier3" / "bf16_tuned_gemm_csv"
        d.mkdir(parents=True)
        return d

    def test_an_existing_worktree_is_left_alone(self, tmp_path):
        """The retry loop calls this twice; the second must not wipe the first."""
        from kernelforge.workflows.gemm_tune.tier3.generate import _isolate

        work = self._work_dir(tmp_path)
        _isolate(work)
        (work / "tuner.py").write_text("# attempt 1", encoding="utf-8")
        assert _isolate(work) is None
        assert (work / "tuner.py").read_text(encoding="utf-8") == "# attempt 1"

    def test_git_missing_is_a_reason_not_a_traceback(self, tmp_path, monkeypatch):
        import subprocess

        from kernelforge.workflows.gemm_tune.tier3 import generate

        def no_git(*_a, **_k):
            raise OSError("No such file or directory: 'git'")

        monkeypatch.setattr(subprocess, "run", no_git)
        out = generate._isolate(self._work_dir(tmp_path))
        assert out is not None and not out.ok
        assert "sandbox worktree" in out.reason

    def test_the_session_is_not_started_when_the_sandbox_cannot_be_made(self, tmp_path, monkeypatch):
        """A failure here is reported, not walked past into a doomed session."""
        from kernelforge.workflows.gemm_tune.tier3 import generate
        from kernelforge.workflows.gemm_tune.tier3.mandate import TunerMandate

        monkeypatch.setattr(
            generate,
            "_isolate",
            lambda _w: generate.GeneratedTuner(False, None, "could not prepare a sandbox worktree"),
        )

        def must_not_run(*_a, **_k):
            raise AssertionError("the authoring session was started without a sandbox")

        monkeypatch.setattr(generate, "_run", must_not_run)
        out = generate.generate_tuner(
            TunerMandate(table="t.csv", key_schema=["M"], demand_shapes=[], why_existing_tiers_failed=""),
            tmp_path / "w",
        )
        assert not out.ok and "sandbox worktree" in out.reason


class TestTheAuthoringSessionIsAllowedToDoTheJob:
    """Pre-authorize the write and Python tools required to generate a tuner."""

    def _spec(self, monkeypatch, tmp_path):
        from kernelforge.workflows.gemm_tune.tier3 import generate
        from kernelforge.workflows.gemm_tune.tier3.mandate import TunerMandate

        seen = {}

        class Backend:
            name = "fake"

            def run(self, spec):
                seen["spec"] = spec
                Path(spec.cwd, "tuner.py").write_text("# authored", encoding="utf-8")
                return type("R", (), {"text": "done", "end_reason": "agent_stopped", "session_id": "s"})()

        monkeypatch.setattr(generate, "_isolate", lambda _w: None)
        import kernelforge.agent_backends.registry as reg

        monkeypatch.setattr(reg, "select_default_agent_provider", lambda _m: type("P", (), {"name": "fake"})())
        monkeypatch.setattr(reg, "resolve_agent_runtime", lambda *a, **k: object())
        monkeypatch.setattr(reg, "create_registered_backend", lambda _r: Backend())
        out = generate.generate_tuner(
            TunerMandate(table="t.csv", key_schema=["M"], demand_shapes=[], why_existing_tiers_failed=""),
            tmp_path,
        )
        assert out.ok, out.reason
        return seen["spec"]

    def test_what_the_agent_said_survives_into_the_reason(self, monkeypatch, tmp_path):
        """Otherwise every failure reads the same and explains nothing."""
        from kernelforge.workflows.gemm_tune.tier3 import generate
        from kernelforge.workflows.gemm_tune.tier3.mandate import TunerMandate

        class Silent:
            name = "fake"

            def run(self, _spec):
                return type(
                    "R",
                    (),
                    {
                        "text": "Please grant Bash python3 execution and write access.",
                        "end_reason": "agent_stopped",
                        "session_id": "s",
                    },
                )()

        monkeypatch.setattr(generate, "_isolate", lambda _w: None)
        import kernelforge.agent_backends.registry as reg

        monkeypatch.setattr(reg, "select_default_agent_provider", lambda _m: type("P", (), {"name": "fake"})())
        monkeypatch.setattr(reg, "resolve_agent_runtime", lambda *a, **k: object())
        monkeypatch.setattr(reg, "create_registered_backend", lambda _r: Silent())
        out = generate.generate_tuner(
            TunerMandate(table="t.csv", key_schema=["M"], demand_shapes=[], why_existing_tiers_failed=""),
            tmp_path / "w",
        )
        assert not out.ok
        assert "write access" in out.reason, "the agent named its own blocker and we dropped it"
