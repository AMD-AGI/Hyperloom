# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the launch-time check on a session's compute-partition shape."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hyperloom.common import gpu_partition as gp
from hyperloom.common.gpu_partition import PartitionModel, layout_for
from hyperloom.orchestrator.actions.executors.gpu import _partition_shape as ps
from hyperloom.orchestrator.tests._fixtures import MI355X_CARD, publish_card


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    for key in (
        ps.PARTITION_GPU_ENV,
        ps.PARTITION_MODE_ENV,
        ps.PARTITION_COUNT_ENV,
        ps.PARTITION_CU_ENV,
        ps.PARTITION_STREAMS_ENV,
        ps.PARTITION_TOTAL_STREAMS_ENV,
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def card(monkeypatch):
    """Present a card in a given shape, or none at all."""

    def present(layout):
        monkeypatch.setattr(ps, "observe_partition", lambda gpu_id: layout)

    return present


def _layout(mode, cu, gib=None):
    return layout_for(mode, cu_per_partition=cu, gib_per_partition=gib)


def _measured(gib):
    """A model whose session state carries a measured per-stream peak of ``gib``."""
    return PartitionModel(shared_state=SimpleNamespace(current_best={"peak_gib_per_stream": gib}))


CPX_36 = _layout("CPX", 32, 36.0)
SPX_288 = _layout("SPX", 256, 288.0)


def test_the_shape_is_sized_by_the_partitioned_gpu_not_by_the_session_card(monkeypatch):
    """GPU 3 is in CPX while the session's card is a whole MI355X."""
    publish_card(monkeypatch, MI355X_CARD)
    monkeypatch.setenv(ps.PARTITION_GPU_ENV, "3")
    device = {"gpu": 3, "asic": {"target_graphics_version": "gfx950", "num_compute_units": 32}, "vram": {"size": 36862}}
    answers = {
        "partition": {"current_partition": [{"gpu_id": 3, "accelerator_type": "CPX"}]},
        "static": {"gpu_data": [device]},
    }
    monkeypatch.setattr(gp, "_amd_smi_json", lambda args: answers[args[0]])

    layout = ps.validate_session_shape().layout

    assert layout is not None and (layout.mode, layout.cu_per_partition) == ("CPX", 32)
    assert layout.gib_per_partition == pytest.approx(36.0, abs=0.1)


class TestDeclaredMode:
    def test_a_match_proceeds(self, card):
        card(CPX_36)
        verdict = ps.validate_session_shape(declared_mode="CPX", model=_measured(4.0))
        assert verdict.ok is True

    def test_no_declaration_accepts_whatever_the_card_is_in(self, card):
        card(CPX_36)
        verdict = ps.validate_session_shape(model=_measured(4.0))
        assert verdict.ok is True
        assert verdict.layout is not None
        assert verdict.layout.mode == "CPX"


class TestUnpartitionedCard:
    def test_spx_needs_no_feasibility_check(self, card):
        """One partition is the whole card, which every session already assumes."""
        card(SPX_288)
        verdict = ps.validate_session_shape(model=_measured(200.0), streams=4)

        assert verdict.ok is True
        assert not any("Streams per partition" in note for note in verdict.notes)

    def test_the_shape_is_still_recorded(self, card):
        card(SPX_288)
        verdict = ps.validate_session_shape()
        assert any("SPX" in note for note in verdict.notes)


class TestFeasibility:
    def test_a_measured_refusal_says_it_was_measured(self, card):
        """Measured and weights-only call for different responses from an operator."""
        card(CPX_36)
        verdict = ps.validate_session_shape(streams=2, model=_measured(20.7))
        assert "a measured per-stream peak" in verdict.refusal

    def test_a_fit_reports_the_headroom_it_checked(self, card):
        card(CPX_36)
        verdict = ps.validate_session_shape(streams=2, model=_measured(10.0))

        assert verdict.ok is True
        assert any("20.0 GiB needed of 36.0 GiB" in note for note in verdict.notes)

    def test_an_unknown_footprint_warns_and_runs(self, card):
        """Refusing here would ground every session that cannot be sized."""
        card(CPX_36)
        verdict = ps.validate_session_shape(streams=2)

        assert verdict.ok is True
        assert any("out-of-memory failure rather than a refusal" in w for w in verdict.warnings)

    def test_unreported_partition_memory_warns_and_runs(self, card):
        card(_layout("CPX", 32, gib=None))
        verdict = ps.validate_session_shape(streams=2, model=_measured(20.7))

        assert verdict.ok is True
        assert any("reported no usable per-partition memory" in w for w in verdict.warnings)


class TestOmittedStreams:
    """An omitted ``streams`` takes the default."""

    def test_omitted_streams_still_take_the_default(self, card):
        card(CPX_36)
        verdict = ps.validate_session_shape(model=_measured(1.0))
        assert verdict.ok is True
        assert any(f"Streams per partition: {ps.DEFAULT_STREAMS_PER_PARTITION}" in n for n in verdict.notes)


class TestFitCheckNeedsAFanOut:
    """A partitioned card met by a session that will not place work on partitions."""

    def test_the_shape_is_still_recorded(self, card):
        """Provenance is the point; withholding the refusal must not lose the mode."""
        card(CPX_36)
        verdict = ps.validate_session_shape(fanout_expected=False)

        assert verdict.layout is not None
        assert verdict.layout.mode == "CPX"
        assert any("CPX" in note for note in verdict.notes)

    def test_it_says_the_numbers_belong_to_an_unknown_fraction_of_the_card(self, card):
        card(CPX_36)
        verdict = ps.validate_session_shape(fanout_expected=False)
        assert any("unknown fraction of the card" in w for w in verdict.warnings)


class TestASizedShape:
    def test_a_fitting_workload_warns_about_nothing(self, card):
        card(CPX_36)
        verdict = ps.validate_session_shape(model=_measured(4.0))
        assert verdict.warnings == ()


class TestPerStreamFootprint:
    def test_a_param_overrides_a_prior_run(self):
        state = type("S", (), {"current_best": {"peak_gib_per_stream": 9.0}, "model_path": ""})()
        assert ps.per_stream_footprint_gib({"peak_gib_per_stream": 3.0}, state)[0] == 3.0

    @pytest.mark.parametrize("bad", ["n/a", None, 0, -1, [1]])
    def test_an_unusable_reading_is_treated_as_unknown(self, bad):
        """The contract is "refuse nothing when unknown", and malformed is unknown."""
        assert ps.per_stream_footprint_gib({"peak_gib_per_stream": bad}) == (0.0, "")

    def test_an_unreadable_checkpoint_is_unknown_not_fatal(self, monkeypatch):
        state = type("S", (), {"current_best": {}, "model_path": "/nonexistent/model"})()
        assert ps.per_stream_footprint_gib(None, state) == (0.0, "")


class TestRuntimeEnv:
    def test_publishes_the_shape_the_entrypoint_fans_out_on(self):
        env = ps.runtime_env(CPX_36, 2)
        assert env == {
            ps.PARTITION_MODE_ENV: "CPX",
            ps.PARTITION_COUNT_ENV: "8",
            ps.PARTITION_CU_ENV: "32",
            ps.PARTITION_STREAMS_ENV: "2",
            ps.PARTITION_TOTAL_STREAMS_ENV: "16",
        }


class TestSessionShapeSummary:
    def test_it_is_json_safe(self):
        import json

        json.dumps(ps.session_shape_summary(CPX_36, 2))


class TestReportedProvenance:
    """What the report says about the partition shape."""

    @staticmethod
    def _render(shape):
        from hyperloom.orchestrator.actions.executors.report import (
            _format_compute_partition_section,
        )

        return "\n".join(_format_compute_partition_section({"compute_partition": shape}))

    def test_the_cu_count_is_reported(self):
        assert "CU per partition  : 32\n" in self._render(ps.session_shape_summary(CPX_36, 2)) + "\n"

    def test_a_session_that_cannot_fan_out_is_told_the_figure_is_one_device(self):
        shape = ps.session_shape_summary(CPX_36, 2, fanout_expected=False)
        assert "does not place work on individual partitions" in self._render(shape)

    def test_a_session_that_cannot_fan_out_claims_no_stream_placement(self):
        """A stated total concurrency above a paragraph denying it is a contradiction."""
        shape = ps.session_shape_summary(CPX_36, 2, fanout_expected=False)
        assert "streams/partition" not in self._render(shape)
        assert "streams/partition" in self._render(ps.session_shape_summary(CPX_36, 2))

    def test_an_unpartitioned_card_renders_nothing(self):
        assert self._render(ps.session_shape_summary(SPX_288, 2)) == ""


class TestEnvReaders:
    @pytest.mark.parametrize(("raw", "expected"), [("3", 3), ("-1", 0), ("", 0), ("x", 0)])
    def test_the_gpu_id_is_clamped_and_never_raises(self, monkeypatch, raw, expected):
        monkeypatch.setenv(ps.PARTITION_GPU_ENV, raw)
        assert ps.partition_gpu_id() == expected

    @pytest.mark.parametrize("raw", ["abc", "-1", "0x3", "2.5"])
    def test_an_unusable_gpu_id_is_warned_about_not_swallowed(self, monkeypatch, caplog, raw):
        """Card 0's topology filed as the session's is the mislabelling this prevents."""
        monkeypatch.setenv(ps.PARTITION_GPU_ENV, raw)
        with caplog.at_level("WARNING"):
            assert ps.partition_gpu_id() == 0

        messages = [r.getMessage() for r in caplog.records]
        assert any(ps.PARTITION_GPU_ENV in m for m in messages)
        assert any(repr(raw) in m for m in messages)
        assert any("may not be this session's" in m for m in messages)

    @pytest.mark.parametrize("raw", ["0", "7", ""])
    def test_a_usable_gpu_id_says_nothing(self, monkeypatch, caplog, raw):
        monkeypatch.setenv(ps.PARTITION_GPU_ENV, raw)
        with caplog.at_level("WARNING"):
            ps.partition_gpu_id()
        assert caplog.records == []


class TestFrameworkFanout:
    """The finding this fixes: ``--framework`` defaults to ``None``."""

    @pytest.mark.parametrize("scriptable", ["xdit", "custom", "XDiT"])
    def test_a_scriptable_framework_can_place_work_per_partition(self, scriptable):
        from hyperloom.inference_optimizer.cli.session_setup import _partition_fanout_supported

        assert _partition_fanout_supported(scriptable) == (True, "")

    @pytest.mark.parametrize("serving", ["vllm", "sglang", "atom"])
    def test_a_serving_framework_is_refused_with_a_reason(self, serving):
        from hyperloom.inference_optimizer.cli.session_setup import _partition_fanout_supported

        supported, detail = _partition_fanout_supported(serving)
        assert supported is False
        assert "runs a server" in detail

    @pytest.mark.parametrize("unresolved", [None, "", "   "])
    def test_an_unresolved_framework_says_so_rather_than_passing_silently(self, unresolved):
        """A truthiness guard here reads as "checked and fine" while meaning "not checked"."""
        from hyperloom.inference_optimizer.cli.session_setup import _partition_fanout_supported

        supported, detail = _partition_fanout_supported(unresolved)
        assert supported is False
        assert "not resolved yet" in detail


class TestCliExport:
    """The launch entry point: validates, publishes, or exits 2."""

    @pytest.fixture
    def export(self, card, monkeypatch):
        from hyperloom.inference_optimizer.cli import session_setup

        monkeypatch.setattr(session_setup.os, "environ", dict(session_setup.os.environ), raising=False)

        def call(layout=CPX_36, *, declared_mode=None, streams_per_partition=None, model_path=None, **kw):
            card(layout)
            kw.setdefault("framework", "xdit")
            model = session_setup.PartitionModel(model_path, kw.pop("precision", None), kw.pop("shared_state", None))
            return session_setup._export_partition_shape(
                session_setup.PartitionRequest(declared_mode, streams_per_partition), model=model, **kw
            )

        return call

    def test_an_unreadable_card_without_a_flag_publishes_nothing(self, export):
        assert export(layout=None) == {}

    def test_a_mode_mismatch_exits_two(self, export):
        with pytest.raises(SystemExit) as exit_info:
            export(layout=SPX_288, declared_mode="CPX")
        assert exit_info.value.code == 2

    def test_a_declared_mode_on_an_unreadable_card_exits_two(self, export):
        with pytest.raises(SystemExit) as exit_info:
            export(layout=None, declared_mode="CPX")
        assert exit_info.value.code == 2

    def test_a_misspelled_mode_exits_two_at_launch(self, export):
        with pytest.raises(SystemExit) as exit_info:
            export(declared_mode="OPX")
        assert exit_info.value.code == 2

    def test_the_workload_is_actually_sized_at_launch(self, export, monkeypatch):
        """Without the model path reaching the resolver, the check can only ever warn."""
        seen: dict = {}

        def spy(params=None, shared_state=None):
            seen.update(params or {})
            return 0.0, ""

        monkeypatch.setattr(ps, "per_stream_footprint_gib", spy)
        export(model_path="/models/flux", precision="bf16")
        assert seen.get("model_path") == "/models/flux"
        assert seen.get("precision") == "bf16"

    @pytest.mark.parametrize("invalid", [0, -1])
    def test_a_non_positive_stream_count_exits_rather_than_defaulting(self, export, invalid):
        """``0 or DEFAULT`` is DEFAULT, which would honour a mistake as the default."""
        with pytest.raises(SystemExit) as exit_info:
            export(streams_per_partition=invalid)
        assert exit_info.value.code == 2

    def test_a_resume_re_checks_rather_than_trusts_the_archive(self, export):
        """A card can be repartitioned while a session is stopped."""
        from hyperloom.inference_optimizer.cli import session_setup

        args = type("A", (), {"compute_partition_mode": None, "streams_per_partition": None})()
        state = type("S", (), {"compute_partition": {"mode": "CPX", "streams_per_partition": 4}})()
        session_setup._restore_partition_shape_from_state(args, state)

        assert (args.compute_partition_mode, args.streams_per_partition) == ("CPX", 4)
        with pytest.raises(SystemExit):
            export(layout=SPX_288, declared_mode=args.compute_partition_mode)

    def test_a_resume_flag_overrides_the_archive(self, export):
        from hyperloom.inference_optimizer.cli import session_setup

        args = type("A", (), {"compute_partition_mode": "DPX", "streams_per_partition": 1})()
        state = type("S", (), {"compute_partition": {"mode": "CPX", "streams_per_partition": 4}})()
        session_setup._restore_partition_shape_from_state(args, state)

        assert (args.compute_partition_mode, args.streams_per_partition) == ("DPX", 1)

    def test_a_resume_of_an_unpartitioned_session_restores_nothing(self, export):
        from hyperloom.inference_optimizer.cli import session_setup

        args = type("A", (), {"compute_partition_mode": None, "streams_per_partition": None})()
        session_setup._restore_partition_shape_from_state(args, type("S", (), {"compute_partition": {}})())

        assert (args.compute_partition_mode, args.streams_per_partition) == ("", None)

    def test_a_serving_session_on_a_split_card_is_not_refused_without_flags(self, export, monkeypatch):
        """The reported bug: a plain sglang run exited 2 on a card someone else left in CPX."""
        monkeypatch.setattr(ps, "per_stream_footprint_gib", lambda *a, **k: (20.7, "weights"))
        shape = export(framework="sglang")

        assert shape["mode"] == "CPX"
        assert shape["fanout_expected"] is False

    def test_the_same_session_is_still_refused_when_the_operator_asks_for_the_shape(self, export, monkeypatch):
        """Naming the flags asserts the shape, and an assertion is held to."""
        monkeypatch.setattr(ps, "per_stream_footprint_gib", lambda *a, **k: (20.7, "weights"))
        with pytest.raises(SystemExit) as exit_info:
            export(framework="sglang", streams_per_partition=2)
        assert exit_info.value.code == 2

    def test_a_scriptable_session_is_still_refused_without_flags(self, export, monkeypatch):
        """Where the fan-out is real, the default of two streams is a real premise."""
        monkeypatch.setattr(ps, "per_stream_footprint_gib", lambda *a, **k: (20.7, "weights"))
        with pytest.raises(SystemExit) as exit_info:
            export(framework="xdit")
        assert exit_info.value.code == 2

    def test_a_serving_framework_is_handed_no_fan_out_instruction(self, export):
        """Stating a concurrency nothing will drive is the contradiction here."""
        from hyperloom.inference_optimizer.cli import session_setup

        assert export(framework="sglang")["mode"] == "CPX"
        assert ps.PARTITION_STREAMS_ENV not in session_setup.os.environ
        assert ps.PARTITION_TOTAL_STREAMS_ENV not in session_setup.os.environ

    def test_a_serving_framework_still_publishes_the_topology(self, export):
        """Otherwise the platform fingerprint loses the mode -- the whole point."""
        from hyperloom.inference_optimizer.cli import session_setup

        export(framework="sglang")
        assert session_setup.os.environ.get(ps.PARTITION_MODE_ENV) == "CPX"

    def test_the_summary_carries_what_the_env_cannot(self, export):
        """The published variables are a lossy subset: no provenance, no memory."""
        shape = export(framework="xdit")
        assert shape["gib_per_partition"] == 36.0

    def test_an_explicit_zero_on_resume_still_reaches_the_guard(self, export):
        """Falsiness here would read the mistake as "omitted" and paper over it."""
        from hyperloom.inference_optimizer.cli import session_setup

        args = type("A", (), {"compute_partition_mode": None, "streams_per_partition": 0})()
        state = type("S", (), {"compute_partition": {"mode": "CPX", "streams_per_partition": 4}})()
        session_setup._restore_partition_shape_from_state(args, state)

        assert args.streams_per_partition == 0
        with pytest.raises(SystemExit) as exit_info:
            export(streams_per_partition=args.streams_per_partition)
        assert exit_info.value.code == 2

    def test_a_stale_shape_cannot_be_inherited_from_the_shell(self, export, monkeypatch):
        """A second session in the same shell must not adopt the first one's shape."""
        monkeypatch.setenv(ps.PARTITION_MODE_ENV, "CPX")
        monkeypatch.setenv(ps.PARTITION_COUNT_ENV, "8")
        export(layout=None)
        assert ps.PARTITION_MODE_ENV not in ps.os.environ
