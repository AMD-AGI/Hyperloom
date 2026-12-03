# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the launch-time check on a session's compute-partition shape."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hyperloom.common.gpu_partition import PartitionModel, layout_for
from hyperloom.orchestrator.actions.executors.gpu import _partition_shape as ps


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


class TestUnpartitionedCard:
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


class TestPerStreamFootprint:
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


class TestFrameworkFanout:
    """The finding this fixes: ``--framework`` defaults to ``None``."""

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

    def test_a_mode_mismatch_exits_two(self, export):
        with pytest.raises(SystemExit) as exit_info:
            export(layout=SPX_288, declared_mode="CPX")
        assert exit_info.value.code == 2

    def test_a_declared_mode_on_an_unreadable_card_exits_two(self, export):
        with pytest.raises(SystemExit) as exit_info:
            export(layout=None, declared_mode="CPX")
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

    def test_a_scriptable_session_is_still_refused_without_flags(self, export, monkeypatch):
        """Where the fan-out is real, the default of two streams is a real premise."""
        monkeypatch.setattr(ps, "per_stream_footprint_gib", lambda *a, **k: (20.7, "weights"))
        with pytest.raises(SystemExit) as exit_info:
            export(framework="xdit")
        assert exit_info.value.code == 2

    def test_a_multi_node_assertion_exits_rather_than_going_unchecked(self, export):
        """Same rule as an unreadable card: unverifiable is not satisfied."""
        with pytest.raises(SystemExit) as exit_info:
            export(nodes=2, declared_mode="CPX")
        assert exit_info.value.code == 2

    def test_a_stale_shape_cannot_be_inherited_from_the_shell(self, export, monkeypatch):
        """A second session in the same shell must not adopt the first one's shape."""
        monkeypatch.setenv(ps.PARTITION_MODE_ENV, "CPX")
        monkeypatch.setenv(ps.PARTITION_COUNT_ENV, "8")
        export(layout=None)
        assert ps.PARTITION_MODE_ENV not in ps.os.environ
