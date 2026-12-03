# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The report's op shares are those of a graded wave: its decode steps and its prefill steps, weighted by the time each
takes.

The probe's excerpts are those of ``final_probe.py``: synthetic steps of a profile at equal input and output lengths,
whose step times make a wave of that workload exactly a tenth prefill by time, while a window that holds two prefill
steps among its decode steps can be half prefill.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.orchestrator.trace_analysis.kernel_launchers import read_launched_trace
from hyperloom.orchestrator.trace_analysis.kernel_shares import GpuEvent, kernel_window, trace_events
from hyperloom.orchestrator.trace_analysis.phase_mix import (
    DECODE,
    NAME_COLUMN,
    PREFILL,
    SHARE_COLUMN,
    PhaseWindow,
    Workload,
    graded_mix,
    mix_fields,
    phase_window,
    wave_ms,
    write_mix_table,
)
from hyperloom.orchestrator.trace_analysis.steps import launch_times, read_steps, step_windows
from hyperloom.orchestrator.trace_analysis.tests import final_probe as probe

WORKLOAD = Workload(conc=64, isl=1024, osl=1024)


def _read(phase: str, path: Path, capture: Path | None = None) -> PhaseWindow:
    """``phase``'s window of the trace at ``path``, its graph replays named by the captures in ``capture``."""
    raw = trace_events(path)
    launched = read_launched_trace(raw, path, capture)
    return phase_window(phase, step_windows(launched.events, read_steps(raw), launch_times(raw)), list)


@pytest.fixture
def probe_windows(tmp_path: Path) -> dict[str, PhaseWindow]:
    capture = tmp_path / "graph_capture_profile"
    probe.install_capture(capture)
    return {PREFILL: _read(PREFILL, probe.PREFILL_WINDOW), DECODE: _read(DECODE, probe.DECODE_WINDOW, capture)}


@pytest.fixture
def starved_decode(tmp_path: Path) -> PhaseWindow:
    """The probe's decode steps without the kernels of their graph replays."""
    return _read(DECODE, probe.starve_decode_window(tmp_path / "starved.json.gz"))


def _synthetic(phase: str, steps: int, tokens: int, step_ms: float, kernel: str) -> PhaseWindow:
    """A window of ``steps`` steps that each run one ``kernel`` for ``step_ms``, one after another."""
    events = [GpuEvent(("0", "1"), i * step_ms * 1000, (i + 1) * step_ms * 1000, kernel) for i in range(steps)]
    return PhaseWindow(phase, kernel_window(events, list), steps, tokens, "")


def test_a_wave_is_conc_times_isl_over_the_prefill_step_size_prefill_steps_and_osl_decode_steps() -> None:
    prefill = _synthetic(PREFILL, steps=5, tokens=65536, step_ms=200.0, kernel="B")
    decode = _synthetic(DECODE, steps=32, tokens=0, step_ms=10.0, kernel="A")

    assert wave_ms(prefill, WORKLOAD) == pytest.approx(5 * 200.0)  # 64 x 1024 / 13107.2 tokens per step = 5 steps
    assert wave_ms(decode, WORKLOAD) == pytest.approx(1024 * 10.0)
    mix = graded_mix([prefill, decode], WORKLOAD)
    assert mix.fractions[PREFILL] == pytest.approx(1000 / (1000 + 10240)) and sum(mix.fractions.values()) == 1.0
    assert {row.name: row.percent for row in mix.rows} == pytest.approx(
        {"A": 100 * 10240 / 11240, "B": 100 * 1000 / 11240}
    )


@pytest.mark.parametrize(
    ("workload", "prefill_ms"),
    [
        (Workload(conc=32, isl=1024, osl=1024), 500.0),  # half the requests, half the prompt tokens
        (Workload(conc=64, isl=512, osl=1024), 500.0),
        (Workload(conc=64, isl=1024, osl=2048), 1000.0),  # the prefill does not depend on the output length
    ],
)
def test_the_fractions_follow_the_workload_not_a_constant(workload: Workload, prefill_ms: float) -> None:
    prefill = _synthetic(PREFILL, steps=5, tokens=65536, step_ms=200.0, kernel="B")
    decode = _synthetic(DECODE, steps=32, tokens=0, step_ms=10.0, kernel="A")

    assert wave_ms(prefill, workload) == pytest.approx(prefill_ms)
    assert wave_ms(decode, workload) == pytest.approx(workload.osl * 10.0)
    shares = graded_mix([prefill, decode], workload).fractions
    assert shares[PREFILL] == pytest.approx(prefill_ms / (prefill_ms + workload.osl * 10.0))


def test_the_probes_wave_is_a_tenth_prefill_and_its_shares_are_near_the_decode_windows(
    probe_windows: dict[str, PhaseWindow],
) -> None:
    """Paged attention is 30% of the decode window and runs in no prefill step; a wave has it at 27%, far above the 15%
    a window that is half prefill by time would read."""
    mix = graded_mix([probe_windows[PREFILL], probe_windows[DECODE]], WORKLOAD)

    assert mix.degraded_reason == "" and mix.note == ""
    assert wave_ms(probe_windows[PREFILL], WORKLOAD) == pytest.approx(102.4)  # 65536 prompt tokens: 4 steps of 25.6 ms
    assert wave_ms(probe_windows[DECODE], WORKLOAD) == pytest.approx(921.6)  # 1024 steps of 0.9 ms
    assert mix.fractions[PREFILL] == pytest.approx(0.1) and sum(mix.fractions.values()) == 1.0
    top = {row.name: row for row in mix.rows[:5]}
    assert next(iter(top)) == probe.PAGED_ATTENTION
    paged = top[probe.PAGED_ATTENTION]
    assert (paged.percent, paged.by_phase[DECODE], paged.by_phase[PREFILL]) == pytest.approx((27.0, 30.0, 0.0))
    half_prefill = 0.5 * paged.by_phase[DECODE] + 0.5 * paged.by_phase[PREFILL]
    assert paged.percent > half_prefill + 10  # not what a half-prefill window gives it
    assert all(abs(row.percent - row.by_phase[DECODE]) < 4 for row in top.values())
    merged = f"{probe.CK_GEMM} [DecoderMLP.MergedColumnParallelLinear]"
    assert (top[merged].by_phase[DECODE], top[merged].by_phase[PREFILL]) == pytest.approx((13.33, 45.0), abs=0.01)
    assert top[merged].percent == pytest.approx(16.5)  # the prefill's GEMM-heavy 45% counts a tenth, not half
    assert sum(row.percent for row in mix.rows) == pytest.approx(100.0)
    for row in mix.rows:
        assert row.percent == pytest.approx(
            mix.fractions[DECODE] * row.by_phase[DECODE] + mix.fractions[PREFILL] * row.by_phase[PREFILL]
        )


def test_the_table_the_op_shares_are_read_from_holds_the_weighted_shares_and_each_phases_own(
    probe_windows: dict[str, PhaseWindow], tmp_path: Path
) -> None:
    mix = graded_mix([probe_windows[PREFILL], probe_windows[DECODE]], WORKLOAD)
    table = tmp_path / "kernel_shares.csv"
    write_mix_table(mix, table)

    with table.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert list(rows[0]) == ["name", "Percentage (%)", "decode_percent", "prefill_percent"]
    shares = {row[NAME_COLUMN]: float(row[SHARE_COLUMN]) for row in rows}
    assert next(iter(shares)) == probe.PAGED_ATTENTION and len(shares) == len(mix.rows)
    assert shares[probe.PAGED_ATTENTION] == pytest.approx(27.0)
    assert (float(rows[0]["decode_percent"]), float(rows[0]["prefill_percent"])) == pytest.approx((30.0, 0.0))
    assert sum(shares.values()) == pytest.approx(100.0, abs=0.01)


def test_the_result_says_the_weights_and_the_windows_it_used(
    probe_windows: dict[str, PhaseWindow], tmp_path: Path
) -> None:
    mix = graded_mix([probe_windows[PREFILL], probe_windows[DECODE]], WORKLOAD)

    fields = mix_fields([probe_windows[PREFILL], probe_windows[DECODE]], mix, tmp_path / "t.csv")

    assert fields["phase_fractions"] == {"prefill": 0.1, "decode": 0.9}
    prefill, decode = fields["phase_windows"][PREFILL], fields["phase_windows"][DECODE]
    assert (
        set(prefill)
        == set(decode)
        == {
            "used",
            "steps",
            "tokens",
            "step_ms",
            "window_kernel_ms",
            "window_gpu_busy_percent",
            "excluded_events",
            "excluded_claimed_ms",
            "excluded_estimated_ms",
            "degraded_reason",
        }
    )
    assert (prefill["steps"], prefill["tokens"], prefill["used"]) == (2, 32768, True)
    assert (decode["steps"], decode["tokens"], decode["used"]) == (4, 0, True)
    assert (decode["step_ms"], prefill["step_ms"]) == (0.9, 25.6)
    assert fields["kernel_shares_path"] == str(tmp_path / "t.csv") and fields["window_degraded_reason"] == ""
    assert (fields["excluded_events"], fields["phase_note"]) == (0, "")


def test_a_phase_the_trace_annotates_no_step_of_leaves_the_other_alone_and_the_result_says_so(
    probe_windows: dict[str, PhaseWindow], tmp_path: Path
) -> None:
    gone = _read(PREFILL, probe.DECODE_WINDOW)
    mix = graded_mix([gone, probe_windows[DECODE]], WORKLOAD)

    assert dict(mix.fractions) == {PREFILL: 0.0, DECODE: 1.0}
    assert {row.name: row.percent for row in mix.rows} == pytest.approx(probe_windows[DECODE].kernels.shares)  # type: ignore[union-attr]
    assert mix.note == (
        "the decode window stands for the whole wave: the prefill window gives none (the trace annotates no prefill step)"
    )
    assert mix_fields([gone, probe_windows[DECODE]], mix, tmp_path / "t.csv")["phase_windows"][PREFILL]["used"] is False


def test_a_decode_window_without_its_graph_replay_kernels_cannot_leave_the_prefill_window_to_stand_for_the_wave(
    probe_windows: dict[str, PhaseWindow], starved_decode: PhaseWindow, tmp_path: Path
) -> None:
    """The prefill window alone is a tenth of a graded wave: its GEMM-led shares would put every ceiling in the brief
    wrong. The starved window's step time is its span over its steps, so it reads as 88% of the wave here."""
    mix = graded_mix([probe_windows[PREFILL], starved_decode], WORKLOAD)

    assert not starved_decode.usable and "fill 4.4% of its 2.91 ms GPU span" in starved_decode.reason
    assert mix.rows == () and dict(mix.fractions) == {} and mix.note == ""
    assert mix.degraded_reason.startswith("the decode window is missing or degraded, it is 87.9% of a graded wave, so ")
    assert "the prefill window's shares (12.1% of it) cannot stand for the wave (the decode window: " in (
        mix.degraded_reason
    )
    assert mix.degraded_reason.endswith(f"(the decode window: {starved_decode.reason})")
    assert (
        mix_fields([probe_windows[PREFILL], starved_decode], mix, tmp_path / "t.csv")["window_degraded_reason"]
        == mix.degraded_reason
    )


def test_the_reason_gives_the_missing_windows_share_of_the_wave_from_the_probes_step_times(
    probe_windows: dict[str, PhaseWindow],
) -> None:
    """A degraded window's step is its GPU span over its steps (3.80 ms over 4 here), a little over its kernel time."""
    decode = replace(probe_windows[DECODE], reason="graph-replay kernels missing")

    mix = graded_mix([probe_windows[PREFILL], decode], WORKLOAD)

    assert mix.rows == () and dict(mix.fractions) == {}
    assert mix.degraded_reason == (
        "the decode window is missing or degraded, it is 90.5% of a graded wave, so the prefill window's shares (9.5% of "
        "it) cannot stand for the wave (the decode window: "
        "graph-replay kernels missing)"
    )


def test_a_degraded_prefill_window_leaves_the_decode_window_to_stand_for_a_wave_it_is_most_of(
    probe_windows: dict[str, PhaseWindow],
) -> None:
    prefill = replace(probe_windows[PREFILL], reason="graph-replay kernels missing")

    mix = graded_mix([prefill, probe_windows[DECODE]], WORKLOAD)

    assert mix.degraded_reason == "" and dict(mix.fractions) == {PREFILL: 0.0, DECODE: 1.0}
    assert mix.note == (
        "the decode window stands for the whole wave: the prefill window gives none (graph-replay kernels missing), "
        "it is 10.1% of a graded wave"  # by its span, 51.6 ms over the 51.2 ms its kernels fill
    )
    assert {row.name: row.percent for row in mix.rows} == pytest.approx(probe_windows[DECODE].kernels.shares)  # type: ignore[union-attr]


@pytest.mark.parametrize(("osl", "stands"), [(99, True), (100, False), (101, False)])
def test_a_window_stands_for_the_wave_only_if_its_phase_is_more_than_half_of_it(osl: int, stands: bool) -> None:
    """Prefill is 1000 ms of the wave; decode is 10 ms x osl, so at 100 steps they are half each."""
    prefill = _synthetic(PREFILL, steps=4, tokens=65536, step_ms=250.0, kernel="B")
    decode = replace(_synthetic(DECODE, steps=32, tokens=0, step_ms=10.0, kernel="A"), reason="degraded")

    mix = graded_mix([prefill, decode], Workload(conc=64, isl=1024, osl=osl))

    assert (mix.degraded_reason == "") is stands and bool(mix.rows) is stands


@pytest.mark.parametrize("case", ["no workload", "the trace annotates no decode step"])
def test_where_the_missing_windows_share_of_the_wave_cannot_be_taken_the_other_stands_as_it_did(
    probe_windows: dict[str, PhaseWindow], starved_decode: PhaseWindow, case: str
) -> None:
    decode = starved_decode if case == "no workload" else _read(DECODE, probe.PREFILL_WINDOW)

    mix = graded_mix([probe_windows[PREFILL], decode], None if case == "no workload" else WORKLOAD)

    assert not decode.usable and mix.degraded_reason == "" and dict(mix.fractions) == {PREFILL: 1.0, DECODE: 0.0}
    assert mix.note.startswith("the prefill window stands for the whole wave: the decode window gives none (")
    assert "graded wave" not in mix.note
    assert {row.name: row.percent for row in mix.rows} == pytest.approx(probe_windows[PREFILL].kernels.shares)  # type: ignore[union-attr]


def test_with_neither_window_the_shares_are_degraded_and_the_reason_names_both(
    starved_decode: PhaseWindow, tmp_path: Path
) -> None:
    gone = _read(PREFILL, probe.DECODE_WINDOW)

    mix = graded_mix([gone, starved_decode], WORKLOAD)

    assert mix.rows == () and dict(mix.fractions) == {}
    assert "the prefill window: the trace annotates no prefill step" in mix.degraded_reason
    assert "the decode window: the window's recorded GPU kernels fill 4.4%" in mix.degraded_reason
    fields = mix_fields([gone, starved_decode], mix, tmp_path / "t.csv")
    assert fields["kernel_shares_path"] == "" and fields["window_degraded_reason"] == mix.degraded_reason
    assert fields["phase_fractions"] == {} and fields["excluded_events"] == 0


def test_a_prefill_window_whose_steps_name_no_prompt_tokens_is_not_used() -> None:
    raw = trace_events(probe.PREFILL_WINDOW)
    windows = step_windows(
        read_launched_trace(raw, probe.PREFILL_WINDOW, None).events, read_steps(raw), launch_times(raw)
    )

    prefill = phase_window(PREFILL, replace(windows, tokens=dict.fromkeys(windows.tokens, 0)), list)

    assert not prefill.usable and prefill.reason == "the trace's prefill step annotations name no prompt tokens"


def test_two_windows_cannot_be_weighted_without_the_workload_one_window_needs_none(
    probe_windows: dict[str, PhaseWindow],
) -> None:
    both = graded_mix([probe_windows[PREFILL], probe_windows[DECODE]], None)
    alone = graded_mix([_read(PREFILL, probe.DECODE_WINDOW), probe_windows[DECODE]], None)

    assert both.rows == () and "split_conc, split_isl and split_osl" in both.degraded_reason
    assert alone.degraded_reason == "" and alone.rows


def test_a_workload_whose_wave_time_overflows_is_degraded_not_nan(probe_windows: dict[str, PhaseWindow]) -> None:
    mix = graded_mix([probe_windows[PREFILL], probe_windows[DECODE]], Workload(conc=1e308, isl=1e308, osl=1e308))

    assert mix.rows == () and dict(mix.fractions) == {} and "not a finite number" in mix.degraded_reason


@pytest.mark.parametrize(
    ("hints", "expected"),
    [
        ({"split_conc": "64", "split_isl": "1024", "split_osl": "1024"}, Workload(64, 1024, 1024)),
        ({"split_conc": "64", "split_isl": "1024", "split_osl": "128.5", "split_r": "1"}, Workload(64, 1024, 128.5)),
        ({"split_conc": "64", "split_osl": "1024"}, None),
        ({}, None),
        ({"split_conc": "64", "split_isl": "0", "split_osl": "1024"}, None),
        ({"split_conc": "many", "split_isl": "1024", "split_osl": "1024"}, None),
        ({"split_conc": "64", "split_isl": "nan", "split_osl": "1024"}, None),
        (
            {
                "split_conc": "16",
                "measured_isl": "7600",
                "measured_osl": "100",
                "measured_lengths_source": "the baseline",
            },
            Workload(16, 7600, 100, "the baseline"),
        ),
        # lengths no one says the source of
        ({"split_conc": "16", "measured_isl": "7600", "measured_osl": "100"}, None),
        ({"split_conc": "16", "measured_isl": "7600", "measured_lengths_source": "the baseline"}, None),
        (
            {"split_conc": "16", "measured_isl": "0", "measured_osl": "100", "measured_lengths_source": "the baseline"},
            None,
        ),
        (
            {
                "split_conc": "64",
                "split_isl": "1024",
                "split_osl": "1024",
                "measured_isl": "7600",
                "measured_osl": "100",
                "measured_lengths_source": "the baseline",
            },
            Workload(64, 1024, 1024),
        ),
    ],
)
def test_the_workload_is_the_requests_conc_isl_and_osl_or_nothing(
    hints: dict[str, str], expected: Workload | None
) -> None:
    assert Workload.from_hints(hints) == expected


def test_an_agentx_point_with_both_windows_is_weighted_by_its_measured_lengths_and_the_note_says_which() -> None:
    """An AgentX profile at concurrency 16 whose trace has a 1021-token prefill step of 128.922 ms and decode steps of
    10.105 ms: a wave of requests of 7600 computed prompt and 100 output tokens is 93.8% prefill by time."""
    prefill = _synthetic(PREFILL, 1, 1021, 128.922, "gemm")
    decode = _synthetic(DECODE, 32, 0, 10.105, "paged_attention")
    hints = {"split_conc": "16"}
    measured = {"measured_isl": "7600", "measured_osl": "100", "measured_lengths_source": "the baseline's lengths"}

    mix = graded_mix([prefill, decode], Workload.from_hints({**hints, **measured}))
    unweighted = graded_mix([prefill, decode], Workload.from_hints(hints))

    assert mix.degraded_reason == "" and {row.name for row in mix.rows} == {"gemm", "paged_attention"}
    assert mix.fractions[PREFILL] == pytest.approx(0.938, abs=1e-3)
    assert mix.note == "the prefill and decode windows are weighted by the baseline's lengths"
    assert unweighted.rows == () and "split_conc, split_isl and split_osl" in unweighted.degraded_reason


def test_a_point_that_names_its_lengths_gets_no_note_on_its_weights(probe_windows: dict[str, PhaseWindow]) -> None:
    mix = graded_mix([probe_windows[PREFILL], probe_windows[DECODE]], WORKLOAD)

    assert mix.rows and mix.note == ""
