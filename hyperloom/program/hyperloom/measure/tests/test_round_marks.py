# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The phases of a round, read off the marks its runs leave in their run_dirs beside their server logs.

The run_dirs are laid out the way ``run_grid`` and an inference_suite round lay them out (the same helpers make them) and are
found the way the test runner finds them (``grid_run_dirs``); the marks are written the way an inference_suite round
writes them (``server_ready_at``, ``kv_metrics.json``); the cases are the
rounds a test is made of: a graded test's warmup round and its measured round, a round with a warmup run in front of its
measured one, an AgentX round, a round whose server never got ready.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest
import yaml

from hyperloom.contracts.measurement import PhaseTiming
from hyperloom.measure import round_marks
from hyperloom.measure.phases import PhaseRecorder
from hyperloom.measure.round_marks import (
    ROLE_BOOT,
    ROLE_EVAL,
    ROLE_MEASURE,
    ROLE_WARMUP,
    Boundary,
    RoundShape,
    RunMarks,
    read_runs,
    died_in_profile_window,
    profile_death,
    profile_stall,
    round_boundaries,
    stalled_in_profile_window,
)
from hyperloom.rounds.grid.grid_base import grid_run_dirs, variant_slot
from hyperloom.rounds.grid.grid_base import WARMUP_ROUND_DIR
from hyperloom.rounds.suite.rounds import _next_run_dir
from inference_suite.contracts import FailedStep, ReadyStamp, RunLayout
from inference_suite.profile import inject
from inference_suite.profile.inject import START_PROFILE_PATH, STOP_PROFILE_PATH
from inference_suite.runtime.phases import Phase
from inference_suite.tests import test_config_contract

T0 = 1_000.0
WINDOW = (T0, T0 + 300.0)


def _run_dir(root: Path, variant: str, *, below: str | None = None) -> Path:
    """The next run_dir a round of the grid's first variant, named ``variant``, runs in, as ``run_grid`` and the round
    make it: in the variant's slot, or in the slot's warmup directory ``below`` names."""
    slot = variant_slot(root, variant)
    run_dir = _next_run_dir(slot if below is None else slot / below)
    run_dir.mkdir(parents=True)
    return run_dir


def _read(root: Path, window: tuple[float, float] = WINDOW) -> list[RunMarks]:
    """The runs of the round in ``window``, found below the test's output directory the way the test runner finds them."""
    return read_runs(grid_run_dirs(root), window)


def _write_run(
    directory: Path,
    ready: float,
    boot: float,
    *,
    marks: dict[str, float] | None = None,
    ended: float | None = None,
    log: str | None = None,
) -> None:
    """What a run leaves: the ready stamp, its phase marks and, when it ended, the file's time."""
    layout = RunLayout(directory)
    layout.write_ready_stamp(ReadyStamp(ready, boot))
    if marks is not None or ended is not None:
        phase_marks = [{"phase": phase, "mono": 1.0, "ts": at} for phase, at in (marks or {}).items()]
        kv = layout.kv_metrics
        kv.write_text(json.dumps({"phase_marks": phase_marks, "samples": []}), encoding="utf-8")
        if ended is not None:
            os.utime(kv, (ended, ended))
    if log is not None:
        layout.server_log.write_text(log, encoding="utf-8")


def _phases(boundaries: list[Boundary], window: tuple[float, float] = WINDOW) -> list[tuple[str, float]]:
    """The phases the boundaries make, as a recorder stamps them, ending at the window's end."""
    recorder = PhaseRecorder()
    for boundary in boundaries:
        recorder.begin(boundary.name, at=boundary.at)
    phases = recorder.finish(at=window[1])
    assert sum(p.seconds for p in phases) == pytest.approx(window[1] - window[0]), "the phases tile the window"
    return [(p.name, round(p.seconds, 3)) for p in phases]


def _shape(role: str = ROLE_MEASURE, **overrides: object) -> RoundShape:
    fields: dict[str, object] = {"agentx": False, "reuses_server": False, "failed": False}
    return RoundShape(role, **{**fields, **overrides})


def _run(**fields: object) -> RunMarks:
    return RunMarks(Path("/nowhere"), **{"ready": T0 + 90.0, **fields})


# -- reading the marks --------------------------------------------------------------------------------------------


def test_the_runs_of_a_round_are_read_in_the_order_they_were_ready_from_their_stamps_and_kv_marks(
    tmp_path: Path,
) -> None:
    _write_run(
        _run_dir(tmp_path, "test", below=WARMUP_ROUND_DIR),
        T0 + 90.0,
        82.0,
        marks={"eval": T0 + 120.0},
        ended=T0 + 150.0,
    )
    _write_run(_run_dir(tmp_path, "test"), T0 + 160.0, 0.0, marks={"measured": T0 + 160.0}, ended=T0 + 200.0)

    warmup, measured = _read(tmp_path)

    assert (warmup.ready, warmup.boot_seconds, warmup.eval_at, warmup.ended) == (
        T0 + 90.0,
        82.0,
        T0 + 120.0,
        T0 + 150.0,
    )
    assert (measured.ready, measured.boot_seconds, measured.eval_at, measured.ended) == (
        T0 + 160.0,
        0.0,
        None,
        T0 + 200.0,
    )
    assert warmup.directory == tmp_path / "variant_00_test" / "warmup_round" / "suite_run_0"
    assert measured.directory == tmp_path / "variant_00_test" / "suite_run_0"


def test_a_round_on_disk_as_run_grid_leaves_it_is_split_into_its_phases_not_left_as_one(tmp_path: Path) -> None:
    _write_run(_run_dir(tmp_path, "test", below=WARMUP_ROUND_DIR), T0 + 90.0, 82.0, ended=T0 + 150.0)
    _write_run(_run_dir(tmp_path, "test"), T0 + 160.0, 0.0, marks={"eval": T0 + 250.0}, ended=T0 + 280.0)

    phases = _phases(round_boundaries(WINDOW, _read(tmp_path), _shape()))

    assert [name for name, _ in phases] == [
        "round_setup",
        "server_boot",
        "warmup",
        "round_collect",
        "measured",
        "accuracy_eval",
        "teardown",
    ]


def test_a_run_an_earlier_round_left_in_the_same_slot_is_not_this_rounds(tmp_path: Path) -> None:
    _write_run(_run_dir(tmp_path, "test"), T0 - 400.0, 80.0, ended=T0 - 200.0)
    _write_run(_run_dir(tmp_path, "test"), T0 + 5.0, 0.0, ended=T0 + 100.0)

    (run,) = _read(tmp_path)

    assert run.directory == tmp_path / "variant_00_test" / "suite_run_1"
    assert run.ready == T0 + 5.0


def test_a_stamp_an_earlier_round_left_in_the_directory_is_not_this_rounds(tmp_path: Path) -> None:
    _write_run(_run_dir(tmp_path, "c128"), T0 - 400.0, 80.0, marks={"eval": T0 - 300.0}, ended=T0 - 200.0)

    assert _read(tmp_path) == []


def test_a_mark_or_file_time_from_before_the_round_is_not_this_rounds_either(tmp_path: Path) -> None:
    directory = _run_dir(tmp_path, "c128")
    _write_run(directory, T0 + 5.0, 0.0, marks={"eval": T0 - 50.0, "measured": T0 + 5.0}, ended=T0 - 10.0)

    (run,) = _read(tmp_path)

    assert (run.eval_at, run.client_measured_at, run.ended) == (None, T0 + 5.0, None)


def test_a_run_with_no_kv_file_or_a_broken_one_has_a_stamp_and_no_instants(tmp_path: Path) -> None:
    _write_run(_run_dir(tmp_path, "a"), T0 + 5.0, 0.0)
    broken = _run_dir(tmp_path, "b")
    _write_run(broken, T0 + 6.0, 0.0)
    (broken / "kv_metrics.json").write_text("{not json", encoding="utf-8")
    weird = _run_dir(tmp_path, "c")
    _write_run(weird, T0 + 7.0, 0.0)
    (weird / "kv_metrics.json").write_text(
        json.dumps({"phase_marks": [None, {"phase": "eval", "ts": "x"}, 3]}), encoding="utf-8"
    )

    runs = _read(tmp_path)

    assert [(r.eval_at, r.ended) for r in runs] == [(None, None), (None, None), (None, runs[2].ended)]
    assert runs[2].ended is not None, "a readable file that holds no usable mark still says when it was written"


@pytest.mark.parametrize("stamp", ["10**400", "1e999", "NaN", "-Infinity", "true"], ids=lambda s: s[:9])
def test_a_phase_mark_that_is_no_finite_number_a_float_can_hold_is_no_mark(tmp_path: Path, stamp: str) -> None:
    directory = _run_dir(tmp_path, "a")
    _write_run(directory, T0 + 5.0, 0.0)
    text = '{"phase_marks": [{"phase": "eval", "ts": %s}, {"phase": "measured", "ts": %f}]}' % (stamp, T0 + 7.0)
    (directory / "kv_metrics.json").write_text(text.replace("10**400", "1" + "0" * 400), encoding="utf-8")

    (run,) = _read(tmp_path)

    assert (run.eval_at, run.client_measured_at) == (None, T0 + 7.0), "the mark beside it is still read"


def test_an_output_directory_that_does_not_exist_holds_no_runs(tmp_path: Path) -> None:
    assert _read(tmp_path / "missing") == []


# -- the boundaries of each kind of round -------------------------------------------------------------------------


def test_the_warmup_round_of_a_held_test_boots_warms_up_and_collects_with_the_server_left_up() -> None:
    run = _run(boot_seconds=82.0, ended=T0 + 150.0)
    shape = _shape(ROLE_WARMUP, tail="round_collect")

    boundaries = round_boundaries(WINDOW, [run], shape)

    assert _phases(boundaries) == [
        ("round_setup", 8.0),
        ("server_boot", 82.0),
        ("warmup", 60.0),
        ("round_collect", 150.0),
    ]
    assert [b.name for b in boundaries][0] == "round_setup" and boundaries[0].at == T0


def test_the_evaluation_round_of_a_graded_test_is_the_evaluation_from_the_moment_it_found_its_server_ready() -> None:
    run = _run(ready=T0 + 3.0, eval_at=T0 + 5.0, ended=T0 + 55.0)

    assert _phases(round_boundaries(WINDOW, [run], _shape(ROLE_EVAL, reuses_server=True))) == [
        ("round_setup", 3.0),
        ("accuracy_eval", 52.0),
        ("teardown", 245.0),
    ], "the instant the watchdog saw the evaluation begin splits nothing off a round that runs no bench"


def test_the_measured_round_of_an_explore_found_its_server_ready_and_ends_in_the_teardown() -> None:
    run = _run(ready=T0 + 4.0, ended=T0 + 60.0)

    assert _phases(round_boundaries(WINDOW, [run], _shape())) == [
        ("round_setup", 4.0),
        ("measured", 56.0),
        ("teardown", 240.0),
    ]


def test_a_round_with_a_discarded_warmup_run_ahead_of_its_measured_one_names_each_part() -> None:
    warmup = _run(ready=T0 + 90.0, boot_seconds=80.0, ended=T0 + 130.0)
    measured = _run(ready=T0 + 160.0, ended=T0 + 200.0)

    assert _phases(round_boundaries(WINDOW, [warmup, measured], _shape())) == [
        ("round_setup", 10.0),
        ("server_boot", 80.0),
        ("warmup", 40.0),
        ("round_collect", 30.0),
        ("measured", 40.0),
        ("teardown", 100.0),
    ]


def test_an_evaluation_in_the_measured_run_of_a_test_with_no_warmup_is_split_from_the_bench() -> None:
    run = _run(ready=T0 + 60.0, boot_seconds=50.0, eval_at=T0 + 100.0, ended=T0 + 140.0)

    assert _phases(round_boundaries(WINDOW, [run], _shape())) == [
        ("round_setup", 10.0),
        ("server_boot", 50.0),
        ("measured", 40.0),
        ("accuracy_eval", 40.0),
        ("teardown", 160.0),
    ]


def test_an_agentx_measured_run_is_split_at_the_phases_its_client_began_and_ended() -> None:
    run = _run(
        ready=T0 + 10.0,
        client_warmup_at=T0 + 25.0,
        client_measured_at=T0 + 55.0,
        client_finished_at=T0 + 255.0,
        ended=T0 + 270.0,
    )

    assert _phases(round_boundaries(WINDOW, [run], _shape(agentx=True))) == [
        ("round_setup", 10.0),
        ("client_start", 15.0),
        ("warmup", 30.0),
        ("measured", 200.0),
        ("round_collect", 15.0),
        ("teardown", 30.0),
    ]


def test_an_agentx_run_that_never_saw_its_measured_phase_is_measured_whole() -> None:
    run = _run(ready=T0 + 10.0, client_warmup_at=T0 + 25.0, ended=T0 + 270.0)

    assert _phases(round_boundaries(WINDOW, [run], _shape(agentx=True))) == [
        ("round_setup", 10.0),
        ("measured", 260.0),
        ("teardown", 30.0),
    ]


def test_the_discarded_agentx_warmup_run_is_all_warmup_whatever_its_client_did() -> None:
    discarded = _run(
        ready=T0 + 90.0,
        boot_seconds=80.0,
        client_warmup_at=T0 + 100.0,
        client_measured_at=T0 + 110.0,
        ended=T0 + 140.0,
    )
    measured = _run(ready=T0 + 150.0, client_measured_at=T0 + 160.0, ended=T0 + 290.0)

    names = [name for name, _ in _phases(round_boundaries(WINDOW, [discarded, measured], _shape(agentx=True)))]

    assert names == ["round_setup", "server_boot", "warmup", "round_collect", "client_start", "measured", "teardown"]


def test_a_round_that_only_boots_the_server_counts_what_follows_its_ready_as_warmup() -> None:
    run = _run(ready=T0 + 90.0, boot_seconds=80.0, ended=T0 + 100.0)

    assert _phases(round_boundaries(WINDOW, [run], _shape(ROLE_BOOT, tail="round_collect")))[2:] == [
        ("warmup", 10.0),
        ("round_collect", 200.0),
    ]


def test_a_round_whose_server_never_got_ready_is_all_boot() -> None:
    assert _phases(round_boundaries(WINDOW, [], _shape(failed=True))) == [("server_boot", 300.0)]


@pytest.mark.parametrize(
    "shape",
    [_shape(), _shape(failed=True, reuses_server=True), _shape(ROLE_WARMUP)],
    ids=["succeeded", "failed on a ready server", "graded warmup that succeeded"],
)
def test_a_round_the_marks_cannot_split_is_one_round_and_not_a_guess(shape: RoundShape) -> None:
    assert _phases(round_boundaries(WINDOW, [], shape)) == [("round", 300.0)]


def test_a_mark_outside_the_window_moves_to_its_edge_so_the_phases_still_tile_it() -> None:
    run = _run(ready=T0 + 90.0, boot_seconds=80.0, eval_at=T0 + 900.0, ended=T0 - 50.0)

    phases = _phases(round_boundaries(WINDOW, [run], _shape()))

    assert phases[0] == ("round_setup", 10.0) and sum(seconds for _, seconds in phases) == 300.0


def test_a_booted_run_is_one_boot_phase_whatever_its_log_says(tmp_path: Path) -> None:
    _write_run(_run_dir(tmp_path, "warmup"), T0 + 90.0, 80.0, log="Loading weights took 42.50 seconds\n")
    (run,) = _read(tmp_path)

    phases = _phases(round_boundaries(WINDOW, [run], _shape(ROLE_WARMUP)))

    assert phases[:2] == [("round_setup", 10.0), ("server_boot", 80.0)]


def test_every_phase_a_round_names_is_a_phase_the_contract_accepts() -> None:
    run = _run(boot_seconds=80.0, eval_at=T0 + 150.0, client_measured_at=T0 + 160.0, ended=T0 + 200.0)
    for shape in (_shape(), _shape(ROLE_WARMUP), _shape(ROLE_EVAL), _shape(agentx=True)):
        for boundary in round_boundaries(WINDOW, [run], shape):
            PhaseTiming(boundary.name, 0.0, 0.0)


def test_the_window_marks_read_are_the_ones_the_suite_writes() -> None:
    """The names are literal here (``measure`` may not import the suite's runtime); the suite's ``Phase`` owns them."""
    assert (round_marks._PROFILE_OPEN, round_marks._PROFILE_CLOSE, round_marks._CLIENT_FINISHED) == (
        Phase.PROFILE_OPEN.value,
        Phase.PROFILE_CLOSE.value,
        Phase.FINISHED.value,
    )


def test_the_window_request_read_is_the_one_the_suite_sends() -> None:
    """The path is literal here: ``measure`` may not import the suite's profile package."""
    assert round_marks._STOP_PROFILE == STOP_PROFILE_PATH


def _agentx_round(directory: Path, capture: str) -> Path:
    """An AgentX round whose window opened at 400 and closed at 700, ended 1302 by a 600 s silence, with ``capture`` as
    its ``profile/capture.json``: the marks alone place the silence after the window."""
    marks = {"measured": 100.0, "profile_open": 400.0, "profile_close": 700.0, "finished": 1302.0}
    document = {"phase_marks": [{"phase": phase, "ts": at, "mono": at} for phase, at in marks.items()]}
    (directory / "phase_marks.json").write_text(json.dumps(document), encoding="utf-8")
    config = test_config_contract._config()
    (directory / "config.yaml").write_text(yaml.safe_dump(config.to_document(), sort_keys=False), encoding="utf-8")
    (directory / "profile").mkdir()
    (directory / "profile" / "capture.json").write_text(capture, encoding="utf-8")
    return directory


@pytest.mark.parametrize(
    ("capture", "stalled"),
    [
        (json.dumps({"error": "/stop_profile: <urlopen error timed out>"}), True),
        # The window sends /start_profile whatever the server is doing: unanswered, it places no stall.
        (json.dumps({"error": f"{START_PROFILE_PATH}: timed out"}), False),
        (json.dumps({"error": None}), False),
        (json.dumps({"error": "/stop_profile: HTTP Error 400: Bad Request"}), False),
        (json.dumps({"error": "something else: timed out"}), False),
        ("{not json", False),
        ("[]", False),
    ],
    ids=[
        "stop_unanswered",
        "start_unanswered_is_not_read",
        "both_answered",
        "stop_refused",
        "not_a_window_request",
        "capture_unreadable",
        "capture_off_contract",
    ],
)
def test_a_window_request_the_server_never_answered_places_the_stall_in_the_window(
    tmp_path: Path, capture: str, stalled: bool
) -> None:
    assert stalled_in_profile_window(_agentx_round(tmp_path, capture)) is stalled


def _window_round(directory: Path) -> Path:
    """A round whose server went silent at 411, 11 s into a profile window opened at 400, and was ended 600 s later."""
    marks = {"profile_open": 400.0, "finished": 1011.0, "profile_close": 1011.0}
    document = {"phase_marks": [{"phase": phase, "ts": at, "mono": at} for phase, at in marks.items()]}
    (directory / "phase_marks.json").write_text(json.dumps(document), encoding="utf-8")
    config = test_config_contract._config()
    (directory / "config.yaml").write_text(yaml.safe_dump(config.to_document(), sort_keys=False), encoding="utf-8")
    return directory


@pytest.mark.parametrize(
    ("step", "log", "stall"),
    [
        (FailedStep.SERVER_STALLED, "INFO serving\nhandler still waiting\n\n", "handler still waiting"),
        (FailedStep.SERVER_STALLED, None, ""),
        (FailedStep.SERVER_DIED, "INFO serving\nhandler still waiting\n", None),
    ],
    ids=["stalled_quotes_its_log", "stalled_without_a_log", "died_is_no_stall"],
)
def test_a_profile_stall_is_a_stalled_round_in_its_window_and_names_its_server_logs_last_line(
    tmp_path: Path, step: FailedStep, log: str | None, stall: str | None
) -> None:
    directory = _window_round(tmp_path)
    if log is not None:
        (directory / "server.log").write_text(log, encoding="utf-8")

    assert profile_stall(directory, step) == stall


#: An AgentX round whose window ran its whole duration, 400 to 700, and whose client the round found gone when the
#: closing request returned, ten minutes later.
_CLOSED_UNDER_THE_CLIENT = {"measured": 100.0, "profile_open": 400.0, "profile_close": 700.0, "finished": 1300.5}
#: One whose client exited at 900 with the window open: the round closed the window at its next poll.
_CLOSED_BY_THE_CLIENTS_END = {"measured": 100.0, "profile_open": 400.0, "finished": 900.0, "profile_close": 900.3}
_TIMED_OUT_STOP = "/stop_profile: timed out"
_REFUSED_STOP = "/stop_profile: <urlopen error [Errno 111] Connection refused>"


@pytest.mark.parametrize(
    ("marks", "error", "stall"),
    [
        (_CLOSED_UNDER_THE_CLIENT, _TIMED_OUT_STOP, _TIMED_OUT_STOP),
        (
            _CLOSED_UNDER_THE_CLIENT,
            "/stop_profile: <urlopen error timed out>",
            "/stop_profile: <urlopen error timed out>",
        ),
        # The client had ended before the request was sent: whatever ended it may have hung the server too.
        (_CLOSED_BY_THE_CLIENTS_END, _TIMED_OUT_STOP, None),
        ({**_CLOSED_UNDER_THE_CLIENT, "profile_close": 1300.5}, _TIMED_OUT_STOP, None),
        # The server answered again and the replay ran on: what failed the client half an hour later is not known.
        ({**_CLOSED_UNDER_THE_CLIENT, "finished": 3000.0}, _TIMED_OUT_STOP, None),
        ({**_CLOSED_UNDER_THE_CLIENT, "finished": 1360.0}, _TIMED_OUT_STOP, _TIMED_OUT_STOP),
        ({**_CLOSED_UNDER_THE_CLIENT, "finished": 1360.5}, _TIMED_OUT_STOP, None),
        # A refused connection returned at once: the server was gone, not busy with its trace.
        (_CLOSED_UNDER_THE_CLIENT, _REFUSED_STOP, None),
        (_CLOSED_UNDER_THE_CLIENT, "/stop_profile: Remote end closed connection without response", None),
        (_CLOSED_UNDER_THE_CLIENT, "/stop_profile: HTTP Error 400: Bad Request", None),
        (_CLOSED_UNDER_THE_CLIENT, f"{START_PROFILE_PATH}: timed out", None),
        (_CLOSED_UNDER_THE_CLIENT, None, None),
        ({"measured": 100.0, "profile_open": 400.0, "profile_close": 700.0}, _TIMED_OUT_STOP, None),
        ({"measured": 100.0, "profile_open": 400.0, "finished": 1300.5}, _TIMED_OUT_STOP, None),
    ],
    ids=[
        "stop_timed_out_under_the_client",
        "stop_timed_out_connecting",
        "stop_sent_after_the_client_ended",
        "window_closed_as_the_client_ended",
        "client_failed_long_after_the_stop_s_wait",
        "client_failed_a_minute_after_the_stop_s_wait",
        "client_failed_more_than_a_minute_after_the_stop_s_wait",
        "stop_refused_by_a_dead_server",
        "stop_dropped_by_a_dying_server",
        "stop_answered_with_a_status",
        "start_unanswered_is_not_read",
        "stop_answered",
        "no_finished_mark",
        "no_close_mark",
    ],
)
def test_a_client_that_failed_after_a_stop_that_timed_out_under_it_is_a_profile_stall_naming_that_request(
    tmp_path: Path, marks: dict[str, float], error: str | None, stall: str | None
) -> None:
    directory = _marked_round(tmp_path, marks, {"error": error})
    (directory / "server.log").write_text("INFO serving\nINFO shutting down\n", encoding="utf-8")

    assert profile_stall(directory, FailedStep.CLIENT_FAILED) == stall


def test_the_wait_a_stop_is_expected_to_have_had_is_the_one_the_suite_gives_a_control_request() -> None:
    assert round_marks._STOP_WAIT_SECONDS == inject.PROFILE_STOP_TIMEOUT_SEC


def test_the_timeout_read_is_what_the_suites_request_raises_on_a_server_that_does_not_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The words are literal here; Python writes them, and a refused connection reads otherwise."""
    monkeypatch.setattr(inject, "_CONTROL_TIMEOUT_SEC", 0.2)
    errors = []
    with socket.socket() as silent, socket.socket() as deaf:
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        deaf.bind(("127.0.0.1", 0))  # bound and not listening: it refuses, and nobody else can take the port
        for port in (silent.getsockname()[1], deaf.getsockname()[1]):
            with pytest.raises(inject.SERVER_REQUEST_ERRORS) as raised:
                inject.server_request(f"http://127.0.0.1:{port}{STOP_PROFILE_PATH}", {})
            errors.append(f"{STOP_PROFILE_PATH}: {raised.value}")
    rounds = [tmp_path / "silent", tmp_path / "deaf"]
    for directory, error in zip(rounds, errors, strict=True):
        directory.mkdir()
        _marked_round(directory, _CLOSED_UNDER_THE_CLIENT, {"error": error})

    stalls = [profile_stall(directory, FailedStep.CLIENT_FAILED) for directory in rounds]

    assert stalls == [errors[0], None], errors


@pytest.mark.parametrize(
    "broken",
    [{"phase_marks.json": "{not json"}, {"config.yaml": "deadlines: ["}, {"config.yaml": "deadlines: {}\n"}],
    ids=["marks_unreadable", "config_unreadable", "config_off_contract"],
)
def test_a_round_whose_marks_or_config_cannot_be_read_is_not_known_to_have_stalled_in_its_window(
    tmp_path: Path, broken: dict[str, str]
) -> None:
    assert stalled_in_profile_window(_window_round(tmp_path)), (
        "the case is a stall inside the window until a file is broken"
    )

    for name, text in broken.items():
        (tmp_path / name).write_text(text, encoding="utf-8")

    assert not stalled_in_profile_window(tmp_path)


def _marked_round(directory: Path, marks: dict[str, float], capture: dict[str, object] | None = None) -> Path:
    document = {"phase_marks": [{"phase": phase, "ts": at, "mono": at} for phase, at in marks.items()]}
    (directory / "phase_marks.json").write_text(json.dumps(document), encoding="utf-8")
    if capture is not None:
        (directory / "profile").mkdir()
        (directory / "profile" / "capture.json").write_text(json.dumps(capture), encoding="utf-8")
    return directory


def _agentx_capture(error: str | None) -> dict[str, object]:
    """An AgentX window's ``profile/capture.json``: closed 400 s into the profiling phase, with ``error``."""
    return {"profiling_start_unix": 1_000.0, "window_close_unix": 1_400.3, "error": error}


#: An AgentX round whose replay ended at 500 (``finished`` is back-dated to the replay's end), which closed the window
#: at its next poll.
_REPLAY_ENDED = {"measured": 100.0, "profile_open": 400.0, "finished": 500.0, "profile_close": 500.3}
_STOP_UNANSWERED = "/stop_profile: <urlopen error [Errno 111] Connection refused>"


@pytest.mark.parametrize(
    ("marks", "capture", "died"),
    [
        # The AgentX window open when the round ended: closed at the same instant as the death ended it, and its
        # /stop_profile went to a dead server.
        ({"measured": 100.0, "profile_open": 400.0, "finished": 411.0, "profile_close": 411.0}, None, True),
        (
            {"measured": 100.0, "profile_open": 400.0, "finished": 411.0, "profile_close": 411.0},
            _agentx_capture(_STOP_UNANSWERED),
            True,
        ),
        # The replay's end closed the window, the server answered its /stop_profile, and died after that.
        (_REPLAY_ENDED, _agentx_capture(None), False),
        (_REPLAY_ENDED, _agentx_capture("/stop_profile: HTTP Error 400: Bad Request"), False),
        # The replay's end closed the window and the server never answered its /stop_profile: it died in the window.
        (_REPLAY_ENDED, _agentx_capture(_STOP_UNANSWERED), True),
        # No capture to read the answer from: the marks decide.
        (_REPLAY_ENDED, None, True),
        # A fixed load's window closes after the finished mark and does not read the /stop_profile answer.
        ({"profile_open": 400.0, "finished": 411.0, "profile_close": 411.5}, None, True),
        (
            {"profile_open": 400.0, "finished": 411.0, "profile_close": 411.5},
            {**_agentx_capture(None), "profiling_start_unix": None},
            True,
        ),
        ({"profile_open": 400.0, "finished": 411.0}, None, True),
        # The server died before the window opened: no open mark (or one after the end, which the clock never writes).
        ({"measured": 100.0, "finished": 350.0}, None, False),
        ({"profile_open": 400.0, "finished": 350.0}, None, False),
        # The window ran its whole duration and closed; the server died after that.
        ({"measured": 100.0, "profile_open": 400.0, "profile_close": 700.0, "finished": 900.0}, None, False),
        ({"profile_open": 400.0}, None, False),
    ],
    ids=[
        "agentx_window_open_at_death",
        "agentx_window_open_at_death_stop_unanswered",
        "replay_end_closed_the_window_stop_answered_died_later",
        "replay_end_closed_the_window_stop_refused_died_later",
        "replay_end_closed_the_window_stop_unanswered",
        "replay_end_closed_the_window_no_capture",
        "fixed_window_open_at_death",
        "fixed_window_answer_is_not_read",
        "never_closed",
        "died_before_the_window",
        "open_after_the_end",
        "died_after_the_window_ran_its_duration",
        "no_finished_mark",
    ],
)
def test_a_death_is_in_the_profile_window_when_the_window_was_open_when_the_round_ended(
    tmp_path: Path, marks: dict[str, float], capture: dict[str, object] | None, died: bool
) -> None:
    assert died_in_profile_window(_marked_round(tmp_path, marks, capture)) is died


def test_a_round_whose_marks_cannot_be_read_is_not_known_to_have_died_in_its_window(tmp_path: Path) -> None:
    directory = _marked_round(tmp_path, {"profile_open": 400.0, "finished": 411.0, "profile_close": 411.0})
    assert died_in_profile_window(directory), "the case is a death inside the window until its marks are broken"

    (directory / "phase_marks.json").write_text("{not json", encoding="utf-8")

    assert not died_in_profile_window(directory)


@pytest.mark.parametrize(
    ("step", "death"),
    [(FailedStep.SERVER_DIED, True), (FailedStep.SERVER_STALLED, False), (FailedStep.CLIENT_FAILED, False)],
    ids=["died", "stalled_is_no_death", "client_failed_is_no_death"],
)
def test_a_profile_death_is_a_died_round_in_its_window(tmp_path: Path, step: FailedStep, death: bool) -> None:
    directory = _marked_round(tmp_path, {"profile_open": 400.0, "finished": 411.0, "profile_close": 411.0})

    assert profile_death(directory, step) is death
