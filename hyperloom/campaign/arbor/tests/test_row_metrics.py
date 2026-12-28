# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a session booked, as metrics (arbor/records/row_metrics.py): read from the saved state, each row once."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arbor import component, interface, metrics
from arbor.records import row_metrics


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(metrics, "_FAILED", {"count": 0, "said": False})


def _row(iteration: int, decision: str, ts: float, **more) -> dict:
    return {"iteration": iteration, "decision": decision, "ts": ts, "scale": 1.0, **more}


def _session(path: Path, lessons: list[dict], **state) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "session.json").write_text(
        json.dumps(
            {
                "metric_name": "tok_s",
                "metric_unit": "tok/s",
                "metric_direction": "max",
                "baseline": 100.0,
                "best_metric": 100.0,
                "iteration": lessons[-1]["iteration"] if lessons else 0,
                **state,
                "lessons": lessons,
            }
        )
    )
    return path


def _values(session: Path, name: str) -> list:
    return [(r["value"], r["labels"]) for r in metrics.read(session, name)]


def test_each_verdict_row_is_emitted_once_from_the_saved_state(tmp_path):
    lessons = [
        _row(1, "BASELINE", 1.0, metric=100.0),
        _row(
            1,
            "PROBE",
            2.0,
            verdict="KEEP",
            cause="learned",
            by="nobody",
            metric=0.0,
            wall_s=50.5,
            chapter="map.measure",
        ),
        _row(2, "KEEP", 3.0, cause="judged", by="nobody", metric=104.0, wall_s=900.0),
        _row(3, "REVERT", 4.0, cause="under_bar", by="nobody", metric=99.0, wall_s=800.0),
        _row(3, "NOTE", 4.5, change="a note is no verdict"),
        _row(4, "INVALID", 5.0, cause="server_lost", by="harness", metric=None, wall_s=120.0),
    ]
    session = _session(tmp_path / "s", lessons, best_metric=104.0)

    assert row_metrics.emit_rows(session) > 0
    assert all(interface.check_record("metric", rec) == [] for rec in metrics.read(session))
    assert _values(session, "campaign.verdict") == [
        ("PROBE", {"iteration": 1, "chapter": "map.measure"}),
        ("KEEP", {"iteration": 2}),
        ("REVERT", {"iteration": 3}),
        ("NOT_MEASURED", {"iteration": 4}),
    ], "a row that is no verdict is passed over"
    assert [v for v, _ in _values(session, "campaign.cause")] == ["learned", "judged", "under_bar", "server_lost"]
    assert [v for v, _ in _values(session, "campaign.by")] == ["nobody", "nobody", "nobody", "harness"]
    assert _values(session, "campaign.metric") == [(104.0, {"iteration": 2}), (99.0, {"iteration": 3})], (
        "a reading that is 0 is none: a PROBE that did not serve, an unmeasured iteration"
    )
    assert [r["unit"] for r in metrics.read(session, "campaign.metric")] == ["tok/s", "tok/s"]
    assert [v for v, _ in _values(session, "campaign.gain_baseline_pct")] == [4.0, -1.0]
    assert [v for v, _ in _values(session, "time.iteration.wall_s")] == [50.5, 900.0, 800.0, 120.0]

    written = len(metrics.read(session))
    assert row_metrics.emit_rows(session) == 0 and len(metrics.read(session)) == written, "called again: nothing"
    lessons.append(_row(5, "KEEP", 6.0, cause="judged", by="nobody", metric=110.0, wall_s=700.0))
    _session(session, lessons, best_metric=110.0)
    assert row_metrics.emit_rows(session) > 0
    assert [v for v, _ in _values(session, "campaign.verdict")][-1] == "KEEP"
    assert len(_values(session, "campaign.verdict")) == 5, "only the new row is added"


def test_the_campaign_s_own_numbers_are_written_when_they_change(tmp_path, monkeypatch):
    counts = {"open": 5, "pending": 0, "closed": 1, "exhausted": False, "round": 1, "phase": "work"}
    monkeypatch.setattr(component, "map_counts", lambda session: dict(counts))
    lessons = [_row(1, "KEEP", 1.0, metric=104.0)]
    session = _session(tmp_path / "s", lessons, best_metric=104.0)
    row_metrics.emit_rows(session)

    assert _values(session, "campaign.objective") == [("tok_s", {})]
    assert _values(session, "campaign.baseline") == [(100.0, {})]
    assert _values(session, "campaign.best") == [(104.0, {})]
    assert _values(session, "campaign.compounded_gain_pct") == [(4.0, {"iteration": 1})]
    assert _values(session, "map.directions.open_count") == [(5, {"round": 1})]
    assert _values(session, "map.directions.closed_count") == [(1, {"round": 1})]

    row_metrics.emit_rows(session)  # nothing changed: nothing more
    assert len(_values(session, "campaign.best")) == 1 and len(_values(session, "map.directions.open_count")) == 1
    counts.update(open=4, closed=2)
    lessons.append(_row(2, "KEEP", 2.0, metric=110.0))
    _session(session, lessons, best_metric=110.0)
    row_metrics.emit_rows(session)
    assert [v for v, _ in _values(session, "campaign.best")] == [104.0, 110.0]
    assert _values(session, "campaign.compounded_gain_pct")[-1] == (10.0, {"iteration": 2})
    assert [v for v, _ in _values(session, "map.directions.open_count")] == [5, 4]
    assert len(_values(session, "campaign.baseline")) == 1, "a scalar that did not change is not written again"


def test_a_gain_goes_through_the_row_s_scale_and_a_min_objective_turns_its_sign(tmp_path):
    measured = _row(0, "BASELINE", 0.5, metric=100.0)  # the root's reading: the baseline these are set against
    rebased = _session(tmp_path / "rebased", [measured, _row(7, "KEEP", 1.0, metric=50.0, scale=2.2)], best_metric=50.0)
    row_metrics.emit_rows(rebased)
    assert _values(rebased, "campaign.metric") == [(50.0, {"iteration": 7})], "the reading as booked, on its node"
    assert _values(rebased, "campaign.gain_baseline_pct") == [(10.0, {"iteration": 7})], (
        "50 on a node whose numbers are 2.2 times smaller is 110 on the baseline's scale"
    )

    lower = _session(
        tmp_path / "min",
        [measured, _row(1, "KEEP", 1.0, metric=90.0), _row(2, "REVERT", 2.0, metric=120.0)],
        metric_direction="min",
        best_metric=90.0,
    )
    row_metrics.emit_rows(lower)
    assert [v for v, _ in _values(lower, "campaign.gain_baseline_pct")] == [10.0, -20.0], "better is positive"
    assert _values(lower, "campaign.compounded_gain_pct") == [(10.0, {"iteration": 2})]

    none = _session(tmp_path / "none", [_row(1, "REVERT", 1.0, metric=90.0)], baseline=None, best_metric=None)
    row_metrics.emit_rows(none)
    assert _values(none, "campaign.metric") and not _values(none, "campaign.gain_baseline_pct")
    assert not _values(none, "campaign.baseline") and not _values(none, "campaign.best")


def test_a_dealt_worker_s_session_emits_its_own_rows_and_not_the_campaign_s(tmp_path, monkeypatch):
    monkeypatch.setattr(
        component, "map_counts", lambda session: {"open": 3, "pending": 0, "closed": 0, "exhausted": False, "round": 1}
    )
    master = _session(tmp_path / "campaign", [_row(1, "KEEP", 1.0, metric=104.0)], best_metric=104.0)
    worker = _session(
        master / "workers" / "r1-o2" / "session",
        [_row(1, "REVERT", 1.0, metric=99.0, wall_s=10.0), _row(2, "KEEP", 2.0, metric=106.0)],
        best_metric=106.0,
    )
    assert row_metrics.order_of(worker) == "r1-o2" and row_metrics.order_of(master) is None

    row_metrics.emit_rows(worker)
    row_metrics.emit_rows(master)
    assert _values(worker, "campaign.verdict") == [
        ("REVERT", {"iteration": 1, "order": "r1-o2"}),
        ("KEEP", {"iteration": 2, "order": "r1-o2"}),
    ]
    for name in (
        "campaign.best",
        "campaign.baseline",
        "campaign.objective",
        "campaign.compounded_gain_pct",
        "map.directions.open_count",
    ):
        assert not _values(worker, name), f"{name} is the campaign's session's alone"
        assert _values(master, name), name
    assert _values(master, "campaign.verdict") == [("KEEP", {"iteration": 1})]


def test_a_row_s_gain_is_against_the_baseline_in_force_when_it_was_booked(tmp_path):
    """A row emitted late (a first call on an older session, a catch-up at the exit record) was set against the
    state's baseline of that moment: a row from before a confirmed round end, against the baseline from after it."""
    confirmed = {
        "iteration": 2,
        "decision": "ROUND_AB",
        "verdict": "confirmed",
        "base_mean": 200.0,
        "baseline_before": 100.0,
        "metric": 220.0,
        "scale": 1.0,
        "ts": 4.0,
    }
    reading = {
        "iteration": 3,
        "decision": "ROUND_AB",
        "verdict": "reading",
        "base_mean": 999.0,
        "metric": 231.0,
        "scale": 1.0,
        "ts": 6.0,
    }  # a reading moves the bar, not the baseline
    lessons = [
        _row(0, "BASELINE", 1.0, metric=100.0),
        _row(1, "KEEP", 2.0, metric=110.0),
        _row(2, "PROBE", 3.0, metric=101.0),  # a LEARN that served: its reading counts
        _row(2, "PROBE", 3.5, metric=0.0),  # one that did not serve: none
        confirmed,
        _row(3, "KEEP", 5.0, metric=230.0),
        reading,
        _row(4, "REVERT", 7.0, metric=190.0),
    ]
    late = _session(tmp_path / "late", lessons, baseline=200.0, best_metric=231.0)
    row_metrics.emit_rows(late)  # every row at once, after the round end
    assert [v for v, _ in _values(late, "campaign.metric")] == [110.0, 101.0, 230.0, 190.0]
    assert [v for v, _ in _values(late, "campaign.gain_baseline_pct")] == [10.0, 1.0, 15.0, -5.0]

    in_time = tmp_path / "in-time"  # the same rows, emitted as they were booked
    for upto, baseline in ((2, 100.0), (4, 100.0), (5, 200.0), (8, 200.0)):
        _session(in_time, lessons[:upto], baseline=baseline, best_metric=lessons[upto - 1]["metric"])
        row_metrics.emit_rows(in_time)
    assert _values(in_time, "campaign.gain_baseline_pct") == _values(late, "campaign.gain_baseline_pct")
    assert [v for v, _ in _values(in_time, "campaign.baseline")] == [100.0, 200.0], "it changes at the round end"

    first_keep = _session(
        tmp_path / "first",
        [_row(1, "KEEP", 1.0, metric=50.0), _row(2, "KEEP", 2.0, metric=55.0)],
        baseline=50.0,
        best_metric=55.0,
    )  # no baseline row: the first KEEP set it
    row_metrics.emit_rows(first_keep)
    assert [v for v, _ in _values(first_keep, "campaign.gain_baseline_pct")] == [0.0, 10.0]


def test_the_metrics_file_and_its_mark_travel_together_through_a_checkpoint():
    from arbor import checkpoints

    assert metrics.FILE in checkpoints.LOGS, "a fork cuts the metrics file back to its checkpoint, as the journal"
    assert row_metrics.MARK in checkpoints.STATE_FILES, "and gets the mark of that moment: no row twice, none lost"
    assert row_metrics.LOCK in checkpoints.TRANSIENT


def test_it_never_raises_and_a_session_without_a_state_emits_nothing(tmp_path, monkeypatch):
    assert row_metrics.emit_rows(tmp_path / "no-such-session") == 0
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "session.json").write_text("{ not json")
    assert row_metrics.emit_rows(broken) == 0 and not (broken / metrics.FILE).exists()

    session = _session(tmp_path / "s", [_row(1, "KEEP", 1.0, metric=104.0)])
    monkeypatch.setattr(component, "map_counts", lambda session: (_ for _ in ()).throw(RuntimeError("no map")))
    assert row_metrics.emit_rows(session) == 0, "what cannot be read is not guessed"
    monkeypatch.setattr(component, "map_counts", lambda session: None)
    assert row_metrics.emit_rows(session) > 0


def test_the_map_s_counts_are_read_from_a_real_map(tmp_path):
    """No stand-in for ``component.map_counts``: the tests above gave it a count named ``exhausted``, which the real
    one says as a yes or no, and a metric registered for it was never written on a real campaign."""
    from arbor import directions

    session = _session(tmp_path / "s", [_row(1, "KEEP", 1.0, metric=104.0)], best_metric=104.0)
    doc = {
        "version": 2,
        "map_round": 1,
        "phase": "active",
        "pending": None,
        "directions": [
            {"id": f"d{i}", "kind": "increment", "title": f"direction {i}", "rank": i, "status": status}
            for i, status in enumerate([directions.OPEN, directions.OPEN, sorted(directions.CLOSED)[0]], 1)
        ],
    }
    (session / "directions.json").write_text(json.dumps(doc))
    counts = component.map_counts(session)
    assert counts and (counts["open"], counts["pending"], counts["closed"], counts["exhausted"]) == (2, 0, 1, False)

    row_metrics.emit_rows(session)
    assert _values(session, "map.directions.open_count") == [(2, {"round": 1})]
    assert _values(session, "map.directions.pending_count") == [(0, {"round": 1})]
    assert _values(session, "map.directions.closed_count") == [(1, {"round": 1})]
    written = {rec["name"] for rec in metrics.read(session)}
    assert {n for n in metrics.REGISTRY if n.startswith("map.")} <= written, "every map metric registered is written"


def test_every_metric_the_emitter_writes_is_registered_with_its_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(
        component, "map_counts", lambda session: {"open": 1, "pending": 2, "closed": 3, "exhausted": True, "round": 2}
    )
    lessons = [_row(1, "KEEP", 1.0, cause="judged", by="nobody", metric=104.0, wall_s=1.0, chapter="iterate")]
    state = json.loads(_session(tmp_path / "s", lessons, best_metric=104.0).joinpath("session.json").read_text())
    mark: dict = {}
    records, _keys = row_metrics.rows(state, mark, "r1-o1")
    records += row_metrics.campaign(tmp_path / "s", state, mark)
    names = {rec[0] for rec in records}
    assert names == {n for n in metrics.REGISTRY if not n.startswith("agent.")}, "one test covers every name"
    for rec in records:
        assert metrics.problems(rec[0], rec[1], {k: v for k, v in rec[2].items() if v is not None}) == [], rec[0]


def test_a_retraction_is_a_keep_with_a_cause_of_its_own(tmp_path):
    """The row that takes a KEEP back is a KEEP too (arbor/state.py ``record_retraction``): written as it was, a
    reader that counted KEEPs counted the retracted one and its retraction, with nothing to tell them apart."""
    lessons = [
        _row(0, "BASELINE", 1.0, metric=100.0),
        _row(1, "KEEP", 2.0, cause="judged", by="nobody", metric=110.0),
        _row(2, "KEEP", 3.0, retracts={"iteration": 1, "keep": 1, "finding": "f-1"}),
    ]
    session = _session(tmp_path / "s", lessons, best_metric=100.0)
    row_metrics.emit_rows(session)

    assert [v for v, _ in _values(session, "campaign.verdict")] == ["KEEP", "KEEP"]
    assert [(v, labels["iteration"]) for v, labels in _values(session, "campaign.cause")] == [
        ("judged", 1),
        (row_metrics.RETRACTION, 2),
    ]
    assert [v for v, _ in _values(session, "campaign.metric")] == [110.0], "a retraction claims no reading"
    assert metrics.problems("campaign.cause", row_metrics.RETRACTION, {"iteration": 2}) == []

    # A retraction row that carries a cause of its own is still told apart: one cause record, the retraction's.
    lessons[2]["cause"] = "judged"
    again = _session(tmp_path / "again", lessons, best_metric=100.0)
    row_metrics.emit_rows(again)
    assert [(v, labels["iteration"]) for v, labels in _values(again, "campaign.cause")] == [
        ("judged", 1),
        (row_metrics.RETRACTION, 2),
    ]


def test_two_rows_with_one_key_are_one_row_however_they_are_seen(tmp_path):
    twin = _row(1, "REVERT", 2.0, metric=90.0)
    at_once = _session(tmp_path / "at-once", [dict(twin), dict(twin)])
    row_metrics.emit_rows(at_once)
    assert len(_values(at_once, "campaign.verdict")) == 1, "seen in one call"

    in_turn = _session(tmp_path / "in-turn", [dict(twin)])
    row_metrics.emit_rows(in_turn)
    _session(in_turn, [dict(twin), dict(twin)])
    row_metrics.emit_rows(in_turn)
    assert len(_values(in_turn, "campaign.verdict")) == 1, "and across two"


def test_the_exit_record_writes_a_row_that_no_pass_wrote(tmp_path):
    """The catch-all (arbor/component.py ``exit_record``): a row a command booked on a path that did not write it is
    written at the command's end. With the call gone, no test failed."""
    session = _session(tmp_path / "s", [_row(1, "KEEP", 1.0, metric=104.0)], best_metric=104.0)
    assert _values(session, "campaign.verdict") == []

    component.exit_record(session, "done", component.Ended(hosted=False))
    assert [(v, labels["iteration"]) for v, labels in _values(session, "campaign.verdict")] == [("KEEP", 1)]


def test_a_gain_is_a_percentage_that_can_be_negative_or_pass_a_hundred(tmp_path):
    """The unit's words in the contract (``pct``): a relative change is no share of 0 to 100."""
    from arbor import interface

    lessons = [
        _row(0, "BASELINE", 1.0, metric=100.0),
        _row(1, "REVERT", 2.0, metric=90.0),
        _row(2, "KEEP", 3.0, metric=250.0),
    ]
    session = _session(tmp_path / "s", lessons, best_metric=250.0)
    row_metrics.emit_rows(session)
    assert [v for v, _ in _values(session, "campaign.gain_baseline_pct")] == [-10.0, 150.0]
    said = interface.contract()["metrics"]["units"]["pct"]
    assert "relative change" in said and "negative" in said and "above 100" in said
    for name in ("campaign.gain_baseline_pct", "campaign.compounded_gain_pct"):
        assert "a relative change" in metrics.REGISTRY[name].meaning, name
    # Every metric of the unit says which it is, so one added later cannot leave it unsaid.
    for m in metrics.REGISTRY.values():
        if m.unit == "pct":
            assert "share" in m.meaning or "relative change" in m.meaning, f"{m.name}: a share, or a relative change?"


def test_a_session_with_no_baseline_row_gives_each_row_the_same_gain_whenever_it_is_emitted(tmp_path):
    """Where the root is not measured, the first KEEP's reading is the baseline (arbor/state.py). Emitted late, a
    row was set against the state's baseline of that moment, which a later round end had moved: -77.5 % where the
    row, emitted in time, said nothing, and -75 % where it said 0."""
    rows = [
        _row(1, "REVERT", 1.0, metric=45.0),
        _row(2, "KEEP", 2.0, metric=50.0),
        _row(3, "KEEP", 3.0, metric=55.0),
        _row(4, "ROUND_AB", 4.0, verdict="confirmed", base_mean=200.0),
        _row(5, "KEEP", 5.0, metric=230.0),
    ]

    def gains(session):
        return {labels["iteration"]: v for v, labels in _values(session, "campaign.gain_baseline_pct")}

    in_time = tmp_path / "in-time"  # emitted as each row is booked, the state as it was then
    for upto, baseline in ((1, None), (2, 50.0), (3, 50.0), (4, 200.0), (5, 200.0)):
        _session(in_time, rows[:upto], baseline=baseline)
        row_metrics.emit_rows(in_time)
    at_once = _session(tmp_path / "at-once", rows, baseline=200.0)  # a first call on the finished session
    row_metrics.emit_rows(at_once)

    assert gains(in_time) == gains(at_once) == {2: 0.0, 3: 10.0, 5: 15.0}


def test_rows_that_cannot_be_written_as_metrics_are_said_once_in_a_raw_line_and_never_raise(
    tmp_path, monkeypatch, capfd
):
    """An exit record ends with this call, and SIGTERM's handler writes one: what fails here is said with no logger
    and no print, as one unbuffered line on standard error that says where the error came from, once in a
    process."""

    def gone(*_args, **_kwargs):
        raise RuntimeError("cannot be read")

    monkeypatch.setattr(row_metrics, "_FAILED", {"said": False})
    monkeypatch.setattr(row_metrics, "rows", gone)
    session = _session(tmp_path / "s", [_row(1, "BASELINE", 1.0, metric=100.0)])

    assert row_metrics.emit_rows(session) == 0 and row_metrics.emit_rows(session) == 0

    out, err = capfd.readouterr()
    said = [line for line in err.splitlines() if "rows could not be written as metrics" in line]
    assert out == "" and len(said) == 1, (out, err)
    assert said[0].startswith("[arbor] metrics: a session's rows could not be written as metrics")
    assert " (at " in said[0] and "test_row_metrics.py:" in said[0]
