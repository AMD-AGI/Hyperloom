# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A series: one launch read at several concurrencies on one server."""

from __future__ import annotations

import json
import os
import subprocess

import pytest

from frontdoor_run import argv as _argv
from hyperloom.frontdoor import api, bench, reading


def _git(tree, *args):
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def session_dir(tmp_path, served, environ):
    """The session of a campaign that kept a source commit, with the suite's tools staged."""
    run = api.campaign(_argv(served, "--conc", "8"))
    assert run.finished
    (served / "__init__.py").write_text("# the framework, changed\n")
    _git(served, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "iter-1: a change")
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")
    return run.session_dir


GONE = "the server is gone"


@pytest.fixture
def rounds(served, monkeypatch):
    """Stands in for the suite: a round records its concurrency, its lifecycle and the tree it ran on, and measures
    unless its concurrency is in ``fails``; a stop of a held server is recorded with the tree it found. With
    ``GONE`` in ``fails``, the next round that is to find a server finds none, as the suite reports it."""
    seen, stops, fails = [], [], set()

    def run_round(config, run_dir, log, environ):
        document = json.loads(config.read_text())
        conc = document["fixed"]["concurrency"]
        mode = document["lifecycle"]["mode"]
        seen.append((conc, mode, document["lifecycle"]["pid_dir"], _git(served, "rev-parse", "HEAD")))
        if conc in fails:
            return 1
        run_dir.mkdir()
        if mode == "reuse" and GONE in fails:
            fails.discard(GONE)
            report = {"run_status": "failed", "failed_step": "reuse_not_owned", "failure_detail": "no such pid"}
            (run_dir / "report.json").write_text(json.dumps(report))
            return 1
        report = {
            "run_status": "completed",
            "fixed": {
                "output_throughput": 100.0 * conc,
                "tpot_p90_ms": 10.0,
                "completed_requests": 10,
                "requested_requests": 10,
            },
        }
        (run_dir / "report.json").write_text(json.dumps(report))
        return 0

    monkeypatch.setattr(bench, "run_round", run_round)
    monkeypatch.setattr(
        reading, "stop_held", lambda pid_dir, environ: stops.append((str(pid_dir), _git(served, "rev-parse", "HEAD")))
    )
    return seen, stops, fails


def test_a_series_boots_one_server_reads_every_concurrency_on_it_and_stops_it(session_dir, served, rounds):
    seen, stops, _ = rounds
    head, first = _git(served, "rev-parse", "HEAD"), _git(served, "rev-list", "--max-parents=0", "HEAD")
    got = api.readings(session_dir, launch="start", concs=[8, 2, 32])
    assert [g.measured for g in got] == [True] * 3 and [g.of["conc"] for g in got] == [8, 2, 32]
    assert [g.output_throughput for g in got] == [800.0, 200.0, 3200.0]
    assert [(conc, mode) for conc, mode, _, _ in seen] == [(8, "boot"), (2, "reuse"), (32, "reuse")]
    pid_dirs = {pid_dir for _, _, pid_dir, _ in seen}
    assert len(pid_dirs) == 1 and next(iter(pid_dirs)).startswith(str(session_dir / "readings"))
    # the start launch is read on the tree the session began on, for the whole series; the tree is put back after
    assert {tree for _, _, _, tree in seen} == {first} and _git(served, "rev-parse", "HEAD") == head
    # stopped once, at the end, while the series' tree was still checked out
    assert stops == [(next(iter(pid_dirs)), first)]
    assert all((g.run_dir / "bench.json").is_file() for g in got) and len({g.run_dir for g in got}) == 3


def test_a_round_that_does_not_measure_ends_the_server_and_the_next_round_boots_one(session_dir, rounds):
    seen, stops, fails = rounds
    fails.add(2)
    got = api.readings(session_dir, concs=[8, 2, 32, 64])
    assert [g.measured for g in got] == [True, False, True, True]
    assert [mode for _, mode, _, _ in seen] == ["boot", "reuse", "boot", "reuse"] and len(stops) == 2


def test_a_point_the_source_launches_another_way_boots_a_server_of_its_own(session_dir, rounds):
    seen, stops, _ = rounds
    path = session_dir / "base_launch.json"
    base = json.loads(path.read_text())
    base["point"] = {**(base.get("point") or {}), "source_concs": [8, 32], "source_launches": [
        {"conc": 8, "args": base["args"], "env": base["env"]},
        {"conc": 32, "args": [*base["args"], "--wide"], "env": base["env"]},
    ]}  # fmt: skip
    path.write_text(json.dumps(base))
    got = api.readings(session_dir, concs=[8, 4, 32, 64], point_launch="source")
    assert [g.measured for g in got] == [True] * 4
    # 4 launches as 8 does (the nearest higher), 64 as 32 does (the highest): two servers, one stop between them
    assert [mode for _, mode, _, _ in seen] == ["boot", "reuse", "boot", "reuse"] and len(stops) == 2
    # with the session's own launch at every point, one server serves them all
    del seen[:], stops[:]
    api.readings(session_dir, concs=[8, 4, 32, 64])
    assert [mode for _, mode, _, _ in seen] == ["boot", "reuse", "reuse", "reuse"] and len(stops) == 1


def test_a_series_that_is_closed_early_stops_its_server_and_reads_no_more(session_dir, rounds):
    seen, stops, _ = rounds
    series = reading.series(session_dir, concs=[8, 2, 32])
    assert next(series).measured and len(stops) == 0
    series.close()
    assert len(seen) == 1 and len(stops) == 1


def test_a_series_that_cannot_be_read_gives_one_refused_reading(tmp_path, session_dir, rounds):
    (got,) = api.readings(tmp_path / "nothing", concs=[8, 2])
    assert got.exit_code == 2 and "no Hyperloom 2.0 session" in got.refused[0]
    (got,) = api.readings(session_dir, launch="best", concs=[8])
    assert got.exit_code == 2 and "`kept` or `start`" in got.refused[0] and rounds[0] == []


def test_a_round_that_is_refused_on_the_way_ends_the_series_with_one_refused_reading(session_dir, served, rounds):
    seen, stops, _ = rounds
    head = _git(served, "rev-parse", "HEAD")
    (got,) = api.readings(session_dir, launch="start", concs=[8, 2], extra_env={"CUDA_VISIBLE_DEVICES": "0"})
    assert got.exit_code == 2 and "CUDA_VISIBLE_DEVICES" in got.refused[0]
    # no round ran, whatever was held is stopped, and the tree is back where it was
    assert seen == [] and len(stops) == 1 and _git(served, "rev-parse", "HEAD") == head


def test_a_held_reading_leaves_its_server_and_its_tree_for_the_next_call(session_dir, served, rounds):
    """What is held is on disk: a second call, as a second process would make it, finds the server the first
    booted, on the tree the first left checked out; a release stops it and puts the tree back."""
    seen, stops, _ = rounds
    head, first = _git(served, "rev-parse", "HEAD"), _git(served, "rev-list", "--max-parents=0", "HEAD")
    folder = session_dir / "readings" / "an-arm"
    got = reading.held_reading(session_dir, folder, launch="start", conc=8)
    assert got.measured and got.output_throughput == 800.0 and got.of["tree"] == first
    # nothing is stopped and the tree stays where the reading was made
    assert stops == [] and _git(served, "rev-parse", "HEAD") == first
    held = json.loads((folder / "held.json").read_text())
    assert (held["launch"], held["commit"], held["served"]) == ("start", first, str(served)) and held["runs"]
    again = reading.held_reading(session_dir, folder, launch="start", conc=2)
    assert again.measured and again.of["tree"] == first
    assert [(conc, mode, tree) for conc, mode, _, tree in seen] == [(8, "boot", first), (2, "reuse", first)]
    assert {pid_dir for _, _, pid_dir, _ in seen} == {str(folder)} and stops == []
    # the release: the server is stopped while its tree is still checked out, then the tree is as it was
    reading.release(folder)
    assert stops == [(str(folder), first)] and _git(served, "rev-parse", "HEAD") == head
    assert _git(served, "symbolic-ref", "--short", "HEAD")  # back on its branch, not on a detached commit
    assert not (folder / "held.json").exists()
    # a reading after the release begins anew
    reading.held_reading(session_dir, folder, launch="start", conc=2)
    assert seen[-1][1] == "boot"
    reading.release(folder)
    assert reading.release(session_dir / "readings" / "never-held") == 0 and len(stops) == 2


def test_a_held_reading_that_finds_its_server_gone_boots_one(session_dir, rounds):
    """The job that booted the server ended, and the server with it: the folder still says one may be up."""
    seen, stops, fails = rounds
    folder = session_dir / "readings" / "an-arm"
    assert reading.held_reading(session_dir, folder, conc=8).measured
    fails.add(GONE)
    got = reading.held_reading(session_dir, folder, conc=2)
    assert got.measured and got.output_throughput == 200.0
    # what was left of the old server is cleared before the new one is booted
    assert [(conc, mode) for conc, mode, _, _ in seen] == [(8, "boot"), (2, "reuse"), (2, "boot")] and len(stops) == 1
    assert reading.held_reading(session_dir, folder, conc=32).measured and seen[-1][:2] == (32, "reuse")
    reading.release(folder)


def test_a_held_round_that_does_not_measure_leaves_no_server_for_the_next_call(session_dir, rounds):
    seen, stops, fails = rounds
    folder = session_dir / "readings" / "an-arm"
    assert reading.held_reading(session_dir, folder, conc=8).measured
    fails.add(2)
    assert not reading.held_reading(session_dir, folder, conc=2).measured
    assert len(stops) == 1 and json.loads((folder / "held.json").read_text())["runs"] is None
    assert reading.held_reading(session_dir, folder, conc=32).measured
    assert [mode for _, mode, _, _ in seen] == ["boot", "reuse", "boot"]
    reading.release(folder)


def test_a_folder_holds_one_launch_on_one_tree_and_another_has_it_released_first(session_dir, served, rounds):
    seen, stops, _ = rounds
    head, first = _git(served, "rev-parse", "HEAD"), _git(served, "rev-list", "--max-parents=0", "HEAD")
    folder = session_dir / "readings" / "an-arm"
    assert reading.held_reading(session_dir, folder, launch="start", conc=8).measured
    # the kept launch, on the tree as it stands: the start launch's server is stopped and its tree put back first
    assert reading.held_reading(session_dir, folder, launch="kept", conc=8).measured
    assert [(mode, tree) for _, mode, _, tree in seen] == [("boot", first), ("boot", head)]
    assert stops == [(str(folder), first)]
    assert json.loads((folder / "held.json").read_text())["launch"] == "kept"
    reading.release(folder)
    assert _git(served, "rev-parse", "HEAD") == head


def test_a_tree_that_moved_under_a_held_server_is_not_put_back_and_the_server_is_not_trusted(
    session_dir, served, rounds
):
    seen, stops, _ = rounds
    head, first = _git(served, "rev-parse", "HEAD"), _git(served, "rev-list", "--max-parents=0", "HEAD")
    folder = session_dir / "readings" / "an-arm"
    assert reading.held_reading(session_dir, folder, launch="start", conc=8).measured
    _git(served, "checkout", "-q", "--detach", head)  # someone else moved the tree
    assert reading.held_reading(session_dir, folder, launch="start", conc=2).measured
    # the server is stopped where the tree was found, a new one is booted on the reading's own tree
    assert stops == [(str(folder), head)]
    assert [(mode, tree) for _, mode, _, tree in seen] == [("boot", first), ("boot", first)]
    reading.release(folder)
    # back to where the second hold found the tree
    assert _git(served, "rev-parse", "HEAD") == head


def test_a_held_reading_that_is_refused_boots_nothing(tmp_path, session_dir, rounds):
    folder = session_dir / "readings" / "an-arm"
    got = reading.held_reading(tmp_path / "nothing", folder, conc=8)
    assert got.exit_code == 2 and "no Hyperloom 2.0 session" in got.refused[0]
    got = reading.held_reading(session_dir, folder, launch="best", conc=8)
    assert got.exit_code == 2 and rounds[0] == [] and not folder.exists()


def test_the_command_that_stops_a_held_server_finds_none_where_none_was_left(tmp_path):
    """The suite's own command, on a folder that holds no server's record: nothing to reap, and no error."""
    assert reading.stop_held(tmp_path, os.environ) == 0
    assert list(tmp_path.iterdir()) == []
