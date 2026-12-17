# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A workflow's job on its node (``hyperloom/workflow/job.py``): a campaign and a reading through the front door.

The engine is the front door's stand-in, and a round of the suite is stood in for too, so nothing here needs a
GPU or anything staged.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess

import pytest

from frontdoor_run import argv as _argv
from hyperloom.frontdoor import api, bench
from hyperloom.workflow import job


def _config(tmp_path, served, name="campaign.json", **more):
    """A campaign's config: its command line, its session, and where the job leaves what it learned."""
    config = {
        "argv": _argv(served, "--conc", "8", "--extra-env", "A=1"),
        "session_dir": str(tmp_path / "workspace" / "sessions" / "c8"),
        "session_root": str(tmp_path / "learned"),
        **more,
    }
    path = tmp_path / name
    path.write_text(json.dumps(config))
    return path


def _result(out):
    return json.loads((out / "result.json").read_text())


@pytest.fixture
def kept(tmp_path, served, environ, monkeypatch):
    """A campaign job that has ended, whose campaign kept a server flag, an environment variable and a commit;
    the suite's tools as staged; and a stand-in for a round, which answers 1000 tokens a second for each word the
    candidate's launch adds, plus 1000. The campaign's config."""
    config = _config(tmp_path, served)
    assert job.main(["campaign", "--config", str(config), "--out", str(tmp_path / "job")]) == 0
    session = tmp_path / "workspace" / "sessions" / "c8"
    (session / "engine" / "workspace_config.json").write_text(json.dumps({"workspace_config": {
        "server_flags": "--base-flag 1 --max-num-seqs 128 --kv-cache-dtype fp8",
        "server_env": {"BASE": "1", "A": "2", "NEW": "x", "ISL": "1024", "OSL": "1024", "NUM_GPUS": "1"},
    }}))  # fmt: skip
    (served / "__init__.py").write_text("# the framework, changed\n")
    subprocess.run(["git", "-C", str(served), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am",
                    "iter-1: a change"], check=True)  # fmt: skip
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")

    def run_round(round_config, run_dir, log, environ):
        document = json.loads(round_config.read_text())
        run_dir.mkdir()
        added = len(document["server"]["candidate"]["args"]["add"])
        report = {"run_status": "completed", "fixed": {
            "output_throughput": 1000.0 + 1000.0 * added, "tpot_p90_ms": 10.0, "completed_requests": 40,
            "requested_requests": 40, "ttft_mean_ms": 400.0}}  # fmt: skip
        (run_dir / "report.json").write_text(json.dumps(report))
        return 0

    monkeypatch.setattr(bench, "run_round", run_round)
    return config


def test_a_campaign_job_leaves_its_result_and_what_it_learned(tmp_path, served, environ):
    config, out = _config(tmp_path, served), tmp_path / "job"
    assert job.main(["campaign", "--config", str(config), "--out", str(out), "--objective", "output throughput"]) == 0
    result = _result(out)
    assert result["exit_code"] == 0 and result["finished"] and result["refused"] == []
    assert (
        result["session_dir"] == str(tmp_path / "workspace" / "sessions" / "c8")
        and result["result"]["status"] == "completed"
    )
    assert result["objective"] == "output throughput" and result["note"] is False
    # The stand-in engine learns nothing: the two files a planner reads are there, and empty.
    assert json.loads((tmp_path / "learned" / "session.json").read_text()) == {"lessons": []}
    assert json.loads((tmp_path / "learned" / "directions.json").read_text()) == {"directions": []}
    assert not list(out.glob("*.tmp"))


def test_a_campaign_whose_session_is_there_is_carried_on_and_what_it_learned_is_read_through_the_front_door(
    tmp_path, served, environ
):
    config, out = _config(tmp_path, served), tmp_path / "job"
    assert job.main(["campaign", "--config", str(config), "--out", str(out)]) == 0
    engine = tmp_path / "workspace" / "sessions" / "c8" / "engine"
    (engine / "session.json").write_text(json.dumps({"baseline": 10.0, "lessons": [
        {"iteration": "1", "decision": "KEEP", "metric": "10.5", "change": "m-x: a change", "tier": "config"},
        {"iteration": "2", "decision": "REVERT", "change": "m-y: another", "reason": "slower"}]}))  # fmt: skip
    (engine / "directions.json").write_text(json.dumps({"directions": [
        {"id": "m-z", "title": "a third", "status": "killed", "why": "no gain in two tries"}]}))  # fmt: skip
    (out / "note.json").write_text("{}")
    assert job.main(["campaign", "--config", str(config), "--out", str(out)]) == 0
    assert len(list(engine.glob("seen-*.json"))) == 2  # the same session, started a second time
    assert _result(out)["note"] is True
    lessons = json.loads((tmp_path / "learned" / "session.json").read_text())["lessons"]
    assert [(x["iteration"], x["decision"], x["metric"]) for x in lessons] == [(1, "KEEP", 10.5), (2, "REVERT", None)]
    assert lessons[1]["reason"] == "slower" and lessons[0]["change"] == "m-x: a change"
    (direction,) = json.loads((tmp_path / "learned" / "directions.json").read_text())["directions"]
    assert (direction["id"], direction["status"], direction["why"]) == ("m-z", "killed", "no gain in two tries")


def test_a_campaign_that_is_carried_on_is_given_what_its_config_adds_to_a_resume_and_a_first_start_is_not(
    tmp_path, served, environ, monkeypatch
):
    session = tmp_path / "workspace" / "sessions" / "c8"
    config, out = _config(tmp_path, served, resume_argv=["--max-rounds", 2]), tmp_path / "job"
    given, front_door = [], api.campaign

    def campaign(argv, environ=None):
        given.append(list(argv))
        return front_door(argv, environ) if len(given) == 1 else api.Run(exit_code=0, session_dir=session)

    monkeypatch.setattr(api, "campaign", campaign)
    assert job.main(["campaign", "--config", str(config), "--out", str(out)]) == 0
    assert job.main(["campaign", "--config", str(config), "--out", str(out)]) == 0
    first, carried_on = given
    assert first[-2:] == ["--session-dir", str(session)] and "--max-rounds" not in first
    assert carried_on == ["--resume-from", str(session), "--max-rounds", "2"]
    # Without the key a campaign is carried on with the session alone, as before.
    plain = _config(tmp_path, served, name="plain.json")
    assert job.main(["campaign", "--config", str(plain), "--out", str(out)]) == 0
    assert given[-1] == ["--resume-from", str(session)]


def test_a_campaign_that_says_what_it_starts_from_is_given_it_on_its_first_start_and_not_when_carried_on(
    tmp_path, served, environ, monkeypatch
):
    session = tmp_path / "workspace" / "sessions" / "c8"
    config, out, given = _config(tmp_path, served, start="installed"), tmp_path / "job", []

    def campaign(argv, environ=None):
        given.append(list(argv))
        session.mkdir(parents=True, exist_ok=True)
        (session / "manifest.json").write_text(json.dumps({"schema": "hyperloom.session/2"}))
        return api.Run(exit_code=0, session_dir=session)

    monkeypatch.setattr(api, "campaign", campaign)
    monkeypatch.setattr(api, "has_session", lambda directory: (session / "manifest.json").is_file())
    assert job.main(["campaign", "--config", str(config), "--out", str(out)]) == 0
    assert job.main(["campaign", "--config", str(config), "--out", str(out)]) == 0
    first, carried_on = given
    assert first[-4:] == ["--start-from", "installed", "--session-dir", str(session)]
    assert carried_on == ["--resume-from", str(session)]


def test_the_job_says_the_line_it_gives_the_front_door_for_a_campaign_that_begins_and_one_carried_on():
    config = {"argv": ["--conc", 8], "session_dir": "/s/c8", "start": "installed", "resume_argv": ["--max-rounds", 2]}
    assert job.campaign_line(config, carried_on=False) == [
        "--conc", "8", "--start-from", "installed", "--session-dir", "/s/c8",
    ]  # fmt: skip
    assert job.campaign_line(config, carried_on=True) == ["--resume-from", "/s/c8", "--max-rounds", "2"]
    # a campaign with no session of its own is given its words as they are, and one that begins on the tree as it
    # stands is given no start
    assert job.campaign_line({"argv": ["--model", "m"]}, carried_on=False) == ["--model", "m"]


class _Merged:
    """What the front door's merge returns, as the job reads it."""

    def __init__(self, exit_code=0, outcome=None, refused=(), session_dir=None):
        self.exit_code, self.outcome, self.refused, self.session_dir = exit_code, outcome, refused, session_dir
        self.handed_over, self.unsafe = exit_code == 75, exit_code == 4


def _merge(tmp_path, monkeypatch, returns, **more):
    """Run a merge's job over a front door that answers ``returns``; what the front door was asked, and the job's
    exit code."""
    asked = {}

    def merge(onto, add, **named):
        asked.update(onto=onto, add=add, **named)
        return returns

    monkeypatch.setattr(api, "merge", merge, raising=False)
    config = {"onto": "/s/c8", "add": "/s/c64", "session_dir": "/s/m1", "start": "installed", **more}
    path = tmp_path / "merge.json"
    path.write_text(json.dumps(config))
    return asked, job.main(["merge", "--config", str(path), "--out", str(tmp_path / "job")])


def test_a_merge_job_asks_the_front_door_once_and_leaves_what_became_of_the_addition(tmp_path, monkeypatch):
    kept = {"outcome": "kept", "ab": {"gain_pct": 3.1}, "head": "abc"}
    asked, code = _merge(tmp_path, monkeypatch, _Merged(0, kept, session_dir=tmp_path / "m1"))
    assert code == 0
    assert (str(asked["onto"]), str(asked["add"]), str(asked["session_dir"])) == ("/s/c8", "/s/c64", "/s/m1")
    # the tree as installed is no session, and a point that is not given is the front door's to find
    assert asked["start"] is None and (asked["conc"], asked["isl"], asked["osl"]) == (None, None, None)
    result = _result(tmp_path / "job")
    assert result["exit_code"] == 0 and result["handed_over"] is False and result["refused"] == []
    assert result["status"] == "kept" and result["outcome"] == kept and result["session_dir"] == str(tmp_path / "m1")
    asked, _ = _merge(tmp_path, monkeypatch, _Merged(0, kept), start="/s/m0", conc=64, isl=1024, osl=512)
    assert str(asked["start"]) == "/s/m0" and (asked["conc"], asked["isl"], asked["osl"]) == (64, 1024, 512)


@pytest.mark.parametrize("returns,status,handed_over", [
    (_Merged(0, {"outcome": "conflict", "paths": ["a.py"]}), "conflict", False),
    (_Merged(0, {"outcome": "nothing_to_add"}), "nothing_to_add", False),
    (_Merged(75, None), None, True),
    (_Merged(4, None), None, False),
    (_Merged(2, None, refused=("the two campaigns began on different trees",)), None, False),
])  # fmt: skip
def test_a_merge_job_ends_with_the_front_door_s_code_whatever_became_of_the_addition(
    tmp_path, monkeypatch, capsys, returns, status, handed_over
):
    _, code = _merge(tmp_path, monkeypatch, returns)
    result = _result(tmp_path / "job")
    assert code == returns.exit_code == result["exit_code"]
    assert (result["status"], result["handed_over"], result["unsafe"]) == (status, handed_over, code == 4)
    assert result["refused"] == list(returns.refused) and capsys.readouterr().err.count("different trees") == len(
        returns.refused
    )


@pytest.fixture
def two(tmp_path, served, environ, monkeypatch):
    """Two campaign jobs that have ended, at two concurrencies, each with a launch it kept and what a finished
    campaign leaves for a merge; the base's session and the addition's."""
    sessions = []
    for conc, kept in (("64", "--of-the-base 1"), ("16", "--of-the-addition 2")):
        monkeypatch.setenv("STAND_IN_KEPT", kept)
        session = tmp_path / "workspace" / "sessions" / f"c{conc}"
        config = tmp_path / f"c{conc}.json"
        config.write_text(json.dumps({"argv": _argv(served, "--conc", conc), "session_dir": str(session)}))
        assert job.main(["campaign", "--config", str(config), "--out", str(tmp_path / f"job-c{conc}")]) == 0
        sessions.append(session.resolve())
    monkeypatch.delenv("STAND_IN_KEPT")
    return sessions


def _merge_of(tmp_path, two, **more):
    """A merge's job over the two campaigns, through the front door's own call; its exit code and what it left."""
    own = tmp_path / "workspace" / "sessions" / "m1"
    config = {"onto": str(two[0]), "add": str(two[1]), "session_dir": str(own), "start": "installed", **more}
    path = tmp_path / "merge.json"
    path.write_text(json.dumps(config))
    return job.main(["merge", "--config", str(path), "--out", str(tmp_path / "job-m1")]), _result(tmp_path / "job-m1")


def test_a_merge_job_over_two_campaigns_that_ended_leaves_a_session_a_later_step_reads(tmp_path, two):
    code, result = _merge_of(tmp_path, two)
    assert code == 0 and (result["status"], result["unsafe"], result["handed_over"]) == ("kept", False, False)
    assert result["outcome"]["outcome"] == "kept" and result["refused"] == []
    merged = tmp_path / "workspace" / "sessions" / "m1"
    assert result["session_dir"] == str(merged.resolve()) and api.has_session(merged)
    # the same job again takes the merge up and ends as it ended
    again, left = _merge_of(tmp_path, two)
    assert again == 0 and left["status"] == "kept"


@pytest.mark.parametrize("became", ["dropped", "conflict", "unmeasured", "not_integrated", "nothing_to_add"])
def test_a_merge_job_ends_with_0_whatever_became_of_the_addition(tmp_path, two, monkeypatch, became):
    monkeypatch.setenv("STAND_IN_MERGE", became)
    code, result = _merge_of(tmp_path, two)
    assert code == 0 and result["status"] == became and api.has_session(result["session_dir"])


@pytest.mark.parametrize("engine,code,handed_over,unsafe", [("75", 75, True, False), ("3", 4, False, True)])
def test_a_merge_job_that_was_cut_or_left_the_tree_unsafe_says_so(
    tmp_path, two, monkeypatch, engine, code, handed_over, unsafe
):
    monkeypatch.setenv("STAND_IN_MERGE_CODE", engine)
    got, result = _merge_of(tmp_path, two)
    assert got == code == result["exit_code"]
    assert (result["handed_over"], result["unsafe"], result["status"]) == (handed_over, unsafe, None)


def test_a_merge_job_the_front_door_refuses_is_a_job_that_failed_with_why(tmp_path, two, capsys):
    code, result = _merge_of(tmp_path, two, add=str(two[0]))  # a session added to itself
    assert code == 2 == result["exit_code"] and result["refused"] and result["status"] is None
    assert result["refused"][0] in capsys.readouterr().err
    assert not api.has_session(tmp_path / "workspace" / "sessions" / "m1")


def test_a_merge_job_whose_config_names_no_base_is_refused_before_the_front_door_is_asked(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="no `onto`"):
        _merge(tmp_path, monkeypatch, _Merged(0, {}), onto="")


def test_a_campaign_handed_over_at_its_job_s_hand_off_time_ends_with_75_and_its_next_run_carries_it_on(
    tmp_path, served, environ, monkeypatch
):
    config, out = _config(tmp_path, served), tmp_path / "job"
    monkeypatch.setenv("STAND_IN_CODE", "75")
    monkeypatch.setenv("STAND_IN_OUTCOME", "handed_off")
    assert job.main(["campaign", "--config", str(config), "--out", str(out)]) == 75
    result = _result(out)
    assert result["handed_over"] is True and result["finished"] is False and result["exit_code"] == 75
    monkeypatch.delenv("STAND_IN_CODE")
    monkeypatch.delenv("STAND_IN_OUTCOME")
    assert job.main(["campaign", "--config", str(config), "--out", str(out)]) == 0  # the same command, again
    result = _result(out)
    assert result["handed_over"] is False and result["finished"] is True
    engine = tmp_path / "workspace" / "sessions" / "c8" / "engine"
    assert len(list(engine.glob("seen-*.json"))) == 2  # one session, started twice


def test_a_campaign_the_front_door_refuses_is_a_job_that_failed_with_why(tmp_path, served, environ, capsys):
    config = _config(tmp_path, served, argv=_argv(served, "--quantize", "int8"))
    out = tmp_path / "job"
    assert job.main(["campaign", "--config", str(config), "--out", str(out)]) == 2
    result = _result(out)
    assert result["session_dir"] is None and result["finished"] is False and result["result"] is None
    assert [line.split()[0] for line in result["refused"]] == ["--quantize"]
    assert "--quantize" in capsys.readouterr().err and not (tmp_path / "workspace" / "sessions" / "c8").exists()


def test_a_campaign_s_config_is_its_closing_reading_s_too(tmp_path, served, kept):
    out = tmp_path / "close"
    assert job.main(["reading", "--config", str(kept), "--out", str(out)]) == 0
    result = _result(out)
    assert result["measured"] and result["of"]["launch"] == "kept" and result["of"]["conc"] == 8
    assert result["total"] == result["figures"]["output_throughput"] and result["intvty"] == 100.0
    assert result["figures"]["output_throughput_total"] == 5000.0  # the kept launch adds four words
    assert result["run_dir"].startswith(str(tmp_path / "workspace" / "sessions" / "c8" / "readings"))


def test_a_reading_job_reads_the_launch_the_tree_and_the_point_its_config_names(tmp_path, served, kept):
    config = tmp_path / "variant.json"
    config.write_text(json.dumps({
        "session_dir": str(tmp_path / "workspace" / "sessions" / "c8"), "launch": "start", "server_args": "--max-num-seqs 16", "conc": 64,
        "isl": 512, "osl": 512, "metrics": {"total": "output_throughput_total"}}))  # fmt: skip
    out = tmp_path / "variant"
    first = subprocess.run(["git", "-C", str(served), "rev-list", "--max-parents=0", "HEAD"], capture_output=True,
                           text=True, check=True).stdout.strip()  # fmt: skip
    assert job.main(["reading", "--config", str(config), "--out", str(out), "--current", first]) == 0
    result = _result(out)
    assert (result["of"]["launch"], result["of"]["tree"], result["of"]["conc"]) == ("start", first, 64)
    assert result["total"] == 3000.0 and result["intvty"] == 100.0  # the variant adds two words to the start launch


def test_a_reading_that_is_refused_leaves_why_and_no_number(tmp_path, served, kept, capsys):
    (tmp_path / "workspace" / "runtime" / "tool-cache" / "staging_manifest.json").unlink()
    out = tmp_path / "close"
    assert job.main(["reading", "--config", str(kept), "--out", str(out)]) == 2
    result = _result(out)
    assert result["measured"] is False and result["refused"] and "total" not in result and "intvty" not in result
    assert capsys.readouterr().err.strip()


def test_a_reading_before_any_campaign_makes_its_session_and_a_campaign_there_later_carries_on(
    tmp_path, served, environ, kept
):
    """A control and a variant of the start launch at a point that has had no campaign, then its campaign."""
    session_dir = tmp_path / "workspace" / "sessions" / "c64"
    argv = _argv(served, "--conc", "64")
    control = tmp_path / "c64.json"
    control.write_text(
        json.dumps({"argv": argv, "session_dir": str(session_dir), "session_root": str(tmp_path / "l64")})
    )
    variant = tmp_path / "c64-wide.json"
    variant.write_text(json.dumps({"argv": argv, "session_dir": str(session_dir), "launch": "start",
                                   "server_args": "--max-num-seqs 512"}))  # fmt: skip
    assert not api.has_session(session_dir)
    assert job.main(["reading", "--config", str(control), "--out", str(tmp_path / "control")]) == 0
    assert api.has_session(session_dir)
    assert not list((session_dir / "engine").glob("seen-*.json"))  # no engine was started
    assert job.main(["reading", "--config", str(variant), "--out", str(tmp_path / "variant")]) == 0
    first, second = _result(tmp_path / "control"), _result(tmp_path / "variant")
    assert (first["of"]["conc"], second["of"]["conc"]) == (64, 64) and first["measured"] and second["measured"]
    assert second["figures"]["output_throughput_total"] - first["figures"]["output_throughput_total"] == 2000.0
    assert job.main(["campaign", "--config", str(control), "--out", str(tmp_path / "campaign")]) == 0
    result = _result(tmp_path / "campaign")
    assert result["finished"] and result["session_dir"] == str(session_dir)
    assert len(list((session_dir / "engine").glob("seen-*.json"))) == 1  # the campaign, on the session the reading made


def test_a_reading_before_any_campaign_that_is_refused_leaves_why(tmp_path, served, environ, capsys):
    config = tmp_path / "bad.json"
    config.write_text(json.dumps({"argv": _argv(served, "--quantize", "int8"),
                                  "session_dir": str(tmp_path / "workspace" / "sessions" / "bad")}))  # fmt: skip
    assert job.main(["reading", "--config", str(config), "--out", str(tmp_path / "out")]) == 2
    result = _result(tmp_path / "out")
    assert result["measured"] is False and [line.split()[0] for line in result["refused"]] == ["--quantize"]
    assert "--quantize" in capsys.readouterr().err


def test_a_sweep_job_sweeps_the_session_and_leaves_how_it_ended(tmp_path, served, kept, monkeypatch):
    out = tmp_path / "sweep"
    config = _config(tmp_path, served, name="sweep.json", concs=[4])
    assert job.main(["sweep", "--config", str(config), "--out", str(out)]) == 0
    result = _result(out)
    assert (result["exit_code"], result["status"], result["handed_over"]) == (0, "succeeded", False)
    assert result["document"]["concs"] == [8, 4] and result["document"]["summary"]["successful_pairs"] == 2
    assert result["report"].endswith("reports/conc_sweep_summary.json")
    # cut at the job's hand-off time, it is handed over, and the job launched again reads what is missing
    monkeypatch.setenv("HYPERLOOM_JOB_UNTIL", "1")
    config = _config(tmp_path, served, name="sweep.json", concs=[4, 16])
    assert job.main(["sweep", "--config", str(config), "--out", str(out)]) == 75 and _result(out)["handed_over"] is True
    monkeypatch.delenv("HYPERLOOM_JOB_UNTIL")
    assert job.main(["sweep", "--config", str(config), "--out", str(out)]) == 0
    assert _result(out)["document"]["concs"] == [8, 4, 16]


def test_a_sweep_s_step_is_a_job_and_the_last_one_leaves_the_sweep_s_result(tmp_path, served, kept, monkeypatch):
    monkeypatch.setattr("hyperloom.frontdoor.reading.stop_held", lambda pid_dir, environ: 0)
    session = str(tmp_path / "workspace" / "sessions" / "c8")
    result = None
    for number, step in enumerate(api.sweep_steps(session, [4])):
        config = tmp_path / f"step-{number}.json"
        config.write_text(json.dumps({"session_dir": session, "concs": [4], "step": list(step)}))
        out = tmp_path / f"step-{number}"
        assert job.main(["sweep", "--config", str(config), "--out", str(out)]) == 0, step
        result = _result(out)
        assert result["status"] == ("succeeded" if step == ("end",) else "in_progress")
    assert result["document"]["concs"] == [8, 4] and result["document"]["summary"]["successful_pairs"] == 2
    assert result["report"].endswith("reports/conc_sweep_summary.json") and result["handed_over"] is False
    # what is no step of a sweep is refused, with why
    config.write_text(json.dumps({"session_dir": session, "step": ["middle"]}))
    assert job.main(["sweep", "--config", str(config), "--out", str(out)]) == 2
    assert "is no step of a sweep" in _result(out)["refused"][0]


def test_a_point_s_job_that_is_sent_a_signal_reads_its_point_and_cuts_the_sweep_there(
    tmp_path, served, kept, monkeypatch
):
    monkeypatch.setattr("hyperloom.frontdoor.reading.stop_held", lambda pid_dir, environ: 0)
    session = str(tmp_path / "workspace" / "sessions" / "c8")
    heard = []
    before = signal.signal(signal.SIGTERM, lambda number, frame: heard.append(number))  # the caller's own handler
    try:
        mine = signal.getsignal(signal.SIGTERM)
        for number, step in enumerate([["begin"], ["point", "baseline", 8]]):
            if step[0] == "point":
                real = bench.run_round

                def run_round(round_config, run_dir, log, environ, real=real):
                    os.kill(os.getpid(), signal.SIGTERM)  # while the point is read
                    return real(round_config, run_dir, log, environ)

                monkeypatch.setattr(bench, "run_round", run_round)
            config = tmp_path / f"step-{number}.json"
            config.write_text(json.dumps({"session_dir": session, "concs": [4], "step": step}))
            code = job.main(["sweep", "--config", str(config), "--out", str(tmp_path / f"step-{number}")])
        result = _result(tmp_path / "step-1")
        assert code == 1 and (result["status"], result["document"]["cancel_reason"]) == ("cancelled", "SIGTERM")
        assert [p["status"] for p in result["document"]["baseline"]["points"]] == ["succeeded"]
        # the caller's handler heard the signal too, and is the handler again
        assert heard == [signal.SIGTERM] and signal.getsignal(signal.SIGTERM) is mine
    finally:
        signal.signal(signal.SIGTERM, before)


def test_an_accuracy_check_s_step_is_a_job_and_the_last_one_leaves_the_verdict(tmp_path, served, kept, monkeypatch):
    def run_round(round_config, run_dir, log, environ):
        document = json.loads(round_config.read_text())
        run_dir.mkdir()
        score = 0.86 if document["server"]["candidate"]["args"]["add"] else 0.9
        report = {"run_status": "completed", "eval": {"task": "gsm8k", "scores": {"exact_match,strict-match": score},
                                                       "definition_digest": "d", "probe": {"tripped": False}}}  # fmt: skip
        (run_dir / "report.json").write_text(json.dumps(report))
        return 0

    monkeypatch.setattr(bench, "run_round", run_round)
    session = str(tmp_path / "workspace" / "sessions" / "c8")
    result = None
    for number, step in enumerate(api.accuracy_steps(session, 50)):
        config = tmp_path / f"step-{number}.json"
        config.write_text(json.dumps({"session_dir": session, "limit": 50, "step": list(step)}))
        out = tmp_path / f"step-{number}"
        assert job.main(["accuracy", "--config", str(config), "--out", str(out)]) == 0, step
        result = _result(out)
        assert (result["status"], result["passed"]) == (("passed", True) if step == ("end",) else ("in_progress", None))
    assert result["document"]["limit"] == 50 and result["document"]["drop"] == pytest.approx(0.04)
    assert result["report"].endswith("reports/accuracy.json")
    config.write_text(json.dumps({"session_dir": session, "step": ["middle"]}))
    assert job.main(["accuracy", "--config", str(config), "--out", str(out)]) == 2
    assert "is no step of an accuracy check" in _result(out)["refused"][0]


def test_a_point_s_job_whose_round_the_signal_stopped_is_not_ended_and_exits_75(tmp_path, served, kept, monkeypatch):
    """The signal reaches the round too. The point is not read: the job leaves no row for it and exits as one
    that handed itself over, so that the runner launches it again when the run is carried on."""
    monkeypatch.setattr("hyperloom.frontdoor.reading.stop_held", lambda pid_dir, environ: 0)
    session = str(tmp_path / "workspace" / "sessions" / "c8")
    before = signal.signal(signal.SIGTERM, lambda number, frame: None)  # the caller's own handler
    try:
        real = bench.run_round
        for number, step in enumerate([["begin"], ["point", "baseline", 8]]):
            if step[0] == "point":

                def run_round(round_config, run_dir, log, environ):
                    os.kill(os.getpid(), signal.SIGTERM)
                    return 1  # the round was stopped, and left no report

                monkeypatch.setattr(bench, "run_round", run_round)
            config = tmp_path / f"step-{number}.json"
            config.write_text(json.dumps({"session_dir": session, "concs": [4], "step": step}))
            code = job.main(["sweep", "--config", str(config), "--out", str(tmp_path / f"step-{number}")])
        result = _result(tmp_path / "step-1")
        assert code == 75 and result["handed_over"] is True
        assert (result["exit_code"], result["status"], result["document"]["cancel_reason"]) == (
            1,
            "cancelled",
            "SIGTERM",
        )
        assert result["document"]["baseline"]["points"] == []
        # launched again, as the run carried on does, it reads its point
        monkeypatch.setattr(bench, "run_round", real)
        assert job.main(["sweep", "--config", str(config), "--out", str(tmp_path / "step-1")]) == 0
        assert [p["status"] for p in _result(tmp_path / "step-1")["document"]["baseline"]["points"]] == ["succeeded"]
    finally:
        signal.signal(signal.SIGTERM, before)


def test_a_job_that_needs_another_runs_only_when_that_one_ended_with_0(tmp_path):
    needs, out = tmp_path / "s0-first", tmp_path / "s1-second"
    needs.mkdir()
    out.mkdir()
    # it has not ended: this job does not run, and fails
    assert job.unmet(needs, out) == 1 and _result(out)["not_run"] == "the step it needs (s0-first) ended with 1"
    (needs / "rc").write_text("3\n")
    (needs / "result.json").write_text(json.dumps({"exit_code": 3, "status": "", "refused": ["held by another"]}))
    assert job.unmet(needs, out) == 3
    assert _result(out) == {
        "exit_code": 3,
        "status": "",
        "refused": ["held by another"],
        "not_run": "the step it needs (s0-first) ended with 3",
    }
    (needs / "rc").write_text("0\n")
    assert job.unmet(needs, out) is None


def test_an_accuracy_job_scores_the_session_s_two_launches_and_leaves_the_verdict(tmp_path, served, kept, monkeypatch):
    def run_round(round_config, run_dir, log, environ):
        document = json.loads(round_config.read_text())
        assert document["workload"] == {"kind": "none"} and document["eval"]["limit"] == 100
        run_dir.mkdir()
        score = 0.80 if document["server"]["candidate"]["args"]["add"] else 0.88
        report = {
            "run_status": "completed",
            "eval": {
                "task": "gsm8k",
                "scores": {"exact_match,strict-match": score},
                "definition_digest": "sha256:" + "a" * 64,
                "probe": {"tripped": False},
            },
        }
        (run_dir / "report.json").write_text(json.dumps(report))
        return 0

    monkeypatch.setattr(bench, "run_round", run_round)
    out = tmp_path / "accuracy"
    config = _config(tmp_path, served, name="accuracy.json", limit=100)
    assert job.main(["accuracy", "--config", str(config), "--out", str(out)]) == 0
    result = _result(out)
    assert (result["status"], result["passed"], result["handed_over"]) == ("dropped", False, False)
    assert result["document"]["drop"] == pytest.approx(0.08) and result["report"].endswith("reports/accuracy.json")


def test_what_reads_a_session_names_it(tmp_path):
    for kind in ("sweep", "accuracy"):
        config = tmp_path / f"{kind}.json"
        config.write_text("{}")
        with pytest.raises(SystemExit, match="names the session it reads"):
            job.main([kind, "--config", str(config), "--out", str(tmp_path / kind)])


def test_a_reading_s_config_names_its_session(tmp_path):
    config = tmp_path / "bare.json"
    config.write_text(json.dumps({"launch": "kept"}))
    with pytest.raises(SystemExit, match="names the session it reads"):
        job.main(["reading", "--config", str(config), "--out", str(tmp_path / "out")])
