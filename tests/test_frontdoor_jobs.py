# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A campaign over several jobs: the hand-off time a job gives, the exit of a hand-over, and a resume in a new
container, where the served tree is as installed and the campaign's tree is laid in before anything runs on it.

The engine is the stand-in of ``tests/conftest.py``; what a job of the engine leaves in its session is written by
the helpers below, as the engine's launcher writes it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from hyperloom.frontdoor import Refused, config, engine, flags, jobs, launch, optimize, session, tree
from hyperloom.frontdoor.card import Card

from frontdoor_run import argv as _argv
from frontdoor_run import session_of, the_engine

CARD = Card(label="testcard", gfx="gfx950", memory_mib=1000, count=8)


def _stamp(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def _first_job(tmp_path, served, monkeypatch, code="75", outcome="handed_off") -> Path:
    """One job of a campaign, ended as asked; then its container is gone: the tree is as installed again."""
    monkeypatch.setenv("STAND_IN_CODE", code)
    monkeypatch.setenv("STAND_IN_OUTCOME", outcome)
    assert optimize.main(_argv(served)) == (75 if code == "75" else 1)
    monkeypatch.setenv("STAND_IN_CODE", "0")
    monkeypatch.setenv("STAND_IN_OUTCOME", "finished")
    shutil.rmtree(served / ".git")
    session_dir = session_of(tmp_path)
    (session_dir / "engine" / "session.json").write_text('{"baseline": 1000.0, "lessons": []}')  # its campaign has run
    return session_dir


def _record(session_dir: Path, *, ended=True, handed_over=False, until=None, age=0.0, checkpoint=True) -> Path:
    """What the engine's launcher left of the campaign's one launch, ``age`` seconds old."""
    engine_session = session_dir / "engine"
    now = time.time()
    launch_ = {"n": 1, "started": _stamp(now - 7200), "ended": _stamp(now - age) if ended else None}
    if until is not None:
        launch_["until"] = _stamp(until)
    if handed_over:
        launch_["handed_over"] = {"checkpoint": {"iteration": 3}}
    (engine_session / "launcher").mkdir(parents=True, exist_ok=True)
    record = engine_session / "launcher" / "launcher.json"
    record.write_text(json.dumps({"launches": [launch_], "commands": []}))
    os.utime(record, (now - age, now - age))
    (engine_session / "heartbeat.json").write_text(json.dumps({"epoch": now - age}))
    if checkpoint:
        (engine_session / "checkpoints").mkdir(exist_ok=True)
        (engine_session / "checkpoints" / "LATEST").write_text("3\n")
    return engine_session


def _seen(session_dir: Path, name: str) -> dict:
    return json.loads((session_dir / "engine" / name).read_text())


# -- this job's hand-off time ------------------------------------------------------------------------------------------


def test_no_hand_off_time_is_no_flag_and_a_time_is_passed_as_given():
    assert jobs.flags({}) == []
    assert jobs.flags({jobs.ENV_UNTIL: "2026-01-31T12:00:00Z"}) == ["--until", "2026-01-31T12:00:00Z"]
    assert jobs.flags({jobs.ENV_MINUTES: "225", jobs.ENV_SUCCESSOR: "sbatch next.sh"}, now=1000.0) == [
        "--until", "14500", "--successor", "sbatch next.sh",
    ]  # fmt: skip


@pytest.mark.parametrize(
    "given,words",
    [
        ({jobs.ENV_MINUTES: "200", jobs.ENV_UNTIL: "1700000000"}, "both give this job's hand-off time"),
        ({jobs.ENV_MINUTES: "0"}, "is not a number of minutes above zero"),
        ({jobs.ENV_MINUTES: "-5"}, "is not a number of minutes above zero"),
        ({jobs.ENV_MINUTES: "nan"}, "is not a number of minutes above zero"),
        ({jobs.ENV_MINUTES: "soon"}, "is not a number of minutes above zero"),
        ({jobs.ENV_SUCCESSOR: "sbatch next.sh"}, "needs this job's hand-off time"),
    ],
)
def test_a_hand_off_time_that_cannot_be_is_refused_before_anything_is_made(
    tmp_path, served, environ, monkeypatch, capfd, given, words
):
    for name, value in given.items():
        monkeypatch.setenv(name, value)
    assert optimize.main(_argv(served)) == 2
    assert words in capfd.readouterr().err
    assert not (tmp_path / "workspace").exists() and not (served / ".git").exists()


def test_a_job_s_minutes_go_to_the_engine_as_a_time_with_its_successor(tmp_path, served, environ, monkeypatch):
    monkeypatch.setenv(jobs.ENV_MINUTES, "200")
    monkeypatch.setenv(jobs.ENV_SUCCESSOR, "sbatch next.sh")
    before = time.time()
    assert optimize.main(_argv(served)) == 0
    given = _seen(session_of(tmp_path), "seen-1.json")["argv"]
    assert (
        given[:2] == ["launch", "--config"] and given[3] == "--until" and given[5:] == ["--successor", "sbatch next.sh"]
    )
    # Two seconds of room: a clock may step back a little between two readings of it.
    assert before + 200 * 60 - 2 <= int(given[4]) <= time.time() + 200 * 60 + 2


def test_a_hand_over_exits_75_and_says_how_the_next_job_carries_on(tmp_path, served, environ, monkeypatch, capfd):
    monkeypatch.setenv("STAND_IN_CODE", "75")
    monkeypatch.setenv("STAND_IN_OUTCOME", "handed_off")
    assert optimize.main(_argv(served)) == engine.HANDED_OVER == 75
    out = capfd.readouterr().out
    assert "this job's part of the campaign ended: handed_off" in out
    assert f"the next job carries it on with: hyperloom optimize --resume-from {session_of(tmp_path)}" in out
    assert "to carry it on:" not in out
    assert (
        session_of(tmp_path) / "reports" / "final.json"
    ).is_file()  # the deliverables are written at a hand-over too


# -- what the last job did ----------------------------------------------------------------------------------------------


def test_what_the_last_job_did_is_read_from_the_engine_s_records(tmp_path):
    engine_session = tmp_path / "engine"
    (engine_session / "launcher").mkdir(parents=True)
    assert jobs.state(engine_session) == jobs.ENDED and not jobs.kept(engine_session)  # no record of a job
    session_dir = tmp_path

    _record(session_dir, ended=True)
    assert jobs.state(engine_session) == jobs.ENDED and jobs.kept(engine_session)
    _record(session_dir, ended=True, handed_over=True)
    assert jobs.state(engine_session) == jobs.HANDED_OVER  # its record says so, before its file is seen here
    (engine_session / "launcher" / "handover-0001.json").write_text("{}")
    assert jobs.state(engine_session) == jobs.ENDED  # a launch took that hand-over
    (engine_session / "launcher" / "handover.json").write_text("{}")
    assert jobs.state(engine_session) == jobs.HANDED_OVER
    (engine_session / "launcher" / "handover.json").unlink()

    _record(session_dir, ended=False, age=60)
    assert jobs.state(engine_session) == jobs.RUNNING
    _record(session_dir, ended=False, age=jobs.GONE_S + 60)
    assert jobs.state(engine_session) == jobs.GONE


def test_a_job_that_still_runs_is_waited_for_until_it_hands_over(tmp_path):
    engine_session = _record(tmp_path, ended=False, until=time.time() + 600, age=10)
    said, slept = [], []

    def sleep(seconds):
        slept.append(seconds)
        if len(slept) == 2:
            (engine_session / "launcher" / "handover.json").write_text("{}")

    assert jobs.wait(engine_session, said.append, sleep=sleep) == jobs.HANDED_OVER
    assert slept == [jobs.POLL_S, jobs.POLL_S] and "still runs and hands over at" in said[0] and len(said) == 1


def test_a_job_that_runs_on_past_its_hand_off_time_or_has_none_is_not_waited_for(tmp_path):
    engine_session = _record(tmp_path, ended=False, until=time.time() - jobs.PAST_S - 60, age=10)
    with pytest.raises(Refused, match="has neither handed over nor ended 30 minutes after it"):
        jobs.wait(engine_session, lambda text: None, sleep=lambda seconds: None)
    _record(tmp_path, ended=False, age=10)
    with pytest.raises(Refused, match="has no hand-off\\s+time"):
        jobs.wait(engine_session, lambda text: None, sleep=lambda seconds: None)


# -- a resume in a new container ----------------------------------------------------------------------------------------


def test_a_handed_over_campaign_is_resumed_on_a_tree_as_installed_and_the_engine_lays_its_tree_in(
    tmp_path, served, environ, monkeypatch, capfd
):
    session_dir = _first_job(tmp_path, served, monkeypatch)
    engine_session = _record(session_dir, ended=True, handed_over=True)
    (engine_session / "launcher" / "handover.json").write_text("{}")
    capfd.readouterr()
    monkeypatch.setenv("STAND_IN_LAYS_IN", "1")
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    out = capfd.readouterr().out
    assert "is as installed: the campaign ran in another container" in out
    assert "the last job handed the campaign over: the engine lays the tree of that hand-over in at its start" in out
    assert not list(engine_session.glob("restore-*.json"))  # the engine's own start lays it in, not the front door
    assert (served / ".git").is_dir() and not (served / ".git" / tree.OWED).exists()
    assert _seen(session_dir, "seen-2.json")["starts"] == 2


def test_a_campaign_whose_last_job_ended_another_way_gets_its_latest_checkpoint_laid_in_first(
    tmp_path, served, environ, monkeypatch, capfd
):
    session_dir = _first_job(tmp_path, served, monkeypatch, code="1", outcome="none")
    engine_session = _record(session_dir, ended=True)
    capfd.readouterr()
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    restored = _seen(session_dir, "restore-1.json")
    assert restored["argv"] == [
        "restore",
        "--config",
        str(session_dir / "engine_config.json"),
        "--dossier",
        "checkpoint",
    ]
    # Before the engine's second start, on a repository that is marked as owed the campaign's tree, with an author.
    assert restored["launches"] == 1 and restored["repository"] and restored["owed"] == [tree.OWED]
    assert restored["git"]["GIT_AUTHOR_NAME"] == "Hyperloom"
    assert (served / "laid_in.py").is_file() and not (served / ".git" / tree.OWED).exists()
    assert _seen(session_dir, "seen-2.json")["starts"] == 2
    assert f"the session's latest checkpoint is laid into {served}" in capfd.readouterr().out
    assert "restore laid the checkpoint in" in (session_dir / "optimizer_runs" / "engine-002.log").read_text()
    assert not list(engine_session.glob("restore-2.json"))


def test_a_killed_job_handed_nothing_over_and_its_latest_checkpoint_is_laid_in(
    tmp_path, served, environ, monkeypatch, capfd
):
    session_dir = _first_job(tmp_path, served, monkeypatch, code="1", outcome="none")
    _record(session_dir, ended=False, until=time.time() - 60, age=jobs.GONE_S + 120)
    capfd.readouterr()
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    assert "it was killed, and handed nothing over" in capfd.readouterr().out
    assert _seen(session_dir, "restore-1.json")["launches"] == 1 and (served / "laid_in.py").is_file()


def test_a_checkpoint_that_is_not_laid_in_refuses_the_resume_and_leaves_the_tree_as_found(
    tmp_path, served, environ, monkeypatch, capfd
):
    session_dir = _first_job(tmp_path, served, monkeypatch, code="1", outcome="none")
    _record(session_dir, ended=True)
    monkeypatch.setenv("STAND_IN_RESTORE_CODE", "2")
    capfd.readouterr()
    assert optimize.main(["--resume-from", str(session_dir)]) == 2
    got = capfd.readouterr()
    assert "was not laid into" in got.err and "the engine's restore exited 2" in got.err
    assert "stand-in engine: restore refused" in got.out
    assert not (served / ".git").exists() and not (session_dir / "engine" / "seen-2.json").exists()
    assert len(json.loads((session_dir / "manifest.json").read_text())["starts"]) == 1  # no start was recorded

    monkeypatch.setenv("STAND_IN_RESTORE_CODE", "0")
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    assert _seen(session_dir, "restore-2.json")["repository"]


def test_a_repository_an_earlier_resume_left_unfinished_is_made_again(tmp_path, served, environ, monkeypatch):
    session_dir = _first_job(tmp_path, served, monkeypatch, code="1", outcome="none")
    _record(session_dir, ended=True)
    tree.make_repository(served, dict(os.environ), owed=True)  # a resume that was killed before the tree was laid in
    (served / "half.py").write_text("# half of a checkpoint\n")
    assert tree.unfinished(served)
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    assert not (served / "half.py").exists() and not tree.unfinished(served)
    assert _seen(session_dir, "restore-1.json")["owed"] == [tree.OWED]
    log = subprocess.run(["git", "-C", str(served), "log", "--format=%s"], capture_output=True, text=True, check=True)
    assert log.stdout.strip() == tree.FIRST_COMMIT


def test_a_campaign_with_no_checkpoint_yet_goes_on_from_the_tree_as_installed(
    tmp_path, served, environ, monkeypatch, capfd
):
    session_dir = _first_job(tmp_path, served, monkeypatch, code="1", outcome="none")
    engine_session = _record(session_dir, ended=True, checkpoint=False)
    capfd.readouterr()
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    assert "the campaign has no checkpoint yet: its tree is the tree as installed" in capfd.readouterr().out
    assert not list(engine_session.glob("restore-*.json")) and (served / ".git").is_dir()


def test_a_campaign_that_still_runs_elsewhere_with_no_hand_off_time_is_not_resumed(
    tmp_path, served, environ, monkeypatch, capfd
):
    session_dir = _first_job(tmp_path, served, monkeypatch, code="1", outcome="none")
    _record(session_dir, ended=False, age=30)
    assert optimize.main(["--resume-from", str(session_dir)]) == 2
    assert "still runs, in another job or another process" in capfd.readouterr().err
    assert not (served / ".git").exists() and not (session_dir / "engine" / "seen-2.json").exists()


def test_a_resume_where_the_campaign_s_commits_are_changes_nothing_in_the_tree(tmp_path, served, environ, monkeypatch):
    monkeypatch.setenv("STAND_IN_CODE", "75")
    monkeypatch.setenv("STAND_IN_OUTCOME", "handed_off")
    assert optimize.main(_argv(served)) == 75
    session_dir = session_of(tmp_path)
    (session_dir / "engine" / "session.json").write_text('{"baseline": 1000.0, "lessons": []}')
    engine_session = _record(session_dir, ended=True)
    monkeypatch.setenv("STAND_IN_CODE", "0")
    monkeypatch.setenv("STAND_IN_OUTCOME", "finished")
    assert optimize.main(["--resume-from", str(session_dir)]) == 0  # the same container: its repository is there
    assert not list(engine_session.glob("restore-*.json"))


# -- the engine's own word ---------------------------------------------------------------------------------------------


@pytest.mark.skipif(
    the_engine() is None, reason="no engine checkout here (HYPERLOOM_TEST_ENGINE_ROOT, or the submodule)"
)
def test_the_engine_s_own_check_takes_a_job_s_hand_off_time_and_its_successor(
    tmp_path, served, environ, suite, monkeypatch
):
    pytest.importorskip("yaml", reason="the engine needs pyyaml")
    real = the_engine()
    assert real is not None
    monkeypatch.setenv(engine.ENV_ROOT, str(real))
    model = tmp_path / "models" / "my-model"
    model.mkdir(parents=True)
    campaign = flags.campaign(
        flags.parse(
            ["-m", str(model), "--gpu-type", "testcard", "--framework", "vllm", "--framework-path", str(served)], {}
        ),
        {},
    )
    base = launch.resolve(campaign, {}, card=CARD)
    tree.make_repository(served, dict(os.environ))
    session_dir = tmp_path / "workspace" / "s"
    session.create(session_dir, base)
    path = config.write(
        config.build(campaign, base, session_dir=session_dir, engine_root=real, workspace=served, environ={}),
        session_dir,
    )
    job = jobs.flags({jobs.ENV_MINUTES: "225", jobs.ENV_SUCCESSOR: "true"})
    done = subprocess.run(
        engine.command(path, check=True, job=job), env=engine.environment(real, dict(os.environ)), capture_output=True, text=True, check=False
    )  # fmt: skip
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    held = json.loads((session_dir / "engine" / "launcher" / "config.json").read_text())
    assert held["component"]["handoff"]  # the engine took the hand-off time as its own


# -- a reader of a session in another container --------------------------------------------------------------------------


def test_a_reader_has_the_campaign_s_tree_laid_into_a_tree_as_installed(tmp_path, served, environ, monkeypatch):
    said: list[str] = []
    monkeypatch.setenv("STAND_IN_CODE", "1")
    monkeypatch.setenv("STAND_IN_OUTCOME", "none")
    assert optimize.main(_argv(served)) == 1
    session_dir = session_of(tmp_path)
    assert jobs.lay_in(session_dir, say=said.append) == jobs.THERE  # where the campaign ran: nothing to do

    shutil.rmtree(served / ".git")
    assert jobs.lay_in(session_dir, say=said.append) == jobs.AS_INSTALLED  # its campaign never ran
    assert not (served / ".git").exists() and said == []

    (session_dir / "engine" / "session.json").write_text('{"baseline": 1000.0, "lessons": []}')
    engine_session = _record(session_dir, ended=True, handed_over=True)
    (engine_session / "launcher" / "handover.json").write_text("{}")
    assert jobs.lay_in(session_dir, say=said.append) == jobs.LAID_IN
    # A hand-over that waits is the next job's: a reader takes the latest checkpoint and leaves the hand-over.
    assert (engine_session / "launcher" / "handover.json").exists()
    restored = _seen(session_dir, "restore-1.json")
    assert (
        restored["repository"] and restored["owed"] == [tree.OWED] and restored["git"]["GIT_AUTHOR_NAME"] == "Hyperloom"
    )
    assert (served / "laid_in.py").is_file() and not tree.unfinished(served)
    assert "restore laid the checkpoint in" in (session_dir / "optimizer_runs" / "lay-in.log").read_text()
    assert said[-1] == f"the session's latest checkpoint is laid into {served}"
    assert jobs.lay_in(session_dir, say=said.append) == jobs.THERE


def test_a_reader_is_refused_while_the_campaign_runs_and_when_the_checkpoint_is_not_laid_in(
    tmp_path, served, environ, monkeypatch
):
    session_dir = _first_job(tmp_path, served, monkeypatch, code="1", outcome="none")
    _record(session_dir, ended=False, until=time.time() + 600, age=30)
    with pytest.raises(Refused, match="still runs: its tree is laid in here once it has ended or handed over"):
        jobs.lay_in(session_dir, say=lambda text: None)
    assert not (served / ".git").exists()

    _record(session_dir, ended=True)
    monkeypatch.setenv("STAND_IN_RESTORE_CODE", "2")
    with pytest.raises(Refused, match="was not laid into"):
        jobs.lay_in(session_dir, say=lambda text: None)
    assert not (served / ".git").exists()
    with pytest.raises(Refused, match="holds no session of Hyperloom 2.0"):
        jobs.lay_in(tmp_path / "nowhere")


# -- the campaign's time ------------------------------------------------------------------------------------------------


def _launches(session_dir: Path, *spans, first: float) -> Path:
    """The engine's record of launches that each ran from ``start`` to ``end`` (epoch seconds; ``None``: no end)."""
    engine_session = session_dir / "engine"
    (engine_session / "launcher").mkdir(parents=True, exist_ok=True)
    launches = [
        {"n": n, "started": _stamp(start), "ended": _stamp(end) if end else None}
        for n, (start, end) in enumerate(spans, 1)
    ]
    (engine_session / "launcher" / "launcher.json").write_text(json.dumps({"launches": launches, "commands": []}))
    (engine_session / "component.json").write_text(json.dumps({"first_start": first}))
    return engine_session


def test_a_campaign_s_time_is_the_time_it_ran_not_the_time_since_it_began(tmp_path):
    now = 1_800_000_000.0
    engine_session = _launches(tmp_path, (now - 90_000, now - 86_400), (now - 7_200, None), first=now - 90_000)
    (engine_session / "heartbeat.json").write_text(json.dumps({"epoch": now - 5_400}))  # the killed launch's last word
    assert jobs.first_start(engine_session) == now - 90_000
    assert jobs.ran_s(engine_session) == 3_600 + 1_800  # an hour, then half an hour before it was killed
    words, ran, left = jobs.time_flags(engine_session, 2 * 3600.0, now)
    # Two hours of budget, an hour and a half run: half an hour is left, from now, by the engine's count from the start.
    assert (ran, left) == (5_400.0, 1_800.0) and words == ["--minutes", f"{(90_000 + 1_800) / 60:.2f}"]
    assert jobs.time_flags(engine_session, 3600.0, now)[2] == 0.0  # a budget that is spent has nothing left
    assert jobs.time_flags(tmp_path / "nowhere", 3600.0, now) == ([], 0.0, 3600.0)  # never started: the config's own


def test_a_resume_gives_the_engine_what_is_left_of_the_time_the_campaign_runs(
    tmp_path, served, environ, monkeypatch, capfd
):
    monkeypatch.setenv("STAND_IN_CODE", "1")
    monkeypatch.setenv("STAND_IN_OUTCOME", "none")
    assert optimize.main(_argv(served, "--max-hours", "2")) == 1
    session_dir = session_of(tmp_path)
    assert "--minutes" not in _seen(session_dir, "seen-1.json")["argv"]  # a new campaign runs on its config's time
    now = time.time()
    _launches(session_dir, (now - 86_400, now - 86_400 + 3_000), first=now - 86_400)  # 50 minutes, a day ago
    monkeypatch.setenv("STAND_IN_CODE", "0")
    monkeypatch.setenv("STAND_IN_OUTCOME", "finished")
    capfd.readouterr()
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    given = _seen(session_dir, "seen-2.json")["argv"]
    minutes = float(given[given.index("--minutes") + 1])
    assert (86_400 + 4_200) / 60 - 0.2 <= minutes <= (86_400 + 4_200) / 60 + 0.2  # 70 minutes are left, from now
    assert (
        "the campaign has run 0.8 of its 2 hours: 1.2 are left, counted in the time it runs" in capfd.readouterr().out
    )

    # More time is a grant the manifest keeps, and a later resume counts it too.
    assert optimize.main(["--resume-from", str(session_dir), "--extend-hours", "3"]) == 0
    given = _seen(session_dir, "seen-3.json")["argv"]
    assert abs(float(given[given.index("--minutes") + 1]) - (86_400 + 4_200 + 10_800) / 60) < 0.3
    assert [grant["hours"] for grant in json.loads((session_dir / "manifest.json").read_text())["extended"]] == [3.0]
    assert "of its 5 hours (3 of them given since)" in capfd.readouterr().out
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    given = _seen(session_dir, "seen-4.json")["argv"]
    assert abs(float(given[given.index("--minutes") + 1]) - (86_400 + 4_200 + 10_800) / 60) < 0.3


def test_more_hours_are_for_a_resume(tmp_path, served, environ, capfd):
    assert optimize.main(_argv(served, "--extend-hours", "2")) == 2
    assert "--extend-hours gives a resumed campaign more time: give it with --resume-from" in capfd.readouterr().err
    assert not (tmp_path / "workspace").exists()


def test_a_reader_is_told_when_the_tree_is_not_the_one_its_session_kept(tmp_path, served, environ):
    """One container, one framework tree, two sessions: the tree is the last campaign's, whichever session is read."""

    def git(*args):
        return subprocess.run(["git", "-C", str(served), *args], capture_output=True, text=True, check=True, env={
            **os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
        }).stdout.strip()  # fmt: skip

    assert optimize.main(_argv(served)) == 0
    session_dir = session_of(tmp_path)
    assert jobs.not_the_kept_tree(session_dir, served) == ""  # the stand-in engine named no kept commit
    (served / "kept.py").write_text("# what this session's campaign kept\n")
    git("add", "-A")
    git("commit", "-q", "-m", "KEEP")
    kept = git("rev-parse", "HEAD")
    (session_dir / "engine" / "kept.json").write_text(json.dumps({"workspace": kept}))
    assert jobs.kept_commit(session_dir / "engine") == kept and jobs.not_the_kept_tree(session_dir, served) == ""

    # A change that was not kept, put back by a commit of the engine's own: another commit, the same tree.
    (served / "tried.py").write_text("# tried\n")
    git("add", "-A")
    git("commit", "-q", "-m", "tried")
    git("rm", "-q", "tried.py")
    git("commit", "-q", "-m", "back to the kept tree")
    assert git("rev-parse", "HEAD") != kept and jobs.not_the_kept_tree(session_dir, served) == ""

    # Another campaign has run on the tree since.
    (served / "other.py").write_text("# another session's change\n")
    git("add", "-A")
    git("commit", "-q", "-m", "another campaign's KEEP")
    assert "another campaign has run on it since" in jobs.not_the_kept_tree(session_dir, served)
    # The tree was made again: the kept commit is not in its repository.
    shutil.rmtree(served / ".git")
    tree.make_repository(served, dict(os.environ))
    assert "does not have the commit this session's campaign last kept" in jobs.not_the_kept_tree(session_dir, served)


def test_an_engine_killed_before_it_laid_the_tree_in_leaves_a_repository_the_next_resume_makes_again(
    tmp_path, served, environ, monkeypatch, capfd
):
    """A handed-over campaign's tree is the engine's to lay in at its start. An engine killed between its fetch of
    the campaign's commits and its reset leaves a repository on the tree as installed: it stays marked as
    unfinished, so the next resume takes it apart and starts from the tree as installed again."""
    session_dir = _first_job(tmp_path, served, monkeypatch)
    engine_session = _record(session_dir, ended=True, handed_over=True)
    (engine_session / "launcher" / "handover.json").write_text("{}")
    assert optimize.main(["--resume-from", str(session_dir)]) == 0  # this stand-in lays nothing in
    mark = served / ".git" / tree.OWED
    assert mark.read_text().strip() == tree.head(served) and not tree.laid_in(served) and tree.unfinished(served)
    made = tree.head(served)
    capfd.readouterr()

    monkeypatch.setenv("STAND_IN_LAYS_IN", "1")
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    out = capfd.readouterr().out
    assert "is as installed: the campaign ran in another container. Made it a git repository again" in out
    assert not mark.exists() and tree.laid_in(served) and tree.head(served) != made
    log = subprocess.run(["git", "-C", str(served), "log", "--format=%s"], capture_output=True, text=True, check=True)
    assert log.stdout.splitlines() == ["the campaign's tree", tree.FIRST_COMMIT]


def test_a_reader_does_not_take_apart_the_repository_of_a_campaign_that_runs(tmp_path, served, environ, monkeypatch):
    """Between a resume's making of the repository and the engine's laying of the tree in, the repository is marked
    as unfinished: a sweep or a reading started in that moment refuses, and leaves the tree alone."""
    session_dir = _first_job(tmp_path, served, monkeypatch)
    _record(session_dir, ended=False, until=time.time() + 3600, age=5)  # a job of the campaign runs
    tree.make_repository(served, dict(os.environ), owed=True)
    with pytest.raises(Refused, match="this session's campaign still runs"):
        jobs.lay_in(session_dir)
    assert tree.unfinished(served) and (served / ".git").is_dir()


def test_a_job_s_minutes_are_given_on_as_a_time_to_what_follows_the_campaign(tmp_path, served, environ, monkeypatch):
    """Minutes count from a process's own start. The flow after a campaign starts hours into the job, each step a
    process of its own: it must be told the job's end as a time, or it would count the minutes again from there."""
    from hyperloom.workflow import after

    given = {"A": "1", jobs.ENV_MINUTES: "30"}
    made = jobs.flags(given, now=1_000.0)
    assert made == ["--until", "2800"]
    assert jobs.as_a_time(given, made) == {"A": "1", jobs.ENV_UNTIL: "2800"}
    timed = {"A": "1", jobs.ENV_UNTIL: "5000"}
    assert jobs.as_a_time(timed, jobs.flags(timed)) is timed and jobs.as_a_time({"A": "1"}, []) == {"A": "1"}

    seen = {}

    def flow(session_dir, listed, *, environ=None, **_):
        seen.update(environ or {})
        return after.Followed(exit_code=0)

    monkeypatch.setattr(after, "after", flow)
    monkeypatch.setenv(jobs.ENV_MINUTES, "30")
    began = time.time()
    assert optimize.main(_argv(served, "--enable-conc-sweep")) == 0
    assert jobs.ENV_MINUTES not in seen
    assert began + 1795 <= float(seen[jobs.ENV_UNTIL]) <= time.time() + 1800
