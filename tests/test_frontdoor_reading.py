# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A reading: one measured round of a session's tree with one of its launches, and a pair of them."""

from __future__ import annotations

import json
import shutil
import subprocess
import time

import pytest

from frontdoor_run import argv as _argv
from hyperloom.frontdoor import api, bench, reading


def _git(tree, *args):
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, check=True).stdout.strip()


def _no_repository(tree):
    """Take the tree's repository away, as another container of the same image has it. Git may still be tidying
    the repository in the background after a commit (a lock that comes and goes), so the removal is tried again."""
    for _ in range(40):
        try:
            shutil.rmtree(tree / ".git")
            return
        except OSError:  # a file git's housekeeping made or took away under the removal
            time.sleep(0.05)
    shutil.rmtree(tree / ".git")


@pytest.fixture
def session_dir(tmp_path, served, environ, monkeypatch):
    """The session of a campaign that kept one change: a server flag, an environment variable and a source commit."""
    run = api.campaign(_argv(served, "--conc", "8", "--extra-env", "A=1"))
    assert run.finished
    (run.session_dir / "engine" / "workspace_config.json").write_text(json.dumps({"workspace_config": {
        "server_flags": "--base-flag 1 --max-num-seqs 128 --kv-cache-dtype fp8",
        "server_env": {"BASE": "1", "A": "2", "NEW": "x", "ISL": "1024", "OSL": "1024", "NUM_GPUS": "1"},
    }}))  # fmt: skip
    (served / "__init__.py").write_text("# the framework, changed\n")
    _git(served, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "iter-1: a change")
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")
    return run.session_dir


@pytest.fixture
def rounds(monkeypatch):
    """Stands in for a round of the suite: records each round's config and the tree it ran on, and answers with a
    report whose throughput is 1000 for each word of the candidate's added args, plus 1000."""
    seen = []

    def run_round(config, run_dir, log, environ):
        document = json.loads(config.read_text())
        seen.append(document)
        run_dir.mkdir()
        added = len(document["server"]["candidate"]["args"]["add"])
        report = {
            "run_status": "completed",
            "fixed": {
                "output_throughput": 1000.0 + 1000.0 * added,
                "tpot_p90_ms": 10.0,
                "completed_requests": 40,
                "requested_requests": 40,
                "ttft_mean_ms": 400.0,
            },
        }
        (run_dir / "report.json").write_text(json.dumps(report))
        return 0

    monkeypatch.setattr(bench, "run_round", run_round)
    return seen


def test_what_turns_one_launch_into_another_is_what_to_take_out_and_what_to_add():
    assert reading.delta(["--a", "1", "--b", "--c", "x", "y"], ["--a", "2", "--c", "x", "y", "--d=3"]) == {
        "add": ["--a", "2", "--d=3"], "remove": ["--a", "--b"],
    }  # fmt: skip
    # Of a flag given twice the server reads the last, so the last is what is compared.
    assert reading.delta(["--m", "0.95"], ["--m", "0.95", "--m", "0.90"]) == {"add": ["--m", "0.90"], "remove": ["--m"]}
    assert reading.delta(["--a", "1"], ["--a", "1"]) == {"add": [], "remove": []}
    assert reading.env_delta({"A": "1", "B": "2"}, {"A": "1", "B": "3", "C": "4"}) == {
        "set": {"B": "3", "C": "4"},
        "unset": [],
    }
    assert reading.env_delta({"A": "1"}, {}) == {"set": {}, "unset": ["A"]}


def test_a_reading_of_the_kept_launch_boots_its_own_server_with_the_launch_as_layers(session_dir, served, rounds):
    got = api.reading(session_dir)
    assert (got.exit_code, got.measured, got.refused) == (0, True, ())
    (config,) = rounds
    assert config["lifecycle"] == {"mode": "own", "pid_dir": None}
    assert config["server"]["base"]["path"] == str(session_dir / "base_launch.json")
    # What the command line added to the base launch, and what the campaign kept on top of that.
    assert config["server"]["user"] == {
        "args": {"add": ["--max-num-seqs", "256"], "remove": []},
        "env": {"set": {"A": "1"}, "unset": []},
    }
    assert config["server"]["candidate"] == {
        "args": {"add": ["--max-num-seqs", "128", "--kv-cache-dtype", "fp8"], "remove": ["--max-num-seqs"]},
        "env": {"set": {"A": "2", "NEW": "x"}, "unset": []},
    }
    assert (config["fixed"]["concurrency"], config["fixed"]["isl"], config["fixed"]["num_prompts"]) == (8, 1024, 40)
    assert got.of == {"launch": "kept", "tree": _git(served, "rev-parse", "HEAD"), "conc": 8, "isl": 1024, "osl": 1024}
    assert got.output_throughput == 5000.0 and got.figures["ttft_mean_ms"] == 400.0
    assert got.run_dir.parent == session_dir / "readings" and (got.run_dir / "bench.json").is_file()
    assert json.loads((got.run_dir / "reading.json").read_text())["of"]["launch"] == "kept"


def test_a_reading_of_the_start_launch_has_no_candidate_and_another_point_is_taken(session_dir, rounds):
    got = api.reading(session_dir, launch="start", conc=64, isl=512, osl=512)
    (config,) = rounds
    assert config["server"]["candidate"] == {"args": {"add": [], "remove": []}, "env": {"set": {}, "unset": []}}
    assert (
        config["fixed"]["concurrency"],
        config["fixed"]["isl"],
        config["fixed"]["osl"],
        config["fixed"]["num_prompts"],
    ) == (64, 512, 512, 640)
    assert got.output_throughput == 1000.0 and got.of["conc"] == 64


def test_a_variant_of_the_caller_s_own_goes_on_top_of_the_launch(session_dir, rounds):
    got = api.reading(
        session_dir, launch="start", server_args="--max-num-seqs 16 --new-flag", extra_env={"A": "9", "V": "1"}
    )
    assert rounds[0]["server"]["candidate"] == {
        "args": {"add": ["--max-num-seqs", "16", "--new-flag"], "remove": ["--max-num-seqs"]},
        "env": {"set": {"A": "9", "V": "1"}, "unset": []},
    }
    assert got.of["server_args"] == "--max-num-seqs 16 --new-flag" and got.of["extra_env"] == ["A", "V"]
    api.reading(session_dir, server_args="--kv-cache-dtype auto")  # on top of the kept launch: the variant's value wins
    assert rounds[1]["server"]["candidate"]["args"] == {
        "add": ["--max-num-seqs", "128", "--kv-cache-dtype", "auto"], "remove": ["--max-num-seqs"],
    }  # fmt: skip
    assert "CUDA_VISIBLE_DEVICES" in api.reading(session_dir, extra_env={"CUDA_VISIBLE_DEVICES": "1"}).refused[0]
    assert "server_args" not in api.reading(session_dir).of


def test_the_tree_goes_with_the_launch_unless_it_is_named(session_dir, served, monkeypatch):
    """Where a campaign has run, the served tree is what it left: a reading of the start launch is of the tree before."""
    head, first = _git(served, "rev-parse", "HEAD"), _git(served, "rev-list", "--max-parents=0", "HEAD")
    during = []
    monkeypatch.setattr(
        bench, "run_round", lambda config, run_dir, log, environ: during.append(_git(served, "rev-parse", "HEAD")) or 1
    )
    assert api.reading(session_dir, launch="start").of["tree"] == first
    assert api.reading(session_dir, launch="kept").of["tree"] == head
    assert api.reading(session_dir, launch="start", tree="standing").of["tree"] == head
    assert api.reading(session_dir, launch="kept", tree="first").of["tree"] == first
    assert during == [first, head, head, first] and _git(served, "rev-parse", "HEAD") == head


def test_first_is_the_tree_the_session_began_on_not_the_root_of_a_repository_that_was_there(
    tmp_path, served, environ, rounds
):
    """A framework served from a source checkout has a history of its own before any campaign."""
    _git(served, "init", "-q")
    for number in (1, 2):
        (served / "__init__.py").write_text(f"# the framework, its own commit {number}\n")
        _git(served, "add", "__init__.py")
        _git(served, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", f"its own {number}")
    began_on = _git(served, "rev-parse", "HEAD")
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")
    made = api.prepare(_argv(served))
    assert json.loads((made.session_dir / "manifest.json").read_text())["tree_commit"] == began_on
    (served / "__init__.py").write_text("# the framework, changed by a campaign\n")
    _git(served, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "iter-1: a change")
    got = api.reading(made.session_dir, launch="start")
    assert got.of["tree"] == began_on != _git(served, "rev-list", "--max-parents=0", "HEAD")


def test_a_tree_as_installed_is_the_tree_a_session_began_on(session_dir, served, rounds):
    """As in another container of the same image: no repository, and nothing to check out."""
    _no_repository(served)
    assert api.reading(session_dir, launch="start").of["tree"] == ""
    assert api.reading(session_dir, launch="kept", tree="standing").of["tree"] == ""
    assert "is no git repository here" in api.reading(session_dir, tree="abc1234").refused[0]
    assert len(rounds) == 2


def test_a_reading_at_another_concurrency_can_take_the_launch_the_source_publishes_for_it(session_dir, rounds):
    path = session_dir / "base_launch.json"
    base = json.loads(path.read_text())
    wide = [*base["args"], "--max-num-seqs", "512", "--wide"]
    wide[wide.index("--base-flag") + 1] = "2"
    base["point"] = {**(base.get("point") or {}), "source_concs": [4, 8, 32], "source_launches": [
        {"conc": 8, "args": base["args"], "env": base["env"]},
        {"conc": 32, "args": wide, "env": {**base["env"], "WIDE": "1"}},
    ]}  # fmt: skip
    path.write_text(json.dumps(base))
    assert reading.point_launches(base) == "source" and reading.source_launch(base, 4)["conc"] == 8
    assert reading.source_launch(base, 16)["conc"] == 32 and reading.source_launch(base, 64)["conc"] == 32

    # unless asked, a reading at another concurrency is of the session's own launch
    session_s = api.reading(session_dir, conc=32)
    assert rounds[-1]["server"]["user"]["args"] == {"add": ["--max-num-seqs", "256"], "remove": []}
    assert "point_launch" not in session_s.of

    got = api.reading(session_dir, conc=32, point_launch="source")
    server = rounds[-1]["server"]
    # the source's launch at 32 where the base's own stood; the operator's flag wins over the source's value
    assert server["user"] == {
        "args": {"add": ["--base-flag", "2", "--max-num-seqs", "256", "--wide"], "remove": ["--base-flag"]},
        "env": {"set": {"WIDE": "1", "A": "1"}, "unset": []},
    }
    # and what the campaign kept is the change it was
    assert server["candidate"] == {
        "args": {"add": ["--max-num-seqs", "128", "--kv-cache-dtype", "fp8"], "remove": ["--max-num-seqs"]},
        "env": {"set": {"A": "2", "NEW": "x"}, "unset": []},
    }
    assert got.of["point_launch"] == "source" and got.of["conc"] == 32

    # at 4 the source publishes none: the nearest higher one, which is the base's own
    api.reading(session_dir, conc=4, point_launch="source")
    assert rounds[-1]["server"]["user"]["args"] == {"add": ["--max-num-seqs", "256"], "remove": []}
    assert "`session` or `source`" in api.reading(session_dir, point_launch="recipe").refused[0]


def test_a_base_whose_source_publishes_no_launch_for_each_concurrency_is_read_with_the_session_s(session_dir, rounds):
    base = json.loads((session_dir / "base_launch.json").read_text())
    assert reading.point_launches(base) == "session" and reading.source_launch(base, 32) is None
    got = api.reading(session_dir, conc=32, point_launch="source")
    assert rounds[-1]["server"]["user"]["args"] == {"add": ["--max-num-seqs", "256"], "remove": []}
    assert got.measured and "point_launch" not in got.of


def test_a_reading_of_the_kept_launch_is_refused_on_a_tree_another_campaign_has_changed(session_dir, served, rounds):
    """One container, one framework tree, two sessions: the tree is the last campaign's, whichever is read."""
    kept = _git(served, "rev-parse", "HEAD")
    (session_dir / "engine" / "kept.json").write_text(json.dumps({"workspace": kept}))
    assert api.reading(session_dir).measured  # the tree is the one this session's campaign kept

    (served / "__init__.py").write_text("# another campaign's change\n")
    _git(served, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "another campaign")
    got = api.reading(session_dir)
    assert got.exit_code == 2 and "is not the tree this session's campaign last kept" in got.refused[0]
    assert 'tree="standing"' in got.refused[1] and len(rounds) == 1
    # the tree it began on is still its own, and the tree as it stands may be asked for by name
    assert api.reading(session_dir, launch="start").measured
    assert api.reading(session_dir, tree="standing").of["tree"] == _git(served, "rev-parse", "HEAD")
    assert api.reading(session_dir, tree=kept).of["tree"] == kept

    (session_dir / "engine" / "kept.json").write_text(json.dumps({"workspace": "0" * 40}))
    assert "does not have the commit this session's campaign last kept" in api.reading(session_dir).refused[0]


def _ran(session_dir):
    """What the engine left of a campaign that ran and ended: its launcher's record and a checkpoint."""
    engine_session, now = session_dir / "engine", time.time()
    stamp = lambda at: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(at))  # noqa: E731
    (engine_session / "session.json").write_text('{"lessons": []}')
    launch = {"n": 1, "started": stamp(now - 7200), "ended": stamp(now - 60)}
    (engine_session / "launcher").mkdir(parents=True, exist_ok=True)
    (engine_session / "launcher" / "launcher.json").write_text(json.dumps({"launches": [launch], "commands": []}))
    (engine_session / "checkpoints").mkdir(exist_ok=True)
    (engine_session / "checkpoints" / "LATEST").write_text("3\n")


def test_in_another_container_a_reading_of_the_kept_tree_has_it_laid_in_first(session_dir, served, rounds, monkeypatch):
    """The tree as installed and a campaign that ran: the first tree is read as it is, the kept one is laid in."""
    _no_repository(served)
    _ran(session_dir)
    assert api.reading(session_dir, launch="start").measured
    assert not (served / ".git").exists() and not (served / "laid_in.py").exists()

    monkeypatch.setenv("STAND_IN_RESTORE_CODE", "2")
    got = api.reading(session_dir)
    assert got.exit_code == 2 and "was not laid into" in got.refused[0] and not (served / ".git").exists()
    assert len(rounds) == 1

    monkeypatch.setenv("STAND_IN_RESTORE_CODE", "0")
    got = api.reading(session_dir)
    assert got.measured and (served / "laid_in.py").is_file()
    assert got.of["tree"] == _git(served, "rev-parse", "HEAD") and len(rounds) == 2


def test_a_reading_of_another_commit_checks_it_out_and_puts_the_tree_back(session_dir, served, monkeypatch):
    head, first = _git(served, "rev-parse", "HEAD"), _git(served, "rev-list", "--max-parents=0", "HEAD")
    during = []

    def run_round(config, run_dir, log, environ):
        during.append((_git(served, "rev-parse", "HEAD"), (served / "__init__.py").read_text()))
        return 1

    monkeypatch.setattr(bench, "run_round", run_round)
    got = api.reading(session_dir, launch="start", tree="first")
    assert during == [(first, "# the framework\n")] and got.of["tree"] == first
    assert (
        _git(served, "rev-parse", "HEAD") == head
        and (served / "__init__.py").read_text() == "# the framework, changed\n"
    )
    assert got.exit_code == 1 and not got.measured and got.output_throughput is None
    assert got.figures["status"].startswith("failed: ")


def test_a_pair_is_the_start_on_the_first_tree_then_the_kept_on_the_tree_as_it_stands(session_dir, served, rounds):
    both = api.pair(session_dir)
    assert [config["server"]["candidate"]["args"]["add"] for config in rounds] == [
        [],
        ["--max-num-seqs", "128", "--kv-cache-dtype", "fp8"],
    ]
    assert (both.base.of["launch"], both.candidate.of["launch"]) == ("start", "kept")
    assert both.base.of["tree"] == _git(served, "rev-list", "--max-parents=0", "HEAD")
    assert both.candidate.of["tree"] == _git(served, "rev-parse", "HEAD")
    assert (both.base.output_throughput, both.candidate.output_throughput, both.gain_pct) == (1000.0, 5000.0, 400.0)
    assert len(list((session_dir / "readings").iterdir())) == 2


def test_a_reading_that_cannot_be_made_is_refused_with_its_lines(session_dir, served, tmp_path, rounds, monkeypatch):
    assert api.reading(tmp_path / "nowhere").refused == (f"{tmp_path / 'nowhere'} holds no Hyperloom 2.0 session",)
    assert "not 'best'" in api.reading(session_dir, launch="best").refused[0]
    assert "has no commit 'nope'" in api.reading(session_dir, tree="nope").refused[0]
    (served / "__init__.py").write_text("# not committed\n")
    assert "changes that are not committed" in api.reading(session_dir, tree="first").refused[0]
    _git(served, "checkout", "-q", "--", "__init__.py")
    (tmp_path / "workspace" / "runtime" / "tool-cache" / "staging_manifest.json").unlink()
    refused = api.reading(session_dir)
    assert refused.exit_code == 2 and "none are staged" in refused.refused[0] and refused.run_dir is None
    assert rounds == [] and api.pair(session_dir).gain_pct is None


def test_a_prepared_session_takes_readings_before_any_campaign_and_a_campaign_after(tmp_path, served, environ, rounds):
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")
    made = api.prepare(_argv(served, "--conc", "8"))
    assert (made.exit_code, made.refused) == (0, ()) and api.has_session(made.session_dir)
    assert not (made.session_dir / "engine").exists() and made.result() is None and made.lessons() == []
    assert (made.session_dir / "base_launch.json").is_file() and (made.session_dir / "engine_config.json").is_file()

    control = api.reading(made.session_dir, launch="start")
    variant = api.reading(made.session_dir, launch="start", server_args="--max-num-seqs 16")
    kept = api.reading(made.session_dir)  # nothing was kept: the start launch
    assert control.measured and variant.measured and kept.measured
    assert [config["server"]["candidate"]["args"]["add"] for config in rounds] == [[], ["--max-num-seqs", "16"], []]

    run = api.campaign(["--resume-from", str(made.session_dir)])
    assert (
        run.finished and run.session_dir == made.session_dir and (made.session_dir / "engine" / "exit.json").is_file()
    )
    assert api.prepare(["--resume-from", str(made.session_dir)]).refused == (
        "a session is prepared once: --resume-from names one that is made already",
    )
    assert api.prepare(_argv(served, "--quantize", "int8")).exit_code == 2


def test_a_prepared_session_resumed_where_the_tree_is_as_installed_gets_its_repository_there(
    tmp_path, served, environ, capfd
):
    """As in another container of the same image: the same path, the tree as installed, no repository."""
    made = api.prepare(_argv(served))
    _no_repository(served)
    run = api.campaign(["--resume-from", str(made.session_dir)])
    assert run.finished and (served / ".git").is_dir()
    assert _git(served, "log", "--format=%s") == "The tree as it was before the campaign"
    assert "was not a git repository" in capfd.readouterr().out


def test_a_session_resumed_where_its_served_tree_is_not_is_refused(tmp_path, served, environ, monkeypatch):
    """A resume where the tree is as installed is in ``test_frontdoor_jobs.py``."""
    import shutil

    monkeypatch.setenv("STAND_IN_CODE", "1")
    monkeypatch.setenv("STAND_IN_OUTCOME", "none")
    first = api.campaign(_argv(served))
    shutil.rmtree(served)
    assert "is not here" in api.campaign(["--resume-from", str(first.session_dir)]).refused[0]


def test_the_suite_s_own_contract_takes_a_reading_s_config(session_dir, rounds):
    pytest.importorskip("yaml", reason="inference_suite needs PyYAML")
    from inference_suite.contracts import SuiteConfig

    api.reading(session_dir)
    parsed = SuiteConfig.from_document(rounds[0]).to_document()
    assert parsed["lifecycle"]["mode"] == "own"
    assert parsed["server"]["candidate"]["args"]["remove"] == ["--max-num-seqs"]
