# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The iteration commands a launcher drives (arbor/cli/iterate.py ``begin``, ``gate`` and their dispatch) on a real
@host git workspace and the real gate, with the campaign and the gate's measurement as stand-ins; and the launcher's
small pieces beside them: the payload schema's ``write`` and command (arbor/cli/payload.py), who ran a command
(arbor/cli/caller.py ``_user``, ``who``), and the lines a person types at the launcher's review (arbor/launcher/ask.py).
The loop's tests reach ``begin`` and ``gate`` through whole iterations; this file holds their own branches."""

from __future__ import annotations

import argparse
import io
import json
import queue
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import directions
from arbor.cli import caller
from arbor import outcome as oc
from arbor.cli import iterate, payload
from arbor.execute import workspace
from arbor.execute.workspace import HOST
from arbor.launcher import ask
from arbor.measure.gate import Kept, Reading, run_gate
from arbor.state import CampaignState

OBJ = {
    "kind": "maximize_perf",
    "metric": "tput",
    "direction": "max",
    "measurement": {"threshold_rel": 1.01, "noise_band_pct": 1.0},
}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


# ── gate ─────────────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def gated(tmp_path, monkeypatch):
    """A workspace with a template commit, a session whose bar is 100, and a gate that reads ``bench``."""
    ws = tmp_path / "ws"
    (ws / "arbor").mkdir(parents=True)
    _git(ws, "init", "-q")
    _git(ws, "config", "user.email", "t@t")
    _git(ws, "config", "user.name", "t")
    (ws / "serve.py").write_text("x = 1\n")
    (ws / "arbor" / "config.json").write_text("{}\n")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "template")
    session = tmp_path / "s"
    (session / "iter_3").mkdir(parents=True)
    CampaignState(best_metric=100.0, metric_name="tput").save(session / "session.json")
    monkeypatch.setattr(
        iterate, "_load", lambda config: (SimpleNamespace(pack=SimpleNamespace(objective=OBJ)), tmp_path)
    )
    w = SimpleNamespace(ws=ws, session=session, marks=[], bench={"tput": 110.0, "status": "ok"}, asked=[])
    monkeypatch.setattr(iterate, "_trace_mark", lambda root, args: w.marks.append(args))

    def full_gate(campaign, state, sd, it, reported_metric=None):
        w.asked.append(reported_metric)
        return run_gate(OBJ, Reading(w.bench, {"passed": True}, True), Kept(state.best_metric))

    monkeypatch.setattr("arbor.measure.runner.run_full_gate", full_gate)

    def gate(change="faster", n=3, reported=None) -> dict:
        args = argparse.Namespace(
            config="c.json",
            session_dir=str(session),
            container=HOST,
            workspace=str(ws),
            iter=n,
            change=change,
            reported_metric=reported,
        )
        assert iterate.cmd_gate(args) == 0
        return CampaignState.load(session / "session.json").lessons[-1]

    w.gate = gate
    return w


def test_a_gain_is_committed_kept_and_its_patch_archived(gated, capsys):
    (gated.ws / "serve.py").write_text("x = 2\n")
    row = gated.gate(reported=110.0)
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out == {"decision": "KEEP", "metric_value": 110.0, "delta_pct": 10.0, "reason": out["reason"], "best": 110.0}
    assert row["decision"] == "KEEP" and (row["cause"], row["by"]) == ("judged", "nobody")
    assert _git(gated.ws, "log", "-1", "--format=%s") == "iter-3: faster" and gated.asked == [110.0]
    assert "x = 2" in (gated.session / "iter_3" / "patch.diff").read_text()
    assert gated.marks[-1][:6] == ["gate", "--iter", "3", "--decision", "KEEP", "--metric-value"]


def test_a_loss_is_reverted_and_its_patch_kept_for_after_the_node(gated, capsys):
    (gated.ws / "serve.py").write_text("x = 3\n")
    gated.bench["tput"] = 99.0
    row = gated.gate()
    assert row["decision"] == "REVERT" and json.loads(capsys.readouterr().out.splitlines()[-1])["best"] == 100.0
    assert (gated.ws / "serve.py").read_text() == "x = 1\n"
    assert _git(gated.ws, "log", "-1", "--format=%s") == 'Revert "iter-3: faster"'
    assert "x = 3" in (gated.session / "iter_3" / "rejected.patch").read_text()


def test_no_change_and_no_commit_of_the_iteration_is_a_revert_with_no_candidate(gated, capsys):
    row = gated.gate()
    assert (row["decision"], row["cause"], row["by"]) == ("REVERT", "no_change", "nobody")
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {
        "decision": "REVERT",
        "metric_value": 0.0,
        "delta_pct": 0.0,
        "reason": "no changes",
        "best": 100.0,
    }
    assert gated.asked == [] and _git(gated.ws, "log", "-1", "--format=%s") == "template", "nothing measured"


def test_an_agent_that_committed_for_this_iteration_is_gated_on_its_commit(gated, capsys):
    (gated.ws / "serve.py").write_text("x = 2\n")
    _git(gated.ws, "commit", "-qam", "iter-3: the agent's own")
    row = gated.gate()
    assert row["decision"] == "KEEP" and "[arbor] Agent committed: iter-3: the agent's own" in capsys.readouterr().err
    assert _git(gated.ws, "log", "-2", "--format=%s").splitlines() == ["iter-3: faster", "iter-3: the agent's own"]


def test_an_edit_outside_the_workspace_is_reverted_before_any_measurement(gated, monkeypatch, capsys):
    (gated.ws / "serve.py").write_text("x = 2\n")
    monkeypatch.setattr(workspace, "changed_files", lambda container, ws: ["serve.py", "../elsewhere.py"])
    row = gated.gate()
    assert row["decision"] == "REVERT" and row["reason"] == "scope violation — edits outside workspace: ../elsewhere.py"
    assert (row["cause"], row["by"]) == ("rule", "change") and gated.asked == []
    assert (gated.ws / "serve.py").read_text() == "x = 1\n"


def test_a_gate_that_raises_leaves_a_clean_workspace_and_the_error_reaches_the_caller(gated, monkeypatch, capsys):
    (gated.ws / "serve.py").write_text("x = 2\n")

    def broken(*a, **k):
        raise ValueError("bench_output.json is a list")

    monkeypatch.setattr("arbor.measure.runner.run_full_gate", broken)
    with pytest.raises(ValueError, match="is a list"):
        gated.gate()
    assert (gated.ws / "serve.py").read_text() == "x = 1\n"
    assert "Gate error: bench_output.json is a list — reverting workspace" in capsys.readouterr().err
    monkeypatch.setattr(workspace, "revert", lambda *a: (_ for _ in ()).throw(RuntimeError("git is gone")))
    (gated.ws / "serve.py").write_text("x = 4\n")
    with pytest.raises(ValueError):
        gated.gate(n=4)
    assert "Revert also failed: git is gone" in capsys.readouterr().err


@pytest.mark.parametrize("streak,want", [(oc.HOLD, 2), (oc.PLUS, 3)])
def test_a_not_measured_gate_keeps_the_tree_and_holds_the_streak_only_when_its_outcome_says(
    gated, monkeypatch, streak, want
):
    state = CampaignState.load(gated.session / "session.json")
    state.invalid_streak = 2
    state.save(gated.session / "session.json")
    (gated.ws / "serve.py").write_text("x = 2\n")
    result = SimpleNamespace(
        decision="INVALID",
        verdict="NOT_MEASURED",
        metric_value=0.0,
        delta_pct=0.0,
        correctness_passed=False,
        reason="the validators moved",
        revert_tree=False,
        outcome=oc.Outcome(verdict=oc.NOT_MEASURED, cause="validator_moved", by=oc.HARNESS, streak=streak),
    )
    monkeypatch.setattr("arbor.measure.runner.run_full_gate", lambda *a, **k: result)
    row = gated.gate()
    assert row["decision"] == "INVALID" and row["reason"] == "the validators moved"
    assert CampaignState.load(gated.session / "session.json").invalid_streak == want
    assert _git(gated.ws, "log", "-1", "--format=%s") == "iter-3: faster", "the tree is not reverted"


# ── begin ────────────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def begun(tmp_path, monkeypatch):
    session = tmp_path / "s"
    session.mkdir()
    CampaignState(iteration=4, best_metric=100.0).save(session / "session.json")
    monkeypatch.setattr(iterate, "_load", lambda config: (SimpleNamespace(space={"levels": []}), tmp_path))
    marks: list = []
    monkeypatch.setattr(iterate, "_trace_mark", lambda root, args: marks.append(args))
    monkeypatch.setattr(directions, "start_tier", lambda campaign, state, levels: False)
    monkeypatch.setattr("arbor.pack.render_program", lambda campaign, state, root, escalation=None: "THE PROGRAM")

    def begin(moved, **flags):
        monkeypatch.setattr(directions, "advance", lambda campaign, state, sd: moved)
        args = argparse.Namespace(
            config="c.json",
            session_dir=str(session),
            iter=flags.get("iter"),
            branch_id=flags.get("branch_id"),
            tier=flags.get("tier"),
            hypothesis=flags.get("hypothesis"),
        )
        return iterate.cmd_begin(args)

    return SimpleNamespace(begin=begin, session=session, marks=marks)


@pytest.mark.parametrize(
    "moved,says",
    [
        ("stop", "Map: the campaign stops (map closed)"),
        ("hand_back", "every direction of the host's share is closed; the worker hands it back"),
        ("round_end", "Map: the round ends; its A/B runs before the next iteration"),
    ],
)
def test_a_map_that_stops_hands_back_or_ends_its_round_renders_no_program(begun, capsys, moved, says):
    (begun.session / "STOP").write_text("map closed\n")
    assert begun.begin(moved) == 0
    out, err = capsys.readouterr()
    assert out == "" and says in err and begun.marks == []


def test_a_stop_without_its_file_names_the_map_s_document(begun, capsys):
    assert begun.begin("stop") == 0 and "Map: the campaign stops (MAP_STOP.md)" in capsys.readouterr().err


def test_an_iteration_renders_its_program_and_marks_its_branch(begun, capsys):
    assert begun.begin("revisit", iter=5, branch_id="b2", tier="flags", hypothesis="batch 64") == 0
    out, err = capsys.readouterr()
    assert out == "THE PROGRAM\n"
    assert "every direction closed; this iteration is a revisit" in err and "iter=4 tier=" in err
    assert begun.marks == [
        ["branch", "--iter", "5", "--branch-id", "b2", "--tier", "flags", "--hypothesis", "batch 64"]
    ]


def test_an_escalation_is_saved_marked_and_said_before_the_program(begun, monkeypatch, capsys):
    applied = []
    monkeypatch.setattr(CampaignState, "check_escalation", lambda self, levels: "kernels")
    monkeypatch.setattr(CampaignState, "apply_escalation", lambda self, esc: applied.append(esc))
    assert begun.begin(None) == 0
    assert applied == ["kernels"] and begun.marks[0][0] == "escalation"
    assert begun.marks[0][1:4] == ["--iter", "4", "--null-streak"] and begun.marks[1] == ["branch"]
    assert "[arbor] Escalation:" in capsys.readouterr().err


# ── the command's dispatch ──────────────────────────────────────────────────────────────────────────────────────


def test_each_subcommand_goes_to_its_own_function(monkeypatch):
    for name, rc in (("cmd_init", 3), ("cmd_begin", 4), ("cmd_gate", 5)):
        monkeypatch.setattr(iterate, name, lambda args, rc=rc: rc)
    assert iterate.main(["init", "--config", "c"]) == 3
    assert iterate.main(["begin", "--config", "c", "--session-dir", "s"]) == 4
    assert (
        iterate.main(
            [
                "gate",
                "--config",
                "c",
                "--session-dir",
                "s",
                "--container",
                "@host",
                "--workspace",
                "w",
                "--iter",
                "2",
                "--change",
                "x",
            ]
        )
        == 5
    )


def test_no_subcommand_prints_the_help_and_exits_1(capsys):
    assert iterate.main([]) == 1
    assert "Iteration loop" in capsys.readouterr().out


def test_a_session_that_was_never_initialized_is_said_so(tmp_path):
    with pytest.raises(RuntimeError, match="session.json not found at .* run 'arbor iterate init' first"):
        iterate._require_state(tmp_path)


# ── the payload schema ──────────────────────────────────────────────────────────────────────────────────────────


def test_write_regenerates_the_schema_and_the_doc_s_tables_and_keeps_the_doc_s_head(tmp_path):
    doc = tmp_path / "docs" / "cli.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(f"# The CLI\n\nWritten by hand.\n\n{payload.DOC_BEGIN}\n\nstale tables\n")
    changed = payload.write(tmp_path)
    assert sorted(p.relative_to(tmp_path).as_posix() for p in changed) == [
        "docs/cli.md",
        "docs/schema/arbor-cli-payload.schema.json",
    ]
    text = doc.read_text()
    assert text.startswith("# The CLI\n\nWritten by hand.\n\n" + payload.DOC_BEGIN) and "stale tables" not in text
    assert json.loads((tmp_path / "docs/schema/arbor-cli-payload.schema.json").read_text()) == payload.schema()
    again = payload.write(tmp_path)
    assert again == [], "a second write changes nothing"


def test_the_schema_command_prints_one_command_all_of_them_or_the_tables(monkeypatch, capsys):
    assert payload.main(["iterate"]) == 0
    assert json.loads(capsys.readouterr().out) == payload.schema()["$defs"]["iterate"]
    assert payload.main([]) == 0 and json.loads(capsys.readouterr().out) == payload.schema()
    assert payload.main(["--markdown"]) == 0 and capsys.readouterr().out == payload.markdown(payload.schema()) + "\n"
    wrote = []
    monkeypatch.setattr(payload, "write", lambda: wrote.append(1) or [payload.ROOT / "docs" / "cli.md"])
    assert payload.main(["--write"]) == 0 and capsys.readouterr().out == "wrote docs/cli.md\n" and wrote == [1]


# ── who ran a command ───────────────────────────────────────────────────────────────────────────────────────────


def test_the_user_is_the_account_s_name_and_none_when_the_uid_has_none(monkeypatch):
    pwd = pytest.importorskip("pwd")
    monkeypatch.setenv("LOGNAME", "somebody-else")
    assert caller._user() == pwd.getpwuid(caller.os.getuid()).pw_name

    def nameless(uid):
        raise KeyError(uid)

    monkeypatch.setattr(pwd, "getpwuid", nameless)
    assert caller._user() is None


def test_off_posix_the_user_is_what_getpass_says(monkeypatch):
    import getpass

    monkeypatch.setitem(sys.modules, "pwd", None)  # import pwd raises ImportError
    monkeypatch.setattr(getpass, "getuser", lambda: "winuser")
    assert caller._user() == "winuser"
    monkeypatch.setattr(getpass, "getuser", lambda: (_ for _ in ()).throw(OSError("no user")))
    assert caller._user() is None


def test_who_never_raises_and_cuts_the_caller_s_name(monkeypatch):
    import socket

    monkeypatch.setattr(socket, "gethostname", lambda: (_ for _ in ()).throw(OSError("no host")))
    monkeypatch.setattr(caller.os, "getcwd", lambda: (_ for _ in ()).throw(OSError("gone")))
    got = caller.who({caller.NAMED_ENV: "  " + "n" * 300 + "  "})
    assert got["host"] is None and got["cwd"] is None and got["named"] == "n" * caller.NAMED_MAX
    assert set(got) == {"user", "host", "cwd", "tty", "agent", "job", "parents", "named"}
    assert caller.who({caller.NAMED_ENV: "   "})["named"] is None


# ── what a person types at the review ───────────────────────────────────────────────────────────────────────────


def _typed() -> ask.Typed:
    typed = ask.Typed.__new__(ask.Typed)  # no reading thread: _read is driven here
    typed.lines = queue.Queue()
    return typed


def test_typed_lines_are_queued_and_taken_without_waiting():
    typed = _typed()
    assert typed.get() is None
    typed._read(io.StringIO("approve\nr too slow\n"))
    assert [typed.get(), typed.get(), typed.get()] == ["approve\n", "r too slow\n", None]
    assert ask.parse("r too slow") == ("reject", "too slow") and ask.parse("A") == ("approve", "")
    assert ask.parse("maybe later") is None


def test_a_closed_terminal_ends_the_reading_quietly():
    stream = io.StringIO("approve\n")
    stream.close()
    typed = _typed()
    typed._read(stream)
    assert typed.get() is None


def test_a_review_with_no_login_name_is_signed_with_none(monkeypatch):
    """``getpass.getuser`` raises KeyError for a uid with no entry (a container's), ImportError where there is no
    password database, and OSError from Python 3.13 on: each is a missing name, never a stopped review. Any other
    error is no missing name, and is raised."""
    for error in (
        KeyError("getpwuid(): uid not found: 4242"),
        ImportError("no module named pwd"),
        OSError("no login name"),
    ):

        def no_name(error=error):
            raise error

        monkeypatch.setattr(ask.getpass, "getuser", no_name)
        assert ask._who() == ""

    def broken():
        raise RuntimeError("not a missing name")

    monkeypatch.setattr(ask.getpass, "getuser", broken)
    with pytest.raises(RuntimeError):
        ask._who()
