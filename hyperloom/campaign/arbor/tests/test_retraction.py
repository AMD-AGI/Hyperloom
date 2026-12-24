# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A KEEP the campaign's own agent later finds invalid, taken back (arbor/records/retraction.py)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import component, master
from arbor.knowledge import ledger
from arbor.records import retraction
from arbor.execute import kept
from arbor.execute.workspace import HOST
from arbor.state import CampaignState


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _workspace(tmp_path: Path, *changes: tuple[int, str, str]) -> Path:
    """A git workspace: a template commit, then one ``iter-N: <file>`` commit per (N, file, text)."""
    ws = tmp_path / "workspace"
    (ws / "arbor").mkdir(parents=True)
    (ws / "serve.py").write_text("x = 1\n")
    (ws / "arbor" / "config.json").write_text(json.dumps({"server_flags": "--a 1", "server_env": {}}))
    _git(ws, "init", "-q")
    _git(ws, "config", "user.email", "t@t")
    _git(ws, "config", "user.name", "t")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "template")
    for n, name, text in changes:
        (ws / name).write_text(text)
        _git(ws, "add", "-A")
        _git(ws, "commit", "-q", "-m", f"iter-{n}: {name}")
    return ws


def _keeps(*metrics: float, baseline: float = 100.0) -> list[dict]:
    rows = [{"iteration": 0, "decision": "BASELINE", "metric": baseline}]
    return rows + [{"iteration": i, "decision": "KEEP", "metric": m} for i, m in enumerate(metrics, 1)]


def _finding(retracts, kind="FACT", fid="iter7-selection-invalid", iteration=3) -> ledger.Finding:
    return ledger.Finding(id=fid, type=kind, claim="top-k selection is invalid", retracts=retracts, iteration=iteration)


# ── the ledger field ──────────────────────────────────────────────────────────


def test_a_record_names_what_it_retracts_and_one_without_is_written_as_before(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append(path, ledger.Finding(id="plain", type="FACT", claim="c"))
    ledger.append(path, _finding(7))

    plain, retracting = (json.loads(line) for line in path.read_text().splitlines())

    assert "retracts" not in plain and retracting["retracts"] == 7
    assert [f.retracts for f in ledger.load(path)] == [None, 7]
    parsed = ledger.parse_agent_blocks('LEDGER: {"id":"x","type":"DEAD_END","claim":"wrong","retracts":7}')
    assert parsed[0].retracts == 7


# ── which records retract ─────────────────────────────────────────────────────


def test_a_fact_or_dead_end_retracts_a_standing_keep_once_and_nothing_else_does(capsys):
    lessons = _keeps(110.0, 120.0) + [{"iteration": 3, "decision": "KEEP", "retracts": {"iteration": 1}}]
    findings = [
        _finding(2, fid="a"),
        _finding("2", fid="again"),  # the same KEEP twice: once
        _finding(2, kind="ASSUMPTION", fid="belief"),  # a belief does not retract
        _finding(1, fid="done"),  # retracted already
        _finding(9, fid="nothing"),  # no KEEP of that iteration
        ledger.Finding(id="plain", type="FACT", claim="c"),
    ]

    assert [(f.id, n) for f, n in retraction.wanted(findings, lessons)] == [("a", 2)]
    err = capsys.readouterr().err
    assert "belief" in err and "a ASSUMPTION cannot" in err and "nothing" in err and "no KEEP" in err


def test_a_keep_is_numbered_as_the_keep_count_reached_it():
    lessons = _keeps(110.0) + [{"iteration": 2, "decision": "PROBE"}, {"iteration": 3, "decision": "KEEP"}]
    assert (retraction.keep_number(lessons, 1), retraction.keep_number(lessons, 3)) == (1, 2)


# ── the bar it goes back to ───────────────────────────────────────────────────


def test_the_bar_goes_back_to_where_it_stood_before_the_retracted_keep():
    lessons = _keeps(110.0, 120.0, 125.0)
    lessons[2]["secondary"] = 50.0
    assert retraction.bar_before(lessons, 2) == (110.0, None)
    assert retraction.bar_before(lessons, 3) == (120.0, 50.0)
    assert retraction.bar_before(lessons, 1) == (100.0, None)


def test_the_replay_ratchets_as_the_state_does_and_skips_what_does_not_count():
    lessons = _keeps(110.0, 130.0, 120.0, 140.0)
    lessons[2]["frontier"] = True  # a trade moves no bar
    lessons.append({"iteration": 5, "decision": "KEEP", "retracts": {"iteration": 3}})
    assert retraction.bar_before(lessons, 4) == (110.0, None)  # 3 was retracted since
    assert retraction.bar_before(_keeps(90.0, 80.0, 85.0), 3, direction="min") == (80.0, None)


def test_a_rebased_bar_is_replayed_on_one_scale_and_a_later_round_ab_leaves_the_bar_alone():
    # Node 2 reads the same tree at 0.8x: 120 there is 150 on node 1's scale.
    lessons = _keeps(150.0) + [
        {"iteration": 1, "decision": "REBASELINE", "metric": 120.0, "bar_before": 150.0},
        {"iteration": 2, "decision": "KEEP", "metric": 130.0},
        {"iteration": 3, "decision": "KEEP", "metric": 140.0},
    ]
    assert retraction.bar_before(lessons, 3) == (pytest.approx(130.0), None)
    lessons.append({"iteration": 4, "decision": "ROUND_AB", "metric": 141.0})
    assert retraction.bar_before(lessons, 3) == (None, None)


# ── the revert ────────────────────────────────────────────────────────────────


def test_the_keeps_commit_is_reverted_and_a_later_one_stays(tmp_path):
    ws = _workspace(tmp_path, (1, "a.py", "a\n"), (2, "b.py", "b\n"), (3, "c.py", "c\n"))
    root = _git(ws, "rev-list", "--max-parents=0", "HEAD")

    shas = retraction.revert(HOST, str(ws), 2, root)

    assert len(shas) == 1 and _git(ws, "log", "-1", "--format=%s") == 'Revert "iter-2: b.py"'
    assert not (ws / "b.py").exists() and (ws / "a.py").exists() and (ws / "c.py").exists()
    with pytest.raises(retraction.Conflict, match="no commit of iteration 2"):
        retraction.revert(HOST, str(ws), 2, root)


def test_a_revert_that_does_not_apply_leaves_the_tree_as_it_was(tmp_path):
    ws = _workspace(tmp_path, (2, "b.py", "b\n"), (3, "b.py", "b, built on\n"))
    root, head = _git(ws, "rev-list", "--max-parents=0", "HEAD"), _git(ws, "rev-parse", "HEAD")

    with pytest.raises(retraction.Conflict, match="does not apply"):
        retraction.revert(HOST, str(ws), 2, root)

    assert _git(ws, "rev-parse", "HEAD") == head and _git(ws, "status", "--porcelain") == ""


# ── the whole step ────────────────────────────────────────────────────────────


def _campaign(tmp_path: Path, ws: Path, mode: str) -> SimpleNamespace:
    config = {
        "mode": mode,
        "docker_container": HOST,
        "workspace_root": str(ws),
        "session_root": str(tmp_path / "session"),
        "component": {"host": "mb-test", "seconds": 3600},
    }
    (tmp_path / "session").mkdir(exist_ok=True)
    return SimpleNamespace(config=config, session_root=config["session_root"])


@pytest.mark.parametrize("mode", ["component", "standalone"])
def test_a_retraction_reverts_records_a_keep_and_puts_the_bar_back(tmp_path, mode):
    ws = _workspace(tmp_path, (1, "a.py", "a\n"), (2, "b.py", "b\n"))
    campaign = _campaign(tmp_path, ws, mode)
    session = Path(campaign.session_root)
    state = CampaignState(lessons=_keeps(110.0, 120.0), best_metric=120.0, baseline=100.0)
    saved = []

    done = retraction.after_iteration(
        retraction.Run(state, campaign, container=HOST, workspace=str(ws), session_dir=session),
        findings=[_finding(1)],
        iteration=3,
        save=lambda: saved.append(1),
    )

    retracts = {"iteration": 1, "keep": 1, "finding": "iter7-selection-invalid"}
    assert done == [retracts] and saved == [1]
    assert not (ws / "a.py").exists() and (ws / "b.py").exists()
    row = state.lessons[-1]
    assert (row["decision"], row["intent"], row["metric"], row["booked"], row["retracts"]) == (
        "KEEP",
        "FIX-CORRECTNESS",
        None,
        False,
        retracts,
    )
    assert state.best_metric == 100.0 and component.keep_count(state.lessons) == 3
    snapshot = session / "keeps" / "0003" / "keep.json"
    if mode == "component":
        keep = json.loads(snapshot.read_text())
        assert (keep["number"], keep["retracts"], keep["metric"]) == (3, retracts, None)
        # The snapshot is told the retraction's own iteration, its change's words and its intent, as its row is:
        # not the retracted KEEP's iteration, an empty change or the intent of the KEEP it takes back.
        assert row["change"] and (keep["iteration"], keep["change"], keep["intent"]) == (
            3,
            row["change"],
            "FIX-CORRECTNESS",
        )
        assert (session / "keeps" / "LATEST").read_text() == "0003"
    else:
        assert not snapshot.exists()


def test_a_conflict_writes_its_file_records_nothing_and_leaves_the_tree(tmp_path):
    ws = _workspace(tmp_path, (1, "b.py", "b\n"), (2, "b.py", "b, built on\n"))
    campaign = _campaign(tmp_path, ws, "component")
    session = Path(campaign.session_root)
    state = CampaignState(lessons=_keeps(110.0, 120.0), best_metric=120.0)
    head = _git(ws, "rev-parse", "HEAD")

    done = retraction.after_iteration(
        retraction.Run(state, campaign, container=HOST, workspace=str(ws), session_dir=session),
        findings=[_finding(1)],
        iteration=3,
        save=lambda: None,
    )

    assert done == [] and len(state.lessons) == 3 and state.best_metric == 120.0
    assert _git(ws, "rev-parse", "HEAD") == head
    first = (session / retraction.CONFLICT_FILE).read_text().splitlines()[0]
    assert first.startswith("iter7-selection-invalid: KEEP 1 (iteration 1) could not be retracted")
    assert not (session / "keeps").exists()


# ── a retraction cut before it was booked, finished at the next start (``repair``) ─────────────────────────────
# ``after_iteration`` reverts the KEEP's commits, then (under a host) writes the reverted tree's snapshot, then makes
# the row and saves it. A driver killed between any two of those steps left the tree without the KEEP's change while
# session.json still booked it; the next start's ``kept.refresh`` adopted the tree as it stood. Each test here cuts
# the real ``after_iteration`` at one point, runs the real start (``master.recover_tree``: the repair, then the kept
# tree's refresh), and asks that the tree and the session agree: the change is gone, the session holds the retraction
# row naming the ledger's finding, the bar is back where it stood before the KEEP, and under a host the newest
# snapshot is the retraction's, written once.

FINDING = "iter7-selection-invalid"
RETRACTS = {"iteration": 1, "keep": 1, "finding": FINDING}


class _Killed(BaseException):
    """The driver killed at a point in a step (SIGKILL, a node lost): nothing after it runs."""


def _session(tmp_path, mode: str):
    """A campaign with two KEEPs (iterations 1 and 2, bars 110 then 120 over a baseline of 100), its kept point
    recorded, and the ledger record of iteration 3 that retracts KEEP 1. (campaign, workspace, session.json)"""
    ws = _workspace(tmp_path, (1, "a.py", "a\n"), (2, "b.py", "b\n"))
    campaign = _campaign(tmp_path, ws, mode)
    session = Path(campaign.session_root)
    path = session / "session.json"
    CampaignState(iteration=3, lessons=_keeps(110.0, 120.0), best_metric=120.0, baseline=100.0).save(path)
    kept.ensure(HOST, campaign.config, session)  # the run's start: the kept point is the tree as it stands
    ledger.append(ledger.ledger_path(session), _finding(1))
    return campaign, ws, path


def _cut(campaign, ws, path, monkeypatch, at: str) -> None:
    """Run the real after_iteration of iteration 3, killed at ``at``: after the revert (before the snapshot), after
    the snapshot (before the row), or after the row in memory (before its save)."""
    session = Path(campaign.session_root)

    def kill(*a, **k):
        raise _Killed

    with monkeypatch.context() as m:
        if at == "revert":
            m.setattr(component, "snapshot_keep", kill)
        elif at == "snapshot":
            m.setattr(CampaignState, "record_retraction", kill)
        with pytest.raises(_Killed):
            retraction.after_iteration(
                retraction.Run(
                    CampaignState.load(path), campaign, container=HOST, workspace=str(ws), session_dir=session
                ),
                findings=ledger.load(ledger.ledger_path(session)),
                iteration=3,
                save=kill,
            )
    assert not (ws / "a.py").exists(), "the revert ran before the cut"
    assert CampaignState.load(path).best_metric == 120.0, "and nothing was booked"


def _start(campaign, path) -> CampaignState:
    """The next start's own step for the tree: the repair, then the kept tree's refresh."""
    master.recover_tree(campaign, Path(campaign.session_root), path)
    return CampaignState.load(path)


def _agree(state: CampaignState, ws: Path) -> None:
    rows = [r for r in state.lessons if r.get("retracts")]
    assert [r["retracts"] for r in rows] == [RETRACTS], "one retraction row, naming the ledger's finding"
    assert (rows[0]["decision"], rows[0]["iteration"], rows[0]["metric"]) == ("KEEP", 3, None)
    assert not (ws / "a.py").exists() and (ws / "b.py").exists(), "the tree lacks KEEP 1's change only"
    assert state.best_metric == 100.0 and component.keep_count(state.lessons) == 3


def _snapshots(campaign) -> list[str]:
    out = component.outbox(campaign.config, campaign.session_root)
    return sorted(p.name for p in out.iterdir()) if out.is_dir() else []


@pytest.mark.parametrize("at", ["revert", "snapshot", "row"])
def test_under_a_host_a_cut_at_each_step_is_finished_at_the_next_start(tmp_path, monkeypatch, at):
    campaign, ws, path = _session(tmp_path, "component")
    _cut(campaign, ws, path, monkeypatch, at)
    written = _snapshots(campaign)
    assert written == ([] if at == "revert" else ["0003", "LATEST"])

    state = _start(campaign, path)

    _agree(state, ws)
    assert _snapshots(campaign) == ["0003", "LATEST"], "the retraction's snapshot, written once"
    keep = json.loads((component.outbox(campaign.config, campaign.session_root) / "0003" / "keep.json").read_text())
    assert (keep["number"], keep["retracts"], keep["metric"]) == (3, RETRACTS, None)


def test_a_snapshot_written_before_its_latest_moved_is_booked_and_named_latest(tmp_path, monkeypatch):
    campaign, ws, path = _session(tmp_path, "component")
    _cut(campaign, ws, path, monkeypatch, "snapshot")
    out = component.outbox(campaign.config, campaign.session_root)
    (out / "LATEST").unlink()  # cut between the snapshot's rename and LATEST
    state = _start(campaign, path)
    _agree(state, ws)
    assert (out / "LATEST").read_text() == "0003" and _snapshots(campaign) == ["0003", "LATEST"]


def test_standalone_a_cut_before_the_save_is_finished_at_the_next_start(tmp_path, monkeypatch):
    campaign, ws, path = _session(tmp_path, "standalone")
    _cut(campaign, ws, path, monkeypatch, "row")
    _agree(_start(campaign, path), ws)
    assert _snapshots(campaign) == [], "standalone writes no snapshot"


def test_a_retraction_cut_between_its_revert_and_its_save_is_repaired_at_the_next_start(tmp_path, monkeypatch):
    """Whatever the window, the session and the tree agree after the next start, and the kept tree's refresh, which
    runs after the repair, leaves the tree as the repair left it."""
    campaign, ws, path = _session(tmp_path, "standalone")
    _cut(campaign, ws, path, monkeypatch, "row")
    state = _start(campaign, path)
    _agree(state, ws)
    assert kept.load(campaign.session_root)["workspace"] == _git(ws, "rev-parse", "HEAD")


def test_the_repair_run_twice_books_once(tmp_path, monkeypatch):
    campaign, ws, path = _session(tmp_path, "component")
    _cut(campaign, ws, path, monkeypatch, "snapshot")
    state = _start(campaign, path)
    head, rows = _git(ws, "rev-parse", "HEAD"), len(state.lessons)
    again = retraction.repair(
        retraction.Run(state, campaign, container=HOST, workspace=str(ws), session_dir=Path(campaign.session_root)),
        save=lambda: state.save(path),
    )
    state = _start(campaign, path)
    assert again == [] and len(state.lessons) == rows and _git(ws, "rev-parse", "HEAD") == head
    _agree(state, ws)
    assert _snapshots(campaign) == ["0003", "LATEST"]


def test_an_editable_tree_left_unreverted_by_the_cut_is_reverted_by_the_repair(tmp_path, monkeypatch):
    campaign, ws, path = _session(tmp_path, "standalone")
    pkg = _workspace(tmp_path / "pkg", (1, "kernel.py", "k\n"))
    base = _git(pkg, "rev-list", "--max-parents=0", "HEAD")
    campaign.config["editable_packages"] = [{"name": "pkg", "path": str(pkg)}]
    (Path(campaign.session_root) / "trees.json").write_text(json.dumps({"trees": {str(pkg): base}}))
    real = retraction.revert

    def cut_at_the_tree(container, repo, iteration, root):
        if repo == str(pkg):
            raise _Killed
        return real(container, repo, iteration, root)

    monkeypatch.setattr(retraction, "revert", cut_at_the_tree)
    with pytest.raises(_Killed):
        retraction.after_iteration(
            retraction.Run(
                CampaignState.load(path),
                campaign,
                container=HOST,
                workspace=str(ws),
                session_dir=Path(campaign.session_root),
            ),
            findings=ledger.load(ledger.ledger_path(campaign.session_root)),
            iteration=3,
            save=lambda: None,
        )
    monkeypatch.setattr(retraction, "revert", real)
    assert (pkg / "kernel.py").exists(), "the cut came before the tree's revert"

    _agree(_start(campaign, path), ws)
    assert not (pkg / "kernel.py").exists(), "the tree's revert is finished too"


def test_a_keep_reverted_with_no_ledger_record_retracting_it_is_no_retraction(tmp_path, capsys):
    """Only a FACT or DEAD_END whose retracts names the KEEP makes a revert in the history a retraction under way:
    the repair books nothing on a revert alone."""
    ws = _workspace(tmp_path, (1, "a.py", "a\n"), (2, "b.py", "b\n"))
    campaign = _campaign(tmp_path, ws, "standalone")
    path = Path(campaign.session_root) / "session.json"
    state = CampaignState(iteration=3, lessons=_keeps(110.0, 120.0), best_metric=120.0, baseline=100.0)
    state.save(path)
    ledger.append(
        ledger.ledger_path(campaign.session_root),
        ledger.Finding(id="note", type="ASSUMPTION", claim="maybe", retracts=1, iteration=3),
    )
    retraction.revert(HOST, str(ws), 1, _git(ws, "rev-list", "--max-parents=0", "HEAD"))
    assert (
        retraction.repair(
            retraction.Run(state, campaign, container=HOST, workspace=str(ws), session_dir=Path(campaign.session_root)),
            save=lambda: state.save(path),
        )
        == []
    )
    assert len(state.lessons) == 3 and state.best_metric == 120.0


def test_a_revert_left_that_does_not_apply_writes_the_conflict_and_books_nothing(tmp_path, monkeypatch):
    campaign, ws, path = _session(tmp_path, "standalone")
    _cut(campaign, ws, path, monkeypatch, "row")

    def conflict(*a, **k):
        raise retraction.Conflict("git revert of iteration 1 does not apply: conflict in a.py")

    monkeypatch.setattr(retraction, "revert", conflict)
    state = CampaignState.load(path)
    assert (
        retraction.repair(
            retraction.Run(state, campaign, container=HOST, workspace=str(ws), session_dir=Path(campaign.session_root)),
            save=lambda: state.save(path),
        )
        == []
    )
    first = (Path(campaign.session_root) / retraction.CONFLICT_FILE).read_text().splitlines()[0]
    assert first.startswith(f"{FINDING}: KEEP 1 (iteration 1) could not be retracted: git revert of iteration 1")
    assert CampaignState.load(path).best_metric == 120.0


def test_an_unrecorded_snapshot_at_the_next_number_that_is_not_this_retraction_s_is_not_booked(tmp_path, monkeypatch):
    """A snapshot numbered as the next KEEP may be another KEEP's that was never recorded: the repair writes the
    retraction's own (snapshot_keep sets the stray one aside), rather than booking a tree it did not snapshot."""
    campaign, ws, path = _session(tmp_path, "component")
    _cut(campaign, ws, path, monkeypatch, "revert")
    stray = component.outbox(campaign.config, campaign.session_root) / "0003"
    stray.mkdir(parents=True)
    (stray / "keep.json").write_text(json.dumps({"number": 3, "commit": "0" * 40, "metric": 130.0}))
    _agree(_start(campaign, path), ws)
    keep = json.loads((stray / "keep.json").read_text())
    assert keep["retracts"] == RETRACTS, "the retraction's own snapshot, not the stray one"


def test_a_start_with_no_retraction_under_way_says_nothing(tmp_path, capsys):
    """A record that names a KEEP in ``retracts`` with a type that cannot retract, or an iteration whose own REVERT
    reverted it, is no retraction under way: the repair at every start books nothing and prints nothing."""
    ws = _workspace(tmp_path, (1, "a.py", "a\n"), (2, "b.py", "b\n"))
    campaign = _campaign(tmp_path, ws, "standalone")
    path = Path(campaign.session_root) / "session.json"
    rows = _keeps(110.0) + [{"iteration": 2, "decision": "REVERT", "metric": 90.0}]
    state = CampaignState(iteration=3, lessons=rows, best_metric=110.0, baseline=100.0)
    state.save(path)
    root = _git(ws, "rev-list", "--max-parents=0", "HEAD")
    retraction.revert(HOST, str(ws), 2, root)  # iteration 2's own REVERT
    retraction.revert(HOST, str(ws), 1, root)  # and a revert of KEEP 1 with no retracting record
    for f in (
        ledger.Finding(id="guess", type="ASSUMPTION", claim="maybe", retracts=1, iteration=3),
        ledger.Finding(id="late", type="DEAD_END", claim="no", retracts=2, iteration=3),
    ):
        ledger.append(ledger.ledger_path(campaign.session_root), f)
    capsys.readouterr()
    assert (
        retraction.repair(
            retraction.Run(state, campaign, container=HOST, workspace=str(ws), session_dir=Path(campaign.session_root)),
            save=lambda: state.save(path),
        )
        == []
    )
    assert capsys.readouterr().err == "" and len(state.lessons) == 3


def test_a_retraction_that_failed_inside_a_pass_is_finished_at_the_next_pass(tmp_path, monkeypatch):
    """No death: the save raised (a full disk), the iteration's step caught it, and the run went on. Iteration 2's own
    verdict is a KEEP, so the driver keeps the tree it left, revert included; the next pass's start, before it reads
    the kept tree, books the retraction (arbor/driver.py)."""
    from arbor import driver
    from arbor.tests.test_component_mode import _world

    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    cfg, _root, session, ws = _world(tmp_path, mode=None, component=None)
    campaign = type("C", (), {"config": json.loads(cfg.read_text()), "session_root": str(session)})()

    def iteration(config_path, arbor_root, session_dir, n):
        p = Path(session_dir) / "session.json"
        s = CampaignState.load(p)
        s.iteration = n
        if n in (1, 2):  # KEEPs of a.py (110), then b.py (120)
            name = "a.py" if n == 1 else "b.py"
            (ws / name).write_text("x\n")
            _git(ws, "add", name)
            _git(ws, "commit", "-q", "-m", f"iter-{n}: {name}")
            s.lessons.append({"iteration": n, "decision": "KEEP", "metric": 100.0 + 10 * n})
            s.best_metric = 100.0 + 10 * n
        else:
            s.lessons.append({"iteration": n, "decision": "REVERT", "metric": 90.0})
        s.save(p)
        if n == 2:  # its ledger retracts KEEP 1; the save fails
            ledger.append(ledger.ledger_path(session_dir), _finding(1, iteration=2))

            def full(*a):
                raise OSError("no space left on device")

            try:
                retraction.after_iteration(
                    retraction.Run(s, campaign, container=HOST, workspace=str(ws), session_dir=session_dir),
                    findings=ledger.load(ledger.ledger_path(session_dir)),
                    iteration=2,
                    save=full,
                )
            except OSError:
                pass  # as the iteration's own step catches it
        return {"decision": "KEEP" if n < 3 else "REVERT", "change": "x", "metric": None}

    monkeypatch.setattr("arbor.driver.run_iteration", iteration)
    monkeypatch.setattr("arbor.master._root_baseline", lambda *a, **k: None)
    assert driver.main(["--config", str(cfg), "--cooldown", "0", "--max-iters", "3"]) == 0
    state = CampaignState.load(session / "session.json")
    rows = [r for r in state.lessons if r.get("retracts")]
    assert [r["retracts"] for r in rows] == [{"iteration": 1, "keep": 1, "finding": FINDING}]
    assert rows[0]["iteration"] == 2 and not (ws / "a.py").exists() and (ws / "b.py").exists()
    assert state.lessons[-1]["iteration"] == 3, "the retraction was booked at pass 3's start, before its row"
