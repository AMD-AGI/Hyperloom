# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``arbor repin`` (arbor/cli/repin.py, ``arbor.host`` 2.13): a session's moved validators pinned again, to their content
now. It shows what moved (a diff, from the content the session kept), refuses while a driver holds the session, records
the reason in the ledger and a ``repin`` event, and sets a moved validator's ABORTED.md aside so the run goes on."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from arbor import checkpoints, host, interface, lifecycle, triggers
from arbor.cli import repin
from arbor.knowledge import ledger
from arbor.state import CampaignState
from arbor.tests.test_iteration_safety import Turn, decision, run, stub, world

KEEP = Turn(edit="x = 2", bench={"tput": 110.0}, bench_out="METRIC: 110")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _started(tmp_path, monkeypatch, turns):
    """A campaign that has run one iteration, its validators pinned and their content kept: (config, session,
    bench.sh, correctness.sh)."""
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [KEEP, *turns])
    assert run(cfg, 1) == 0
    validator = tmp_path / "arbor" / "packs" / "serve-pack" / "validator"
    return cfg, session, validator / "bench.sh", validator / "correctness.sh"


def test_a_start_keeps_the_pinned_content_and_show_changes_nothing(tmp_path, monkeypatch, capsys):
    cfg, session, bench, _ = _started(tmp_path, monkeypatch, [])
    pinned = _sha(bench)
    assert (session / repin.PINS / pinned).read_bytes() == bench.read_bytes(), "kept at the start, by its digest"
    assert repin.main(["--session", str(session), "--show"]) == 0
    assert "every pinned file" in capsys.readouterr().out

    bench.write_text("exit 1\necho fixed\n")

    assert repin.main(["--session", str(session), "--show"]) == 1
    out = capsys.readouterr().out
    assert f"{bench}: pinned {pinned[:12]}, now {_sha(bench)[:12]}" in out and "+echo fixed" in out, "its diff"
    assert CampaignState.load(session / "session.json").validator_digests[str(bench)] == pinned, "nothing changed"
    assert repin.main(["--config", str(cfg)]) == 2
    assert "--reason is required" in capsys.readouterr().err


def test_a_repin_pins_the_new_content_records_why_and_lets_the_run_go_on(tmp_path, monkeypatch, capsys):
    """A validator moved mid-campaign ends the run at its first iteration, NOT MEASURED. Pinned again, with its
    reason in the ledger and the journal, the stop is set aside and the same command measures again."""
    cfg, session, bench, _ = _started(
        tmp_path,
        monkeypatch,
        [Turn(edit=f"x = {n}") for n in (3, 4, 5)]
        + [Turn(edit="x = 6", bench={"tput": 120.0}, bench_out="METRIC: 120")],
    )
    config = json.loads(cfg.read_text())
    config["callbacks"] = {"repin": [["notify-repin", "{seq}"]]}
    cfg.write_text(json.dumps(config))
    old = _sha(bench)
    bench.write_text("exit 1\necho fixed\n")
    assert run(cfg, 9) == 0
    assert [decision(session, n) for n in (2, 3)] == ["INVALID", "(no row)"], "the first one ends the run"
    aborted = (session / "ABORTED.md").read_text()
    assert repin.ABORT_MARKS[0] in aborted and f"{bench}: pinned {old[:12]}, now {_sha(bench)[:12]}" in aborted
    called: list = []
    monkeypatch.setattr(triggers, "SPAWN", lambda argv, **kw: called.append(argv))

    with checkpoints.exclusive(session, "a driver"):
        assert repin.main(["--session", str(session), "--reason", "the bench script's typo is fixed"]) == 2
    assert "a driver is running" in capsys.readouterr().err
    assert repin.main(["--session", str(session), "--reason", "the bench script's typo is fixed", "--by", "ann"]) == 0

    new = _sha(bench)
    state = CampaignState.load(session / "session.json")
    assert state.validator_digests[str(bench)] == new and state.invalid_streak == 0
    assert not (session / "ABORTED.md").exists() and len(list(session.glob("ABORTED-repin-*.md"))) == 1
    assert (session / repin.PINS / new).is_file(), "the new content is kept for the next diff"
    [fact] = [f for f in ledger.load(ledger.ledger_path(session)) if f.id.startswith("repin-")]
    assert fact.type == "FACT" and "ann: the bench script's typo is fixed" in fact.claim and old[:12] in fact.evidence
    [event] = [e for e in host.events(session) if e.get("kind") == "event" and e["name"] == "repin"]
    assert event["files"] == {str(bench): [old, new]} and event["by"] == "ann" and event["left"] == []
    assert event["set_aside"].startswith("ABORTED-repin-") and interface.check_record("event", event) == []
    assert set(event) - {"schema", "seq", "at", "kind", "name", "iteration"} == set(lifecycle.EVENT_FIELDS["repin"])
    assert called == [["notify-repin", str(event["seq"])]], "a callback on repin is called"

    assert run(cfg, 5) == 0
    assert decision(session, 5) not in ("INVALID", "(no row)"), "the gate judges again, by the new content"


def test_a_restored_validator_lets_the_same_command_go_on_without_a_repin(tmp_path, monkeypatch, capsys):
    """The other way out of a moved validator's stop: a person puts the file back. The next start finds every pin
    matching, sets the stop aside and measures again; while the file is still moved, the run ends again at once."""
    cfg, session, bench, _ = _started(
        tmp_path, monkeypatch, [Turn(edit="x = 3"), Turn(edit="x = 4", bench={"tput": 120.0}, bench_out="METRIC: 120")]
    )
    pinned = bench.read_text()
    bench.write_text("exit 1\necho patched\n")
    assert run(cfg, 9) == 0
    assert decision(session, 2) == "INVALID" and (session / "ABORTED.md").exists()

    assert run(cfg, 9) == 0
    assert decision(session, 3) == "(no row)" and (session / "ABORTED.md").exists(), "still moved: still stopped"

    bench.write_text(pinned)
    assert run(cfg, 3) == 0

    assert "Every pinned validator matches again" in capsys.readouterr().out
    assert not (session / "ABORTED.md").exists() and len(list(session.glob("ABORTED-repin-*.md"))) == 1
    assert decision(session, 3) == "KEEP", "measured again, by the content as pinned"
    assert [e for e in host.events(session) if e.get("name") == "repin"] == [], "nothing was pinned again"


def test_only_the_named_files_are_pinned_and_a_file_that_is_gone_is_refused(tmp_path, monkeypatch, capsys):
    cfg, session, bench, correctness = _started(tmp_path, monkeypatch, [])
    bench.write_text("exit 1\n# a\n")
    correctness.write_text("exit 1\n# b\n")
    (session / "ABORTED.md").write_text("# Harness failure\n\na pinned validator file changed, so no iteration ...\n")

    assert repin.main(["--config", str(cfg), "--reason", "r", "--files", "nothing.sh"]) == 2
    assert "nothing.sh is not a pinned file that moved" in capsys.readouterr().err
    assert repin.main(["--config", str(cfg), "--reason", "the bench only", "--files", "validator/bench.sh"]) == 0
    out = capsys.readouterr().out
    assert f"still moved, and the run stays stopped: {correctness}" in out
    state = CampaignState.load(session / "session.json")
    assert state.validator_digests[str(bench)] == _sha(bench)
    assert state.validator_digests[str(correctness)] != _sha(correctness)
    assert (session / "ABORTED.md").exists(), "a file is still moved: the stop stands"

    correctness.unlink()
    assert repin.main(["--config", str(cfg), "--reason", "r"]) == 2
    assert f"{correctness} is gone: restore it" in capsys.readouterr().err
    correctness.write_text("exit 1\n# b\n")
    (session / "ABORTED.md").write_text("# Harness failure\n\n3 consecutive not-measured iterations. Last: bench\n")
    assert repin.main(["--config", str(cfg), "--reason", "the rest"]) == 0
    assert (session / "ABORTED.md").exists(), "another stop than a moved validator's stays"
    assert "is not a moved validator's and stays" in capsys.readouterr().out


def _launched(tmp_path, monkeypatch, cfg, session):
    """The session as the launcher runs it: its copy of the config, its record, and the last command's record, each
    by its own writer."""
    import argparse

    from arbor.cli import payload
    from arbor.launcher import prepare
    from arbor.launcher.run import _Record

    monkeypatch.delenv("ARBOR_ROOT", raising=False)
    prepared = prepare.prepare(cfg, minutes=600)
    _Record(prepared, []).write()
    payload.record(session, argparse.Namespace(config=str(prepared.config)), "master")
    return prepared


def test_a_session_the_launcher_runs_is_pinned_again_by_its_session(tmp_path, monkeypatch, capsys):
    """Its last command ran the launcher's copy of the config, which lives in the session with no ``packs/`` above
    it. The launcher gives its own commands ARBOR_ROOT; a person's ``repin --session`` has none, and looked for the
    pack beside the copy: "does not load"."""
    cfg, session, bench, _ = _started(tmp_path, monkeypatch, [])
    prepared = _launched(tmp_path, monkeypatch, cfg, session)
    bench.write_text("exit 1\necho fixed\n")
    (session / "ABORTED.md").write_text("# Harness failure\n\na pinned validator file changed, so no iteration ...\n")

    assert repin.main(["--session", str(session), "--show"]) == 1
    assert "+echo fixed" in capsys.readouterr().out
    assert repin.main(["--session", str(session), "--reason", "the bench script's typo is fixed"]) == 0
    out = capsys.readouterr().out
    assert f"continue with: python3 -m arbor run --config {cfg}" in out, "the campaign's own config, not the copy"
    assert "read from the checkout" not in out, "its packs were found: nothing to say"
    assert CampaignState.load(session / "session.json").validator_digests[str(bench)] == _sha(bench)

    assert prepared.config == session / "launcher" / "config.json" and repin._config_of(session) == str(prepared.config)
    assert repin._root_of(prepared.config, session) == (tmp_path / "arbor", None), "as the launcher found it"
    assert repin._root_of(prepared.config, None)[0] == tmp_path / "arbor", "the copy's own place says whose session"


def test_a_packs_above_the_session_is_not_the_campaign_s(tmp_path, monkeypatch, capsys):
    """A relative session root puts the session under the launching checkout, which has a ``packs/`` of its own;
    the campaign's config sits beside another. The launcher takes the root from the campaign's own config alone:
    the nearest ``packs/`` above the launcher's copy is one it never used, and a pack of the same name there would
    load in the campaign's place without a word."""
    cfg, session, bench, _ = _started(tmp_path, monkeypatch, [])
    prepared = _launched(tmp_path, monkeypatch, cfg, session)
    other = session.parent / "packs" / "serve-pack"  # above the session: <tmp>/sessions/packs
    other.mkdir(parents=True)
    (other / "pack.yaml").write_text("not: the campaign's pack\n")
    assert repin._packs_above(prepared.config) == session.parent, "what a walk up from the copy finds"
    assert repin._root_of(prepared.config, session) == (tmp_path / "arbor", None), "what the launcher used"
    assert repin.main(["--session", str(session), "--show"]) == 0, "and so it loads the campaign's pack"
    # ARBOR_ROOT wins, as for every command.
    monkeypatch.setenv("ARBOR_ROOT", str(tmp_path / "arbor"))
    assert repin._root_of(tmp_path / "nowhere" / "config.json", None) == (tmp_path / "arbor", None)


def test_the_checkout_as_the_last_resort_is_said(tmp_path, monkeypatch, capsys):
    """The campaign's own config is gone (moved since) and nothing above the copy has ``packs/``: the pack is read
    from the checkout this command runs in, which may not be the one the campaign was launched from."""
    monkeypatch.delenv("ARBOR_ROOT", raising=False)
    found, said = repin._root_of(tmp_path / "elsewhere" / "launcher" / "config.json", None)
    assert found == Path(repin.__file__).resolve().parents[2]
    assert "read from the checkout this command runs in" in said and "ARBOR_ROOT=<that checkout>" in said


def test_between_two_jobs_the_pinned_files_are_read_on_the_host_and_it_says_so(tmp_path, monkeypatch, capsys):
    """A campaign that goes from job to job has no container between two. Every pinned file then read as gone, and
    the refusal said to restore files that were there, on storage the container had mounted at the same paths."""
    cfg, session, bench, correctness = _started(tmp_path, monkeypatch, [])
    old = _sha(bench)
    config = json.loads(cfg.read_text())
    config["docker_container"] = "arbor-test-no-such-container"
    cfg.write_text(json.dumps(config))
    bench.write_text("exit 1\necho fixed\n")
    (session / "ABORTED.md").write_text("# Harness failure\n\na pinned validator file changed, so no iteration ...\n")

    assert repin.main(["--config", str(cfg), "--show"]) == 1
    out = capsys.readouterr().out
    assert "the container arbor-test-no-such-container does not answer" in out and "read on this host" in out
    assert "+echo fixed" in out, "its diff, from the file here"

    assert repin.main(["--config", str(cfg), "--reason", "the bench script's typo is fixed"]) == 0
    assert CampaignState.load(session / "session.json").validator_digests[str(bench)] == _sha(bench)
    assert not (session / "ABORTED.md").exists()
    [fact] = [f for f in ledger.load(ledger.ledger_path(session)) if f.id.startswith("repin-")]
    assert old[:12] in fact.evidence and "read on the host, at the same paths" in fact.evidence
    assert "arbor-test-no-such-container did not answer" in fact.evidence
    [event] = [e for e in host.events(session) if e.get("kind") == "event" and e["name"] == "repin"]
    assert interface.check_record("event", event) == [], "the event is as it was"

    # A file that is not at its path here is not called gone: nothing says it is.
    correctness.unlink()
    assert repin.main(["--config", str(cfg), "--reason", "r"]) == 2
    captured = capsys.readouterr()
    assert (
        f"{correctness} is not at that path on this host" in captured.err and "is gone: restore it" not in captured.err
    )
    assert (
        "does not say the file is gone" in captured.err and "the file is not at that path on this host" in captured.out
    )
    assert repin._answers("@host") is None and repin._answers("arbor-test-no-such-container"), "and why it does not"


def test_a_run_that_still_beats_is_not_stopped(tmp_path, monkeypatch, capsys):
    """From a machine that does not see the container, the session's lock is all that stands between this command
    and a driver running elsewhere, and a filesystem may refuse locks. A fresh heartbeat refuses it."""
    import time

    cfg, session, bench, _ = _started(tmp_path, monkeypatch, [])
    config = json.loads(cfg.read_text())
    config["docker_container"] = "arbor-test-no-such-container"
    cfg.write_text(json.dumps(config))
    bench.write_text("exit 1\necho fixed\n")
    pinned = CampaignState.load(session / "session.json").validator_digests[str(bench)]
    (session / host.HEARTBEAT).write_text(json.dumps({"epoch": time.time() - 30, "phase": "iteration", "pid": 1}))

    assert repin.main(["--config", str(cfg), "--reason", "r"]) == 2
    err = capsys.readouterr().err
    assert "wrote its heartbeat" in err and "it has not ended" in err and "Stop it first" in err
    assert CampaignState.load(session / "session.json").validator_digests[str(bench)] == pinned, "nothing written"

    (session / host.HEARTBEAT).write_text(
        json.dumps({"epoch": time.time() - 3 * host.HEARTBEAT_S, "phase": "iteration", "pid": 1})
    )
    assert repin.main(["--config", str(cfg), "--reason", "the run was killed an hour ago"]) == 0


def test_a_config_that_names_no_container_is_read_here_with_nothing_said(tmp_path, monkeypatch, capsys):
    cfg, session, bench, _ = _started(tmp_path, monkeypatch, [])
    config = json.loads(cfg.read_text())
    config["docker_container"] = ""
    cfg.write_text(json.dumps(config))
    assert repin.main(["--config", str(cfg), "--show"]) == 0
    out = capsys.readouterr().out
    assert "does not answer" not in out and "every pinned file" in out
