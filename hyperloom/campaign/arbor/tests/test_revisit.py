# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The revisit phase: NOT MEASURED changes measured once more when the map has closed every direction."""

from __future__ import annotations

import json
import shutil

from arbor import directions as d
from arbor.directions import revisit
from arbor.execute import kept
from arbor.execute.workspace import HOST
from arbor.tests.test_directions import MAP3, _campaign, _state
from arbor.tests.test_kept import _files, _git, _identity, _iteration, _world  # noqa: F401 - _identity is a fixture

CLOSE_ALL = (
    'DIRECTION: {"id": "m-a", "status": "done", "why": "it 2 KEEP"}\n'
    'DIRECTION: {"id": "m-b", "status": "killed", "why": "it 3"}\n'
    'DIRECTION: {"id": "m-r", "status": "plan", "why": "reports/plan-r.md"}'
)


def _session(tmp_path):
    """A workspace and a session whose map is active, with iteration 3's change noted NOT MEASURED."""
    config, ws, session = _world(tmp_path)
    kept.ensure(HOST, config, session)
    c, s = _campaign(session), _state(0)
    d.advance(c, s, session)
    d.apply_output(d.Run(c, s, session), MAP3, 1)
    s.iteration = 1
    d.advance(c, s, session)
    _iteration(ws, 2, "m-a fused norm", {"norm.py": "fused\n"})
    kept.after_pass(HOST, config, session, 2, {"decision": "KEEP"})
    _iteration(ws, 3, "m-b fp8 o-proj", {"oproj.py": "fp8\n"})
    kept.after_pass(
        HOST,
        config,
        session,
        3,
        {"decision": "INVALID", "change": "m-b fp8 o-proj", "claim_class": "B", "reason": "bench never ran"},
    )
    s.iteration = 3
    return config, ws, session, c, s


def test_an_exhausted_map_revisits_the_change_before_its_round_closes(tmp_path):
    config, ws, session, c, s = _session(tmp_path)
    assert revisit.arm(revisit.Where(HOST, config, session), 4, s, True) is None  # directions still open
    d.apply_output(d.Run(c, s, session), CLOSE_ALL, 4)
    s.iteration = 4
    assert revisit.arm(revisit.Where(HOST, config, session), 5, s, False) is None  # no time for it
    doc = revisit.arm(revisit.Where(HOST, config, session), 5, s, True)
    assert (doc["iteration"], doc["of"], doc["accepted"]) == (5, 3, False)
    assert d.advance(c, s, session) == "revisit"  # the round waits
    assert d.load(session)[0]["phase"] == "active"
    assert "This iteration is a revisit" in d.render(d.load(session)[0], s, c)
    brief = revisit.apply(HOST, config, session, 5)
    assert "revisit of iteration 3: m-b fp8 o-proj" in brief and "INTENT: WIN" in brief
    assert _files(ws)["oproj.py"] == "fp8\n" and "oproj.py" in _git(ws, "status", "--porcelain")
    _iteration(ws, 5, "revisit of iteration 3: m-b fp8 o-proj", {})
    closed = revisit.close(session, 5, {"decision": "KEEP", "metric": 101.5})
    assert closed == {
        "iteration": 5,
        "decision": "KEEP",
        "metric": 101.5,
        "reason": "",
    }
    assert revisit.armed(session) is None and revisit.pending(session) == []
    s.iteration = 5
    assert revisit.arm(revisit.Where(HOST, config, session), 6, s, True) is None  # each change once
    assert d.advance(c, s, session) is None and d.load(session)[0]["phase"] == "updating"


def test_changes_whose_one_reading_settled_nothing_wait_behind_the_not_measured_ones_best_first(tmp_path):
    config, ws, session, c, s = _session(tmp_path)
    for n, change, delta in ((4, "m-a split-k", 0.2), (5, "m-a wider tile", 0.7)):
        _iteration(ws, n, change, {f"k{n}.py": "v\n"})
        kept.note_invalid(
            HOST,
            config,
            session,
            kept.Invalid(
                n,
                {"change": change, "claim_class": "B", "reason": "short of the bar"},
                extra={"inconclusive": {"delta_pct": delta, "band_pct": 1.0, "bands": 2.0, "metric": 100.5}},
            ),
        )
        kept.after_pass(HOST, config, session, n, {"decision": "REVERT"})
    assert [e["iteration"] for e in revisit.pending(session)] == [3, 5, 4], (
        "the NOT MEASURED change first; then the larger first reading"
    )
    assert "k4.py" not in _files(ws) and "k5.py" not in _files(ws), "each reverted, its note kept"
    d.apply_output(d.Run(c, s, session), CLOSE_ALL, 6)
    s.iteration = 6
    doc = revisit.arm(revisit.Where(HOST, config, session), 7, s, True)
    assert doc["of"] == 3 and "inconclusive" not in doc
    revisit.close(session, 7, {"decision": "REVERT"}) if d.advance(c, s, session) == "revisit" else None
    s.iteration = 7
    doc = revisit.arm(revisit.Where(HOST, config, session), 8, s, True)
    assert doc["of"] == 5 and doc["inconclusive"]["delta_pct"] == 0.7
    assert d.advance(c, s, session) == "revisit"
    brief = revisit.apply(HOST, config, session, 8)
    assert (
        "read +0.70% against the kept tree, close under the bar" in brief and "the two readings' mean decides" in brief
    )
    assert "NOT MEASURED" not in brief and _files(ws)["k5.py"] == "v\n"


def test_where_no_map_round_closes_the_revisit_comes_in_the_last_iterations_that_fit(tmp_path):
    """A lane (a host's or a master's share) is handed back or ends its session, and a session with no map has no
    round to close: nothing brought their NOT MEASURED changes back. They are measured in the run's last iterations."""
    config, ws, session, c, s = _session(tmp_path)
    assert not revisit.never_closes(session), "a map with rounds brings the revisit itself"
    assert revisit.arm(revisit.Where(HOST, config, session), 4, s, True, last=True) is None, (
        "so its last iterations do not"
    )
    doc = d.load(session)[0]
    doc["scope"] = "lane"
    d.save(session, doc)
    assert revisit.never_closes(session)
    assert revisit.arm(revisit.Where(HOST, config, session), 4, s, True, last=False) is None, (
        "not yet the last that fit"
    )
    armed = revisit.arm(revisit.Where(HOST, config, session), 4, s, True, last=True)
    assert (armed["iteration"], armed["of"], armed["accepted"]) == (4, 3, True), "its own iteration: no round holds it"
    brief = revisit.apply(HOST, config, session, 4)
    assert "revisit of iteration 3: m-b fp8 o-proj" in brief and "the run's last iterations have come" in brief
    assert _files(ws)["oproj.py"] == "fp8\n"
    closed = revisit.close(session, 4, {"decision": "KEEP", "metric": 101.5})
    assert closed["decision"] == "KEEP"
    assert revisit.pending(session) == [] and revisit.left(session) == []
    assert revisit.never_closes(tmp_path / "no-session"), "no map at all"


def test_what_the_queue_still_holds_is_said_to_whoever_takes_the_session_on(tmp_path):
    config, ws, session, c, s = _session(tmp_path)
    _iteration(ws, 4, "m-a split-k", {"k4.py": "v\n"})
    kept.note_invalid(
        HOST,
        config,
        session,
        kept.Invalid(
            4,
            {"change": "m-a split-k", "claim_class": "B", "reason": "short"},
            extra={"inconclusive": {"delta_pct": 0.4, "band_pct": 1.0, "bands": 2.0, "metric": 100.4}},
        ),
    )
    assert revisit.left(session) == [
        {"iteration": 3, "change": "m-b fp8 o-proj", "why": "not_measured"},
        {"iteration": 4, "change": "m-a split-k", "why": "inconclusive"},
    ]
    assert revisit.left(session, limit=1) == [{"iteration": 3, "change": "m-b fp8 o-proj", "why": "not_measured"}]


def test_a_revisit_not_measured_again_is_not_revisited_again(tmp_path):
    config, ws, session, c, s = _session(tmp_path)
    d.apply_output(d.Run(c, s, session), CLOSE_ALL, 4)
    revisit.arm(revisit.Where(HOST, config, session), 4, s, True)
    revisit.hold(session, 4)
    revisit.apply(HOST, config, session, 4)
    _iteration(ws, 4, "revisit of iteration 3", {})
    result = {"decision": "INVALID", "reason": "bench never ran again"}
    kept.after_pass(HOST, config, session, 4, result)
    revisit.close(session, 4, result)
    noted = {e["iteration"]: e["revisit"] for e in json.loads((session / kept.INVALIDS).read_text())}
    assert noted[3]["decision"] == "INVALID" and noted[4]["decision"] == "not revisited"
    assert revisit.pending(session) == [] and "oproj.py" not in _files(ws)


def test_a_change_that_no_longer_applies_or_a_probe_is_passed_over(tmp_path):
    config, ws, session, c, s = _session(tmp_path)
    _iteration(ws, 4, "m-c another o-proj", {"oproj.py": "bf16\n"})  # the kept tree now has its own oproj.py
    kept.after_pass(HOST, config, session, 4, {"decision": "KEEP"})
    _iteration(ws, 5, "learn", {"probe.py": "p\n"})
    kept.after_pass(HOST, config, session, 5, {"decision": "INVALID", "claim_class": "PROBE"})
    d.apply_output(d.Run(c, s, session), CLOSE_ALL, 6)
    s.iteration = 5
    assert revisit.arm(revisit.Where(HOST, config, session), 6, s, True) is None
    why = {e["iteration"]: e["revisit"]["reason"] for e in json.loads((session / kept.INVALIDS).read_text())}
    assert "does not apply to the kept tree" in why[3] and "a probe's change" in why[5]


def test_an_armed_revisit_a_pass_did_not_close_is_tried_twice_then_closed(tmp_path):
    config, ws, session, c, s = _session(tmp_path)
    d.apply_output(d.Run(c, s, session), CLOSE_ALL, 4)
    assert revisit.arm(revisit.Where(HOST, config, session), 4, s, True)["attempts"] == 1
    assert revisit.arm(revisit.Where(HOST, config, session), 4, s, True)["attempts"] == 2  # the pass raised: once more
    assert revisit.arm(revisit.Where(HOST, config, session), 4, s, True) is None  # and then no more
    [entry] = json.loads((session / kept.INVALIDS).read_text())
    assert entry["revisit"]["decision"] == "not finished"


def test_the_time_left_must_fit_the_next_iteration():
    s = _state(5, [{"iteration": i, "decision": "REVERT", "wall_s": 1200.0, "ts": i} for i in range(1, 6)])
    assert revisit.time_fits(s, None, 0.0, now=1e9)[0]
    ok, line = revisit.time_fits(s, 120, start_time=0.0, now=60 * 60.0)  # 60 min left
    assert ok and "60 min left" in line
    assert not revisit.time_fits(s, 120, start_time=0.0, now=110 * 60.0)[0]  # 10 min left, 23 min est


def _noted(session):
    return {e["iteration"]: e for e in json.loads((session / kept.INVALIDS).read_text())}


def _revisited(config, session, c, s, at):
    """Close the map at ``at - 1``, arm the revisit for ``at``, let the round hold it and put the change back."""
    d.apply_output(d.Run(c, s, session), CLOSE_ALL, at - 1)
    s.iteration = at - 1
    doc = revisit.arm(revisit.Where(HOST, config, session), at, s, True)
    assert doc, _noted(session)
    assert d.advance(c, s, session) == "revisit"
    revisit.apply(HOST, config, session, at)
    return doc


def test_bytecode_and_scratch_stay_out_of_a_change_so_a_baseline_that_tracks_bytecode_does_not_refuse_it(tmp_path):
    """Where the served tree's baseline tracks ``__pycache__``, every iteration's commit carries a ``.pyc``, and the
    kept tree's own has moved on by the time of the revisit: ``git apply --check`` refused the whole change."""
    config, ws, session, c, s = _session(tmp_path)
    assert kept.unnote(session, 3) and not (session / kept.PATCHES / "0003").exists()
    (ws / "__pycache__").mkdir()
    pyc = "__pycache__/serve.cpython-312.pyc"
    _iteration(ws, 4, "m-c the image's bytecode", {pyc: "v1\n"})
    kept.after_pass(HOST, config, session, 4, {"decision": "KEEP"})
    _iteration(ws, 5, "m-c wider tile", {"tile.py": "wide\n", pyc: "v2\n", "run.log": "(APIServer pid=1) INFO \n"})
    kept.after_pass(
        HOST,
        config,
        session,
        5,
        {"decision": "INVALID", "change": "m-c wider tile", "claim_class": "B", "reason": "bench never ran"},
    )
    patch = (session / _noted(session)[5]["patches"][str(ws)]).read_text()
    assert "tile.py" in patch and ".pyc" not in patch and "run.log" not in patch
    _iteration(ws, 6, "m-c another norm", {"norm2.py": "n\n", pyc: "v3\n"})
    kept.after_pass(HOST, config, session, 6, {"decision": "KEEP"})
    assert _revisited(config, session, c, s, 8)["of"] == 5
    assert (ws / "tile.py").read_text() == "wide\n" and (ws / pyc).read_text() == "v3\n"
    assert not (ws / "run.log").exists()


def test_a_change_outlives_the_repository_that_held_its_commit(tmp_path):
    """An editable tree's repository is made again in a new container, and a workspace's when its history is not
    restored: the commits two notes named were gone at the revisit (``unknown revision``). The note keeps the change."""
    config, ws, session, c, s = _session(tmp_path)
    assert _noted(session)[3]["patches"] == {str(ws): "revisit/0003/0.patch"}
    shutil.rmtree(ws / ".git")
    _git(ws, "init", "-q")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-qm", "the same tree, in a new container")
    assert _revisited(config, session, c, s, 5)["of"] == 3
    assert _files(ws)["oproj.py"] == "fp8\n"


def test_a_note_without_its_patch_is_read_from_its_commit_and_passed_over_when_that_is_gone(tmp_path):
    """A session noted by an earlier Arbor has commits only."""
    config, ws, session, c, s = _session(tmp_path)
    doc = json.loads((session / kept.INVALIDS).read_text())
    doc[0].pop("patches")
    (session / kept.INVALIDS).write_text(json.dumps(doc))
    shutil.rmtree(session / kept.PATCHES)
    assert revisit._patches(revisit.Where(HOST, config, session), doc[0])[0][1].endswith(b"+fp8\n")  # from the commit
    shutil.rmtree(ws / ".git")
    _git(ws, "init", "-q")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-qm", "the same tree, in a new container")
    d.apply_output(d.Run(c, s, session), CLOSE_ALL, 4)
    s.iteration = 4
    assert revisit.arm(revisit.Where(HOST, config, session), 5, s, True) is None
    assert "its commit is not readable" in _noted(session)[3]["revisit"]["reason"]


def test_a_patch_too_large_for_the_session_is_not_kept_and_its_commit_is_read(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(kept, "MAX_PATCH_BYTES", 16)
    config, ws, session, c, s = _session(tmp_path)
    assert _noted(session)[3]["patches"] == {} and not (session / kept.PATCHES).exists()
    assert "is noted by its commit only (its patch is 0 MB, over the 0 MB a session keeps)" in capsys.readouterr().out
    assert _revisited(config, session, c, s, 5)["of"] == 3 and _files(ws)["oproj.py"] == "fp8\n"


def test_a_change_goes_back_byte_for_byte(tmp_path):
    """Read as text, a patch lost a lone carriage return to a line break (``corrupt patch``) and stopped at a byte
    that is not UTF-8."""
    config, ws, session, c, s = _session(tmp_path)
    kept.unnote(session, 3)
    raw = b"bar = 'a\rb'\r\nname = '\xff\xfe'  \n"
    (ws / "odd.py").write_bytes(raw)
    _iteration(ws, 4, "m-c odd bytes", {})
    kept.after_pass(
        HOST,
        config,
        session,
        4,
        {"decision": "INVALID", "change": "m-c odd bytes", "claim_class": "B", "reason": "bench never ran"},
    )
    assert not (ws / "odd.py").exists()
    assert _revisited(config, session, c, s, 6)["of"] == 4
    assert (ws / "odd.py").read_bytes() == raw


def test_why_a_change_does_not_apply_gives_the_errors_not_the_patch_lines_before_them():
    said = (
        "<stdin>:485: trailing whitespace.\n(APIServer pid=1) INFO 11-15 18:24:54 [api_utils.py:418] \n"
        "error: patch failed: renderers/base.py:63\nerror: renderers/base.py: patch does not apply\n"
    )
    assert revisit._why(said) == (
        "error: patch failed: renderers/base.py:63\nerror: renderers/base.py: patch does not apply"
    )
    assert revisit._why("git: not found\n") == "git: not found"


def test_a_pass_asks_for_a_revisit_with_where_the_session_s_tree_is(tmp_path, monkeypatch):
    """The pass's call of the revisit stands inside a catch that lets the round close as it did before: a call in
    another form than ``arm`` takes would be passed over without a word. So its form is held here."""
    from arbor import master
    from arbor.master import passes  # where a pass's stops live: they read these three names there
    from arbor.tests.test_pass_admission import _session as a_pass_session

    monkeypatch.setattr(passes, "_reload_measurement", lambda s: None)
    monkeypatch.setattr(passes, "_next_kind", lambda s, state: None)
    s = a_pass_session(tmp_path, iteration=3)
    s.campaign.config.update(docker_container=HOST, workspace_root="/ws")
    asked = []
    monkeypatch.setattr(revisit, "time_fits", lambda state, budget, start: (True, "time for it"))
    monkeypatch.setattr(revisit, "pending", lambda session: [{"iteration": 2}])
    monkeypatch.setattr(passes, "_last_that_fit", lambda *a, **k: True)
    monkeypatch.setattr(revisit, "arm", lambda *a, **k: asked.append((a, k)))
    master.before_pass(s)
    assert len(asked) == 1, "the pass asked for a revisit once"
    (where, iteration, state, ok), more = asked[0]
    assert where == revisit.Where(HOST, s.campaign.config, s.session_dir)
    assert isinstance(iteration, int) and state.iteration == 3 and ok is True and more == {"last": True}
