# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The integration (arbor/launcher/integrate.py): a round's additions stacked onto the master's tree, each A/B'd against the
tree so far, and booked in the master's session. Git is real (``@host`` workspaces, each a copy of one image); the A/B
is a fake that answers by the tree it is handed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arbor import interface, slots
from arbor.launcher import integrate
from arbor.execute.workspace import HOST
from arbor.state import CampaignState
from arbor.tests.test_slots import _container, _git, _image, _keep


def _world(tmp_path: Path, monkeypatch):
    """The master's workspace at a base with one KEEP, two slots prepared at that base, and the master's session at
    iteration 4. (config path, session, master workspace, slots, base commits)"""
    for k, v in (("NAME", "t"), ("EMAIL", "t@t")):
        monkeypatch.setenv(f"GIT_AUTHOR_{k}", v)
        monkeypatch.setenv(f"GIT_COMMITTER_{k}", v)
    image = _image(tmp_path)
    mine = _container(image, tmp_path / "master")
    _keep(mine, "attn.py", "SPLIT = 2\n", flags="--fast")
    config = {
        "docker_container": HOST,
        "workspace_root": str(mine),
        "port": 8000,
        "tp": 1,
        "workers": {
            "slots": [
                {
                    "docker_container": HOST,
                    "workspace_root": str(tmp_path / f"w{k}"),
                    "gpu_ids": str(k - 1),
                    "port": 8000 + 10 * k,
                }
                for k in (1, 2)
            ]
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    session = tmp_path / "session"
    session.mkdir()
    CampaignState(iteration=4, metric_name="tput", best_metric=100.0, baseline=100.0).save(session / "session.json")
    base = slots.export_base(config, tmp_path / "base")
    pair = slots.plan(config)
    at = []
    for s in pair:
        _container(image, Path(s.workspace))
        at.append(slots.prepare(s, base, "round 1"))
    return path, config, session, mine, pair, at


def test_an_a_b_that_could_not_judge_leaves_the_addition_unmeasured_and_its_directions_unsettled(
    tmp_path: Path, monkeypatch
) -> None:
    """Too few pairs, or no accuracy result: the measurement failed, not the addition. It was dropped as a REVERT, a
    judgement nobody made."""
    from arbor import directions

    path, config, session, mine, (w1, _w2), (a1, _a2) = _world(tmp_path, monkeypatch)
    adds = [_addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n")]
    doc = directions.new_doc()
    doc["directions"] = [
        {"id": "m-o1", "title": "split-k", "status": "done", "why": "kept at +3 %", "closed_by": "o1"},
        {"id": "m-o2", "title": "tables", "status": "done", "why": "kept", "closed_by": "o2"},
    ]
    directions.save(session, doc)
    calls: list = []

    done = integrate.run(
        path, session, 1, adds, integrate.Measuring(1e12, ab_run=_ab({"o1": ("incomplete", 0.0)}, calls))
    )

    [entry] = done["additions"]
    assert entry["outcome"] == "unmeasured" and done["kept"] == []
    assert (mine / "attn.py").read_text() != "SPLIT = 4\n" and _git(mine, "status", "--porcelain") == ""
    [row] = [r for r in CampaignState.load(session / "session.json").lessons if r.get("integration")]
    assert (row["decision"], row["verdict"], row["cause"], row["by"]) == (
        "INVALID",
        "NOT_MEASURED",
        "bench_failed+unasked",
        "harness",
    )
    marked = {d["id"]: d for d in directions.load(session)[0]["directions"]}
    assert marked["m-o1"]["unsettled"] is True and marked["m-o1"]["status"] == "done"
    assert "was not measured at the integration" in marked["m-o1"]["why"] and "unsettled" not in marked["m-o2"]


def _addition(
    tmp_path: Path, config: dict, slot, at: str, order: str, path: str, text: str, flags: str | None = None
) -> dict:
    theirs = Path(slot.workspace)
    (theirs / path).write_text(text)
    if flags is not None:
        (theirs / "arbor" / "config.json").write_text(json.dumps({"server_env": {}, "server_flags": flags}))
    _git(theirs, "add", "-A")
    _git(theirs, "commit", "-q", "-m", f"iter-1: {path}")
    add = slots.addition(slot, at, config, tmp_path / "adds" / f"{order}.patch")
    return {**add, "order": order, "directions": [f"m-{order}"], "keeps": [f"{path} {text.strip()}"]}


def _ab(answers: dict, calls: list):
    """An A/B whose verdict is ``answers``'s for the order in the current commit's message."""

    def run(config_path, out, deadline, asked):
        base, current, rounds = asked.base, asked.current, asked.rounds
        message = _git(
            Path(json.loads(Path(config_path).read_text())["workspace_root"]), "log", "-1", "--format=%s", current
        )
        order = message.split("order ")[1].split(" ")[0]
        calls.append((order, base[:7], current[:7], rounds))
        verdict, mean = answers[order]
        Path(out).mkdir(parents=True, exist_ok=True)
        return {"verdict": verdict, "current_mean": mean, "gain": round(mean / 100.0 - 1, 3)}, 0

    return run


def test_a_bench_that_divides_by_another_count_is_found_once_in_a_round(tmp_path: Path, monkeypatch) -> None:
    """It is the config's, not an addition's: each further addition's A/B was a boot and a replay to the same end."""
    path, config, session, mine, (w1, w2), (a1, a2) = _world(tmp_path, monkeypatch)
    adds = [
        _addition(tmp_path, config, w1, a1, "o1", "moe.py", "TABLE = 'tuned'\n"),
        _addition(tmp_path, config, w2, a2, "o2", "attn.py", "SPLIT = 8\n"),
    ]
    before = _git(mine, "rev-parse", "HEAD")
    calls: list = []

    def off(config_path, out, deadline, asked):
        calls.append(asked.current)
        Path(out).mkdir(parents=True, exist_ok=True)
        return {
            "verdict": "incomplete",
            "cause": "bench_divisor",
            "current_mean": None,
            "gain": None,
            "reason": "the bench divided by TP 4 and the server ran TP 8",
        }, 0

    doc = integrate.run(path, session, 1, adds, integrate.Measuring(1e12, ab_run=off))

    first, second = doc["additions"]
    assert len(calls) == 1 and calls[0], "the second addition was not booted and replayed to learn the same"
    assert first["outcome"] == second["outcome"] == "unmeasured"
    assert "the bench divided by TP 4" in first["reason"]
    assert second["reason"].startswith("not measured, as the addition before it: the bench divided by TP 4")
    assert _git(mine, "rev-parse", "HEAD") == before and doc["kept"] == []
    rows = [r for r in CampaignState.load(session / "session.json").lessons if r.get("integration")]
    assert len(rows) == 2, "each is booked: nothing was judged, and the next map may deal both again"


def test_one_not_measured_as_the_one_before_has_its_directions_unsettled(tmp_path: Path, monkeypatch) -> None:
    """The second addition never reached an A/B, so nobody judged what its worker kept: its directions are marked
    for the next map, as the first one's are."""
    from arbor import directions

    path, config, session, _mine, (w1, w2), (a1, a2) = _world(tmp_path, monkeypatch)
    adds = [
        _addition(tmp_path, config, w1, a1, "o1", "moe.py", "TABLE = 'tuned'\n"),
        _addition(tmp_path, config, w2, a2, "o2", "attn.py", "SPLIT = 8\n"),
    ]
    doc = directions.new_doc()
    doc["directions"] = [
        {"id": f"m-{order}", "title": order, "status": "done", "why": "kept", "closed_by": order}
        for order in ("o1", "o2")
    ]
    directions.save(session, doc)

    def off(config_path, out, deadline, asked):
        Path(out).mkdir(parents=True, exist_ok=True)
        return {
            "verdict": "incomplete",
            "cause": "bench_divisor",
            "current_mean": None,
            "gain": None,
            "reason": "the bench divided by TP 4 and the server ran TP 8",
        }, 0

    integrate.run(path, session, 1, adds, integrate.Measuring(1e12, ab_run=off))

    marked = {d["id"]: d for d in directions.load(session)[0]["directions"]}
    assert marked["m-o1"]["unsettled"] is True and marked["m-o2"]["unsettled"] is True
    assert "not measured, as the addition before it" in marked["m-o2"]["why"]


def test_two_workers_additions_stack_each_confirmed_by_its_own_a_b(tmp_path: Path, monkeypatch) -> None:
    path, config, session, mine, (w1, w2), (a1, a2) = _world(tmp_path, monkeypatch)
    adds = [
        _addition(tmp_path, config, w1, a1, "o1", "moe.py", "TABLE = 'tuned'\n", flags="--fast --graphs"),
        _addition(tmp_path, config, w2, a2, "o2", "attn.py", "SPLIT = 8\n"),
    ]
    before = _git(mine, "rev-parse", "HEAD")
    calls: list = []

    doc = integrate.run(
        path,
        session,
        1,
        adds,
        integrate.Measuring(
            1e12, ab_run=_ab({"o1": ("confirmed", 108.0), "o2": ("confirmed", 112.0)}, calls), rounds=2
        ),
    )

    assert [e["outcome"] for e in doc["additions"]] == ["kept", "kept"] and doc["kept"] == ["o1", "o2"]
    assert calls[0][1] == before[:7] and calls[1][1] == calls[0][2], "each against the tree integrated so far"
    assert [c[3] for c in calls] == [2, 2], "the config's ab_rounds"
    assert (mine / "moe.py").read_text() == "TABLE = 'tuned'\n" and (mine / "attn.py").read_text() == "SPLIT = 8\n"
    assert json.loads((mine / "arbor" / "config.json").read_text())["server_flags"] == "--fast --graphs"
    assert _git(mine, "log", "-2", "--format=%s").splitlines() == [
        "arbor integrate: order o2 (m-o2)",
        "arbor integrate: order o1 (m-o1)",
    ]
    state = CampaignState.load(session / "session.json")
    rows = [r for r in state.lessons if r.get("integration")]
    assert [(r["iteration"], r["decision"], r["metric"]) for r in rows] == [(5, "KEEP", 108.0), (6, "KEEP", 112.0)]
    assert rows[0]["change"].startswith("integrate order o1 (m-o1): moe.py") and state.best_metric == 112.0
    assert "moe.py" in (session / "landed.patch").read_text()
    assert integrate.load(session, 1)["head"] == _git(mine, "rev-parse", "HEAD")

    assert (
        integrate.run(path, session, 1, adds, integrate.Measuring(1e12, ab_run=_ab({}, calls))) and len(calls) == 2
    ), "run again: done"


def test_a_conflict_and_an_unconfirmed_addition_are_dropped_and_the_tree_is_what_was_kept(
    tmp_path: Path, monkeypatch
) -> None:
    path, config, session, mine, (w1, w2), (a1, a2) = _world(tmp_path, monkeypatch)
    adds = [
        _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"),
        _addition(tmp_path, config, w2, a2, "o2", "attn.py", "SPLIT = 16\n"),
    ]
    adds.append(_addition(tmp_path, config, w2, adds[1]["head"], "o3", "moe.py", "TABLE = 'slow'\n"))
    calls: list = []

    doc = integrate.run(
        path,
        session,
        1,
        adds,
        integrate.Measuring(1e12, ab_run=_ab({"o1": ("confirmed", 105.0), "o3": ("not_confirmed", 99.0)}, calls)),
    )

    outcome = {e["order"]: e for e in doc["additions"]}
    assert [outcome[o]["outcome"] for o in ("o1", "o2", "o3")] == ["kept", "conflict", "dropped"]
    assert outcome["o2"]["conflict"]["paths"] == ["attn.py"] and "attn.py" in outcome["o2"]["reason"]
    assert [c[0] for c in calls] == ["o1", "o3"], "a conflict is never measured"
    assert (mine / "attn.py").read_text() == "SPLIT = 4\n" and (mine / "moe.py").read_text() == "TABLE = 'stock'\n"
    assert _git(mine, "status", "--porcelain") == "", "nothing of the dropped ones is left in the tree"
    rows = [r for r in CampaignState.load(session / "session.json").lessons if r.get("integration")]
    assert [(r["decision"], r["iteration"]) for r in rows] == [("KEEP", 5), ("NOTE", 5), ("REVERT", 6)]


def test_a_run_stopped_between_an_outcome_and_its_row_books_it_once_and_measures_nothing_again(
    tmp_path: Path, monkeypatch
) -> None:
    """The row was booked before the record said the outcome: a stop between the two had the addition merged and
    measured again, and booked twice. The outcome is saved first; the next run finds it and books the row once."""
    import pytest

    path, config, session, mine, (w1, w2), (a1, a2) = _world(tmp_path, monkeypatch)
    adds = [
        _addition(tmp_path, config, w1, a1, "o1", "moe.py", "TABLE = 'tuned'\n", flags="--fast --graphs"),
        _addition(tmp_path, config, w2, a2, "o2", "attn.py", "SPLIT = 8\n"),
    ]
    calls: list = []
    answers = {"o1": ("confirmed", 108.0), "o2": ("confirmed", 112.0)}
    book = integrate._book

    def stopped(session_dir, entry, add):
        raise KeyboardInterrupt("stopped before the row")

    monkeypatch.setattr(integrate, "_book", stopped)
    with pytest.raises(KeyboardInterrupt):
        integrate.run(path, session, 1, adds, integrate.Measuring(1e12, ab_run=_ab(answers, calls), rounds=2))
    assert len(calls) == 1 and integrate.load(session, 1)["additions"][0]["outcome"] == "kept"
    assert not [r for r in CampaignState.load(session / "session.json").lessons if r.get("integration")]
    head = _git(mine, "rev-parse", "HEAD")

    monkeypatch.setattr(integrate, "_book", book)
    doc = integrate.run(path, session, 1, adds, integrate.Measuring(1e12, ab_run=_ab(answers, calls), rounds=2))

    assert [c[0] for c in calls] == ["o1", "o2"], "o1 is not measured again"
    assert _git(mine, "rev-parse", "HEAD~1") == head, "o1's tree stood; o2 went on top of it"
    rows = [r for r in CampaignState.load(session / "session.json").lessons if r.get("integration")]
    assert [(r["iteration"], r["decision"], r["metric"]) for r in rows] == [(5, "KEEP", 108.0), (6, "KEEP", 112.0)]
    assert [e.get("iteration") for e in doc["additions"]] == [5, 6]
    # Stopped after the row and before the record's iteration: nothing is booked again.
    record = integrate.load(session, 1)
    record["additions"][1].pop("iteration")
    integrate._save(session, 1, record)
    doc = integrate.run(path, session, 1, adds, integrate.Measuring(1e12, ab_run=_ab(answers, calls), rounds=2))
    assert len(calls) == 2 and [e.get("iteration") for e in doc["additions"]] == [5, 6]
    assert len([r for r in CampaignState.load(session / "session.json").lessons if r.get("integration")]) == 2


# ── an addition's change to an editable package (arbor.host 2.84) ──────────────────────────────────────────────


def _pk_world(tmp_path: Path, monkeypatch, **package):
    """``_world`` with one tracked package (``aiter``) in the master, at its kept point, and round 1's base record
    naming that kept tree. (config path, config, session, master workspace, package tree, a slot, its base, the
    package's kept tree hash)"""
    import shutil

    from arbor.execute import kept, trees
    from arbor.tests.test_slots_packages import _package

    path, config, session, mine, (w1, _w2), (a1, _a2) = _world(tmp_path, monkeypatch)
    pkg = tmp_path / "master-aiter"
    shutil.copytree(_package(tmp_path / "pkg-image"), pkg)
    config["editable_packages"] = [{"name": "vllm", "path": str(mine)}, {"name": "aiter", "path": str(pkg), **package}]
    path.write_text(json.dumps(config))
    trees.ensure(HOST, config, session)
    kept.record(HOST, config, session)
    kept_tree = _git(pkg, "rev-parse", "HEAD^{tree}")
    base = integrate.where(session, 1) / "base"
    base.mkdir(parents=True)
    (base / "base.json").write_text(json.dumps({"packages": [{"name": "aiter", "kept_tree": kept_tree}]}))
    return path, config, session, mine, pkg, w1, a1, kept_tree


def _pk_patch(tmp_path: Path, pkg: Path, file: str, text: str, name: str = "p") -> str:
    """A worker's change to the package, as its addition carries it: a patch against the tree ``pkg`` stands on."""
    import shutil
    import subprocess

    scratch = tmp_path / f"scratch-{name}"
    shutil.copytree(pkg, scratch)
    (scratch / file).write_text(text)
    subprocess.run(["git", "-C", str(scratch), "add", "-A"], check=True)
    out = tmp_path / f"addition-{name}.patch"
    out.write_bytes(
        subprocess.run(
            ["git", "-C", str(scratch), "diff", "--cached", "--binary", "HEAD"], capture_output=True, check=True
        ).stdout
    )
    return str(out)


def _with_package(add: dict, patch: str, base_tree: str) -> dict:
    return {
        **add,
        "packages": [
            {
                "name": "aiter",
                "path": "/slot/aiter",
                "tree": "t" * 40,
                "base": "b" * 40,
                "base_tree": base_tree,
                "head": "h" * 40,
                "patch": patch,
            }
        ],
    }


def _ab_arms(verdict: str, seen: list, pkg: Path):
    """An A/B that answers ``verdict`` and notes each call's arms and where the package's tree stood."""

    def run(config_path, out, deadline, asked):
        seen.append({"arms": asked.arms, "at": _git(pkg, "rev-parse", "HEAD"), "ops": (pkg / "ops.py").read_text()})
        Path(out).mkdir(parents=True, exist_ok=True)
        return {"verdict": verdict, "current_mean": 108.0, "gain": 0.08}, 0

    return run


def test_a_kept_addition_s_package_change_is_a_commit_in_the_package_and_its_libraries_are_built_anew(
    tmp_path: Path, monkeypatch
) -> None:
    """The addition is one unit: the workspace's patch and the package's go on for the candidate arm together.
    The A/B starts with the package at the kept point (the base arm serves the libraries built from it), and is
    given each arm's commit. Kept, the package's tree moves to the addition's commit, and what was built from the
    sources it changed is removed."""
    path, config, session, mine, pkg, w1, a1, kept_tree = _pk_world(tmp_path, monkeypatch)
    before = _git(pkg, "rev-parse", "HEAD")
    add = _with_package(
        _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"),
        _pk_patch(tmp_path, pkg, "ops.py", "FUSED = True\n"),
        kept_tree,
    )
    seen: list = []

    done = integrate.run(path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab_arms("confirmed", seen, pkg)))

    [entry] = done["additions"]
    [made] = entry["packages"]
    assert (
        entry["outcome"] == "kept"
        and made == {"name": "aiter", "path": str(pkg), "before": before, "commit": made["commit"]}
        and made["commit"] != before
    )
    assert seen == [
        {
            "arms": {"base": {str(pkg): before}, "current": {str(pkg): made["commit"]}},
            "at": before,
            "ops": "FUSED = False\n",
        }
    ], "the A/B starts at the kept point, and is told both arms"
    assert _git(pkg, "rev-parse", "HEAD") == made["commit"] and (pkg / "ops.py").read_text() == "FUSED = True\n"
    assert _git(pkg, "status", "--porcelain") == "" and _git(pkg, "for-each-ref", "refs/arbor") == ""
    assert not (pkg / "lib" / "k.so").exists(), "built from the earlier sources: the next server builds it"
    from arbor.execute import kept

    point = kept.load(session)
    assert point["trees"][str(pkg)] == made["commit"] and point["workspace"] == _git(mine, "rev-parse", "HEAD"), (
        "the session's kept record is at the keep: a restore and the next round's base take it"
    )
    assert (mine / "attn.py").read_text() == "SPLIT = 4\n"
    rows = [r for r in CampaignState.load(session / "session.json").lessons if r.get("integration")]
    assert [r["decision"] for r in rows] == ["KEEP"]


def test_a_dropped_addition_leaves_the_package_and_its_libraries_as_they_were(tmp_path: Path, monkeypatch) -> None:
    path, config, session, mine, pkg, w1, a1, kept_tree = _pk_world(tmp_path, monkeypatch)
    before, head = _git(pkg, "rev-parse", "HEAD"), _git(mine, "rev-parse", "HEAD")
    add = _with_package(
        _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"),
        _pk_patch(tmp_path, pkg, "ops.py", "FUSED = True\n"),
        kept_tree,
    )
    seen: list = []
    done = integrate.run(
        path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab_arms("not_confirmed", seen, pkg))
    )
    assert done["additions"][0]["outcome"] == "dropped" and len(seen) == 1
    assert _git(pkg, "rev-parse", "HEAD") == before and (pkg / "ops.py").read_text() == "FUSED = False\n"
    assert (pkg / "lib" / "k.so").exists() and _git(pkg, "for-each-ref", "refs/arbor") == ""
    assert _git(mine, "rev-parse", "HEAD") == head, "the workspace's part came off with it"


def test_a_package_patch_that_does_not_apply_drops_the_whole_addition_as_a_conflict(
    tmp_path: Path, monkeypatch
) -> None:
    """An earlier addition of the round changed the same line of the package. Nothing of this one stays: the
    workspace's part, which merged, comes off too, and the conflict names the package."""
    path, config, session, mine, pkg, w1, a1, kept_tree = _pk_world(tmp_path, monkeypatch)
    patch = _pk_patch(tmp_path, pkg, "ops.py", "FUSED = True\n")
    (pkg / "ops.py").write_text("FUSED = None\n")
    _git(pkg, "add", "-A")
    _git(pkg, "commit", "-q", "-m", "an earlier addition of the round")
    before, head = _git(pkg, "rev-parse", "HEAD"), _git(mine, "rev-parse", "HEAD")
    add = _with_package(_addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"), patch, kept_tree)
    seen: list = []
    done = integrate.run(path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab_arms("confirmed", seen, pkg)))
    [entry] = done["additions"]
    assert entry["outcome"] == "conflict" and entry["conflict"]["tree"] == "aiter" and seen == []
    assert "does not merge in the package aiter" in entry["reason"]
    assert _git(pkg, "rev-parse", "HEAD") == before and (pkg / "ops.py").read_text() == "FUSED = None\n"
    assert _git(pkg, "status", "--porcelain") == "" and _git(mine, "rev-parse", "HEAD") == head
    assert (mine / "attn.py").read_text() != "SPLIT = 4\n"


def test_an_addition_made_against_another_base_than_this_round_s_is_not_integrated(tmp_path: Path, monkeypatch) -> None:
    """Its package entry's `base_tree` is not this round's kept tree for the package. Nothing of it is applied or
    measured, and the entry and its row say why in a word a script can count."""
    path, config, session, mine, pkg, w1, a1, kept_tree = _pk_world(tmp_path, monkeypatch)
    head = _git(mine, "rev-parse", "HEAD")
    add = _with_package(
        _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"),
        _pk_patch(tmp_path, pkg, "ops.py", "FUSED = True\n"),
        "0" * 40,
    )
    seen: list = []
    done = integrate.run(path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab_arms("confirmed", seen, pkg)))
    [entry] = done["additions"]
    assert (entry["outcome"], entry["because"], entry["package"]) == ("not_integrated", "other_tree", "aiter")
    assert "made against another base than this round's" in entry["reason"] and seen == []
    assert _git(mine, "rev-parse", "HEAD") == head and (pkg / "ops.py").read_text() == "FUSED = False\n"
    [row] = [r for r in CampaignState.load(session / "session.json").lessons if r.get("integration")]
    assert row["decision"] == "NOTE" and row["integration"] == {
        "order": "o1",
        "outcome": "not_integrated",
        "because": "other_tree",
        "package": "aiter",
    }
    # A package the master's config does not track is another fault, with another remedy, and its own word.
    alien = {**add, "order": "o2", "packages": [{**add["packages"][0], "name": "other", "base_tree": kept_tree}]}
    done = integrate.run(
        path, session, 1, [add, alien], integrate.Measuring(1e12, ab_run=_ab_arms("confirmed", seen, pkg))
    )
    assert [(e["because"], e["package"]) for e in done["additions"]] == [
        ("other_tree", "aiter"),
        ("untracked", "other"),
    ]
    assert "disagree" in done["additions"][1]["reason"] and seen == []


def test_a_package_that_only_a_rebuild_command_builds_is_not_integrated_when_its_sources_change(
    tmp_path: Path, monkeypatch
) -> None:
    """Nothing in Arbor runs a package's `rebuild` command, so a change to what its libraries are built from would
    be measured on the kept libraries. A change to its Python alone is integrated as any other."""
    path, config, session, mine, pkg, w1, a1, kept_tree = _pk_world(tmp_path, monkeypatch, rebuild="make -C csrc")
    compiled = _with_package(
        _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"),
        _pk_patch(tmp_path, pkg, "csrc/k.c", "int k(void) { return 2; }\n", "c"),
        kept_tree,
    )
    seen: list = []
    done = integrate.run(
        path, session, 1, [compiled], integrate.Measuring(1e12, ab_run=_ab_arms("confirmed", seen, pkg))
    )
    [entry] = done["additions"]
    assert (entry["outcome"], entry["because"], entry["package"]) == ("not_integrated", "no_builder", "aiter")
    assert "has a `rebuild` command" in entry["reason"] and "csrc/k.c" in entry["reason"] and seen == []
    assert "State the package's `sources` and `built_into` and drop `rebuild`" in entry["reason"]
    python = {
        **_with_package(compiled, _pk_patch(tmp_path, pkg, "ops.py", "FUSED = True\n", "py"), kept_tree),
        "order": "o2",
        "patch": None,
    }
    done = integrate.run(
        path, session, 1, [compiled, python], integrate.Measuring(1e12, ab_run=_ab_arms("confirmed", seen, pkg))
    )
    assert [e["outcome"] for e in done["additions"]] == ["not_integrated", "kept"] and len(seen) == 1
    assert (pkg / "ops.py").read_text() == "FUSED = True\n"


def test_a_keep_whose_libraries_cannot_be_removed_is_taken_off_again_and_stops_the_run(
    tmp_path: Path, monkeypatch
) -> None:
    """Sources moved and libraries not is the one state this integration exists to prevent. A removal that fails
    after a confirmed A/B must not leave it behind a printed line: nothing of the addition stays in any tree, no
    KEEP is booked, and the round stops as when a tree cannot be put back."""
    from arbor.execute import arms, kept

    path, config, session, mine, pkg, w1, a1, kept_tree = _pk_world(tmp_path, monkeypatch)
    before, head = _git(pkg, "rev-parse", "HEAD"), _git(mine, "rev-parse", "HEAD")
    add = _with_package(
        _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"),
        _pk_patch(tmp_path, pkg, "ops.py", "FUSED = True\n"),
        kept_tree,
    )

    def fails(container, lib):
        raise RuntimeError("read-only file system")

    monkeypatch.setattr(arms, "_clear", fails)
    seen: list = []
    done = integrate.run(path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab_arms("confirmed", seen, pkg)))
    [entry] = done["additions"]
    assert done.get("restore_failed") is True and entry["outcome"] is None and len(seen) == 1
    assert "the keep could not be completed" in entry["reason"] and "read-only file system" in entry["reason"]
    assert _git(pkg, "rev-parse", "HEAD") == before and (pkg / "ops.py").read_text() == "FUSED = False\n"
    assert (pkg / "lib" / "k.so").exists(), "sources and libraries agree: both the kept point's"
    assert _git(mine, "rev-parse", "HEAD") == head and _git(pkg, "for-each-ref", "refs/arbor") == ""
    assert [r for r in CampaignState.load(session / "session.json").lessons if r.get("integration")] == []
    assert kept.load(session)["trees"][str(pkg)] == before, "the kept record did not move"


def test_a_record_with_no_tree_to_hold_a_change_to_is_not_integrated(tmp_path: Path, monkeypatch) -> None:
    """An addition or a base written before 2.83 has no tree hash for the package. A merge that applies is no proof
    of the base the patch was made against, and a kept patch is not taken back later."""
    path, config, session, mine, pkg, w1, a1, kept_tree = _pk_world(tmp_path, monkeypatch)
    add = _with_package(
        _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"),
        _pk_patch(tmp_path, pkg, "ops.py", "FUSED = True\n"),
        kept_tree,
    )
    del add["packages"][0]["base_tree"]
    seen: list = []
    done = integrate.run(path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab_arms("confirmed", seen, pkg)))
    [entry] = done["additions"]
    assert (entry["outcome"], entry["because"], entry["package"]) == ("not_integrated", "unchecked", "aiter")
    assert "has no `base_tree`" in entry["reason"] and "before `arbor.host` 2.83" in entry["reason"] and seen == []
    # The same when it is the round's base record that has no kept tree for the package.
    (integrate.where(session, 1) / "base" / "base.json").write_text(json.dumps({"packages": [{"name": "aiter"}]}))
    other = {**_with_package(add, add["packages"][0]["patch"], kept_tree), "order": "o2"}
    done = integrate.run(
        path, session, 1, [add, other], integrate.Measuring(1e12, ab_run=_ab_arms("confirmed", seen, pkg))
    )
    assert done["additions"][1]["because"] == "unchecked" and "no `kept_tree`" in done["additions"][1]["reason"]
    assert seen == [] and (pkg / "ops.py").read_text() == "FUSED = False\n"


def test_a_keep_s_package_files_are_captured_at_the_keep_and_again_when_the_round_is_taken_up(
    tmp_path: Path, monkeypatch
) -> None:
    """A kill between the kept record's move and the capture leaves the captured files one keep behind, and a
    container lost then would restore the package without the keep. The capture is the keep's own step, and a
    round taken up again repeats it."""
    from arbor.execute import kept, packages

    path, config, session, mine, pkg, w1, a1, kept_tree = _pk_world(tmp_path, monkeypatch)
    add = _with_package(
        _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"),
        _pk_patch(tmp_path, pkg, "ops.py", "FUSED = True\n"),
        kept_tree,
    )
    plain = _addition(tmp_path, config, w1, a1, "o2", "moe.py", "TILE = 8\n")
    captured: list = []
    monkeypatch.setattr(
        packages,
        "capture",
        lambda container, cfg, session_dir: captured.append(kept.load(session_dir)["trees"][str(pkg)]) or {},
    )
    seen: list = []
    done = integrate.run(path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab_arms("confirmed", seen, pkg)))
    commit = done["additions"][0]["packages"][0]["commit"]
    assert captured == [commit], "captured once, after the kept record moved to the keep"
    # Taken up again (the same deliveries given after a kill): the keep's record and capture are done again, and
    # nothing is measured twice. A kept addition with no package's change captures nothing.
    done = integrate.run(
        path, session, 1, [add, plain], integrate.Measuring(1e12, ab_run=_ab({"o2": ("confirmed", 109.0)}, calls := []))
    )
    assert captured == [commit, commit] and len(seen) == 1 and [c[0] for c in calls] == ["o2"]
    assert [e["outcome"] for e in done["additions"]] == ["kept", "kept"]


def test_a_package_patch_that_cannot_be_read_is_a_conflict_and_never_a_crash(tmp_path: Path, monkeypatch) -> None:
    """On a node the master died reading a package's patch by a path that was relative to the session, and each
    restart ran into the same file. The intake now resolves the path; a file that is not there at the merge all
    the same drops the addition and says which patch."""
    path, config, session, mine, pkg, w1, a1, kept_tree = _pk_world(tmp_path, monkeypatch)
    head, before = _git(mine, "rev-parse", "HEAD"), _git(pkg, "rev-parse", "HEAD")
    add = _with_package(
        _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"),
        "workers/o1/addition-aiter.patch",
        kept_tree,
    )
    seen: list = []
    done = integrate.run(path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab_arms("confirmed", seen, pkg)))
    [entry] = done["additions"]
    assert entry["outcome"] == "conflict" and entry["conflict"]["tree"] == "aiter" and seen == []
    assert "its patch cannot be read (workers/o1/addition-aiter.patch)" in entry["reason"]
    assert _git(mine, "rev-parse", "HEAD") == head and _git(pkg, "rev-parse", "HEAD") == before


def test_a_run_cut_inside_the_packages_merge_is_taken_up_from_the_trees_before_the_addition(
    tmp_path: Path, monkeypatch
) -> None:
    """The workspace's part is merged and committed, then the master dies in a package's tree with a patch half
    applied. Started again, it must not merge the addition a second time on top of itself."""
    import pytest

    path, config, session, mine, pkg, w1, a1, kept_tree = _pk_world(tmp_path, monkeypatch)
    head = _git(mine, "rev-parse", "HEAD")
    add = _with_package(
        _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"),
        _pk_patch(tmp_path, pkg, "ops.py", "FUSED = True\n"),
        kept_tree,
    )
    real = integrate.merge_packages

    def dies(container, cfg, addition, message):
        (pkg / "ops.py").write_text("half applied\n")
        raise RuntimeError("killed")

    monkeypatch.setattr(integrate, "merge_packages", dies)
    seen: list = []
    with pytest.raises(RuntimeError, match="killed"):
        integrate.run(path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab_arms("confirmed", seen, pkg)))
    assert _git(mine, "rev-parse", "HEAD") != head and (pkg / "ops.py").read_text() == "half applied\n"

    monkeypatch.setattr(integrate, "merge_packages", real)
    done = integrate.run(path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab_arms("confirmed", seen, pkg)))

    [entry] = done["additions"]
    assert entry["outcome"] == "kept" and entry["before"] == head and len(seen) == 1
    assert seen[0]["ops"] == "FUSED = False\n", "the package was put back at the kept point before the merge"
    assert (pkg / "ops.py").read_text() == "FUSED = True\n" and _git(pkg, "status", "--porcelain") == ""
    merged = [line for line in _git(mine, "log", "--format=%s").splitlines() if "order o1" in line]
    assert len(merged) == 1, "merged once: the first try's commit was taken off"
    assert _git(mine, "rev-parse", "HEAD~1") == head


def _with_sources(session: Path, add: dict, base_commit: str | None, **read) -> dict:
    """``add`` as an addition that read one pinned source (``kernels``), with round 1's base record saying where
    the master's copy stood (``base_commit``; None for a base that recorded none)."""
    source = {"name": "kernels", "path": "/mnt/shared/kernels", "commit": "c" * 40, "clean": True, **read}
    base = integrate.where(session, 1) / "base"
    base.mkdir(parents=True, exist_ok=True)
    recorded = [{**source, "commit": base_commit, "clean": True}] if base_commit else []
    (base / "base.json").write_text(json.dumps({"sources": recorded}))
    return {**add, "sources": [source]}


def _stands(monkeypatch, commit: str | None = "c" * 40, clean: bool | None = True, moves_to: str | None = None):
    """What the master's container holds of ``kernels`` when the integration reads it: ``commit`` at every read, or
    ``moves_to`` from the second read on (a checkout its owner moved while the A/B ran)."""
    reads: list = []

    def now(config, container):
        reads.append(container)
        at = moves_to if moves_to and len(reads) > 1 else commit
        return {"kernels": {"name": "kernels", "path": "/mnt/shared/kernels", "commit": at, "clean": clean}}

    monkeypatch.setattr(integrate, "_sources_now", now)
    return reads


@pytest.mark.parametrize(
    "base_commit, read, because, said",
    [
        ("d" * 40, {}, "source_moved", "another commit than the master would measure it on"),
        ("c" * 40, {"clean": False}, "source_changed", "content that is in no commit"),
        ("c" * 40, {"commit": None, "clean": None}, "source_unpinned", "is no git checkout where the worker read it"),
        (None, {}, "source_unrecorded", "the round's base recorded no commit"),
    ],
)
def test_an_addition_whose_pinned_source_does_not_stand_where_the_base_recorded_it_is_not_integrated(
    tmp_path: Path, monkeypatch, base_commit, read, because, said
) -> None:
    """What a candidate read from a checkout is in no patch. Measured on another commit of it than the worker's, or
    on content in no commit, the A/B's candidate arm is not the candidate: nothing is applied or measured, and the
    entry and its row say which source and why."""
    path, config, session, mine, (w1, _w2), (a1, _a2) = _world(tmp_path, monkeypatch)
    head = _git(mine, "rev-parse", "HEAD")
    add = _with_sources(
        session, _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"), base_commit, **read
    )
    calls: list = []
    done = integrate.run(
        path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab({"o1": ("confirmed", 108.0)}, calls))
    )
    [entry] = done["additions"]
    assert (entry["outcome"], entry["because"], entry["source"]) == ("not_integrated", because, "kernels")
    assert said in entry["reason"] and "package" not in entry and calls == []
    assert _git(mine, "rev-parse", "HEAD") == head and done["kept"] == []
    assert interface.check_record("integration", done) == [], interface.check_record("integration", done)
    [row] = [r for r in CampaignState.load(session / "session.json").lessons if r.get("integration")]
    assert row["decision"] == "NOTE" and row["integration"] == {
        "order": "o1",
        "outcome": "not_integrated",
        "because": because,
        "source": "kernels",
    }


def test_a_merged_addition_says_the_commit_of_each_source_its_candidate_read(tmp_path: Path, monkeypatch) -> None:
    """The source stood where the round's base recorded it: the addition is measured as any other, and its entry
    keeps the commit a KEEP was measured on. An addition that names no source is not held to any."""
    path, config, session, mine, (w1, w2), (a1, a2) = _world(tmp_path, monkeypatch)
    one = _with_sources(session, _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"), "c" * 40)
    two = _addition(tmp_path, config, w2, a2, "o2", "moe.py", "FUSED = True\n")
    reads = _stands(monkeypatch)
    calls: list = []
    done = integrate.run(
        path,
        session,
        1,
        [one, two],
        integrate.Measuring(1e12, ab_run=_ab({"o1": ("confirmed", 108.0), "o2": ("confirmed", 109.0)}, calls)),
    )
    first, second = done["additions"]
    assert first["outcome"] == second["outcome"] == "kept" and [c[0] for c in calls] == ["o1", "o2"]
    assert first["sources"] == [{"name": "kernels", "path": "/mnt/shared/kernels", "commit": "c" * 40}]
    assert "sources" not in second and "source" not in first
    assert len(reads) == 2, "read before the merge and after the A/B, for the addition that names a source only"
    assert interface.check_record("integration", done) == [], interface.check_record("integration", done)


@pytest.mark.parametrize(
    "now, because, said",
    [
        ({"commit": "e" * 40}, "source_moved", "stands at eeeeeeeeee in the master's container now"),
        ({"commit": None, "clean": None}, "source_moved", "stands at no commit in the master's container now"),
        ({"clean": False}, "source_changed", "in the master's container now"),
        ({"clean": None}, "source_changed", "cannot be compared with it"),
    ],
)
def test_a_source_that_moved_after_the_worker_read_it_is_not_measured(
    tmp_path: Path, monkeypatch, now, because, said
) -> None:
    """The base's record and the addition's agree, and both are of the past: the checkout's owner moved it after
    the worker ended. Measured, the A/B would serve the new commit, and a KEEP would name the old one."""
    path, config, session, mine, (w1, _w2), (a1, _a2) = _world(tmp_path, monkeypatch)
    head = _git(mine, "rev-parse", "HEAD")
    add = _with_sources(session, _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"), "c" * 40)
    _stands(monkeypatch, **now)
    calls: list = []
    done = integrate.run(
        path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab({"o1": ("confirmed", 108.0)}, calls))
    )
    [entry] = done["additions"]
    assert (entry["outcome"], entry["because"], entry["source"]) == ("not_integrated", because, "kernels")
    assert said in entry["reason"] and calls == [] and "sources" not in entry
    assert _git(mine, "rev-parse", "HEAD") == head and done["kept"] == []
    assert interface.check_record("integration", done) == [], interface.check_record("integration", done)


def test_a_real_checkout_committed_between_the_addition_and_the_integration(tmp_path: Path, monkeypatch) -> None:
    """The same, with nothing faked: a checkout on disk, read by ``slots.sources`` for the base, for the addition
    and by the integration; a commit lands in it between the last two."""
    path, config, session, mine, (w1, _w2), (a1, _a2) = _world(tmp_path, monkeypatch)
    lib = tmp_path / "shared" / "kernels"
    lib.mkdir(parents=True)
    (lib / "kernel.py").write_text("KERNEL = 1\n")
    for args in (("init", "-q"), ("add", "-A"), ("commit", "-q", "-m", "the library")):
        _git(lib, *args)
    config = {**config, "pinned_sources": [{"name": "kernels", "path": str(lib)}]}
    Path(path).write_text(json.dumps(config))
    read = slots.sources(config, HOST)
    assert read[0]["commit"] and read[0]["clean"] is True
    base = integrate.where(session, 1) / "base"
    base.mkdir(parents=True, exist_ok=True)
    (base / "base.json").write_text(json.dumps({"sources": read}))
    add = {**_addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"), "sources": read}
    (lib / "kernel.py").write_text("KERNEL = 2\n")
    _git(lib, "commit", "-q", "-am", "the owner pulls")
    calls: list = []

    done = integrate.run(
        path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab({"o1": ("confirmed", 108.0)}, calls))
    )

    [entry] = done["additions"]
    assert (entry["outcome"], entry["because"]) == ("not_integrated", "source_moved") and calls == []
    assert read[0]["commit"][:10] in entry["reason"] and _git(lib, "rev-parse", "HEAD")[:10] in entry["reason"]


def test_a_source_that_moves_while_the_a_b_runs_leaves_the_addition_unmeasured(tmp_path: Path, monkeypatch) -> None:
    """Read before the merge it stood where the worker left it; read after the A/B it does not. The arms did not all
    serve one commit, so a confirmed verdict is of no one tree: the addition comes off and is not kept."""
    from arbor import directions

    path, config, session, mine, (w1, _w2), (a1, _a2) = _world(tmp_path, monkeypatch)
    head = _git(mine, "rev-parse", "HEAD")
    add = _with_sources(session, _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"), "c" * 40)
    doc = directions.new_doc()
    doc["directions"] = [{"id": "m-o1", "title": "split-k", "status": "done", "why": "kept at +3 %", "closed_by": "o1"}]
    directions.save(session, doc)
    _stands(monkeypatch, moves_to="f" * 40)
    calls: list = []

    done = integrate.run(
        path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab({"o1": ("confirmed", 108.0)}, calls))
    )

    [entry] = done["additions"]
    assert entry["outcome"] == "unmeasured" and done["kept"] == [] and len(calls) == 1
    assert "moved while the A/B ran (from cccccccccc to ffffffffff)" in entry["reason"]
    assert _git(mine, "rev-parse", "HEAD") == head and _git(mine, "status", "--porcelain") == ""
    assert directions.load(session)[0]["directions"][0]["unsettled"] is True
    assert interface.check_record("integration", done) == [], interface.check_record("integration", done)


def test_a_base_that_recorded_changed_files_is_not_measured_against(tmp_path: Path, monkeypatch) -> None:
    path, config, session, mine, (w1, _w2), (a1, _a2) = _world(tmp_path, monkeypatch)
    add = _with_sources(session, _addition(tmp_path, config, w1, a1, "o1", "attn.py", "SPLIT = 4\n"), "c" * 40)
    record = integrate.where(session, 1) / "base" / "base.json"
    doc = json.loads(record.read_text())
    doc["sources"][0]["clean"] = False
    record.write_text(json.dumps(doc))
    _stands(monkeypatch)
    calls: list = []
    done = integrate.run(
        path, session, 1, [add], integrate.Measuring(1e12, ab_run=_ab({"o1": ("confirmed", 108.0)}, calls))
    )
    [entry] = done["additions"]
    assert (entry["outcome"], entry["because"]) == ("not_integrated", "source_changed") and calls == []
    assert "in the round's base" in entry["reason"]


def test_a_kept_addition_whose_a_b_summary_holds_no_mean_is_booked_at_zero(tmp_path):
    """The state refuses a KEEP given no reading (arbor/state.py). An addition the A/B confirmed is booked all the
    same when the summary it came from holds no mean: at 0.0, as a KEEP with no reading always was booked here."""
    state = CampaignState(metric_direction="max")
    state.record_baseline(100.0)
    state.save(tmp_path / "session.json")
    entry = {"order": 1, "outcome": integrate.KEPT, "metric": None, "reason": "the candidate is ahead"}
    integrate._book(tmp_path, entry, {"order": 1, "directions": ["m-x"], "keeps": []})
    row = CampaignState.load(tmp_path / "session.json").lessons[-1]
    assert (row["verdict"], row["metric"], row["integration"]["order"]) == ("KEEP", 0.0, 1)
    assert entry["iteration"] == 1
