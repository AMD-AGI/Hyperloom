# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``arbor check --split workers``: what a start whose master deals its map to workers in slots would meet. The
plan's limits gain the workers, their reserve and a worker's time; a ``workers`` block that is missing or does not
plan refuses; a campaign whose time is under its reserve is warned about before it runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from arbor.cli import check, plan
from arbor.launcher import rounds
from arbor.tests.test_dealer import _world

AB = 60.0 * rounds.KNOBS["round_ab_minutes"]


def _config(tmp_path: Path, monkeypatch, **changes) -> Path:
    """The dealer tests' campaign (two slots, orders of one direction), with ``changes`` to its config: a key of the
    ``workers`` block when the block has it, else of the config; None removes the key."""
    cfg, *_ = _world(tmp_path, monkeypatch, {})
    monkeypatch.delenv("ARBOR_SPLIT", raising=False)
    raw = json.loads(cfg.read_text())
    for key, value in changes.items():
        where = raw["workers"] if key in ("reserve_minutes", "slots", "size") else raw
        if value is None:
            where.pop(key, None)
        else:
            where[key] = value
    cfg.write_text(json.dumps(raw))
    return cfg


def _said(doc: dict) -> list[str]:
    """The check's warnings, less the two the tests' pack always has (its schema, its accuracy gate)."""
    return [w for w in doc["warnings"] if not w.startswith("pack serve-pack:")]


def _lane_pack(tmp_path: Path) -> None:
    """The campaign's pack asks for the kernel lane by default."""
    path = tmp_path / "arbor" / "packs" / "serve-pack" / "pack.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["policy"] = {**(doc.get("policy") or {}), "kernel_lane": "turns"}
    path.write_text(yaml.dump(doc))


def test_the_plan_s_limits_gain_the_workers_only_when_the_master_deals(tmp_path, monkeypatch):
    cfg = _config(tmp_path, monkeypatch, reserve_minutes=None, time_budget_minutes=600)

    doc = check.check(str(cfg), flags=check.Flags(split="workers"))

    assert doc["ok"] and _said(doc) == [] and doc["runs_under"] == "process", doc["warnings"]
    assert doc["plan"]["bounds"]["workers"] == {
        "slots": [{"name": "w1", "gpu_ids": [0]}, {"name": "w2", "gpu_ids": [1]}],
        "size": 1,
        "reserve_s": 2 * AB,
        "reserve_from": "default",
        "ab_s": AB,
        "ab_from": "default",
        "iteration_s": 3600.0,
        "iteration_from": "default",
        "floor_s": 2 * AB,
        "worker_s": 600 * 60 - 2 * AB,
    }
    said = plan.text(doc["plan"])
    assert "**2 workers at once,** one in each slot (w1 on cards 0; w2 on cards 1), up to 1 directions an order" in said
    assert "keeps 300 minutes before the campaign's end" in said and "a worker has 300 minutes" in said
    assert "one A/B of 150 minutes for each slot, a default that nothing of this campaign states" in said
    # Any other split: nothing of the workers, though the config has the block.
    for split in (None, "loop", "processes"):
        assert "workers" not in check.check(str(cfg), flags=check.Flags(split=split))["plan"]["bounds"]
    # The environment's split counts as the flag does, as for `arbor run`.
    monkeypatch.setenv("ARBOR_SPLIT", "workers")
    assert check.check(str(cfg))["plan"]["bounds"]["workers"]["size"] == 1


def test_a_campaign_with_no_deadline_bounds_its_workers_by_their_orders(tmp_path, monkeypatch):
    cfg = _config(tmp_path, monkeypatch, reserve_minutes=None, time_budget_minutes="none")
    doc = check.check(str(cfg), flags=check.Flags(split="workers"))
    assert doc["ok"] and _said(doc) == []
    assert doc["plan"]["bounds"]["workers"]["worker_s"] is None
    assert "a worker is bounded by its order alone: the campaign has no deadline" in plan.text(doc["plan"])


def test_a_campaign_whose_time_is_under_its_reserve_is_warned_before_it_runs(tmp_path, monkeypatch):
    """The start is not refused: the run starts, its master deals no round, and it ends `done` at once. A person
    learns it here, with the two numbers and the keys that change it."""
    cfg = _config(tmp_path, monkeypatch, reserve_minutes=None, time_budget_minutes=240)

    doc = check.check(str(cfg), flags=check.Flags(split="workers"))

    assert doc["ok"] and doc["refused"] == [] and len(_said(doc)) == 1
    warning = _said(doc)[0]
    assert (
        "the campaign has 240 minutes left and its integration's reserve is 300: the master deals no round" in warning
    ), "what is left: true for a session that has spent part of its budget too"
    assert "The reserve is one A/B of 150 min for each slot, a default nothing of this campaign states" in warning
    assert "`workers.reserve_minutes` in the config states another, and so does a longer time budget" in warning
    assert doc["plan"]["bounds"]["workers"]["worker_s"] == 0.0
    # Without the split nothing deals, and nothing is said.
    assert _said(check.check(str(cfg))) == []


def test_a_session_over_its_reserve_and_under_its_floor_is_warned_of(tmp_path, monkeypatch):
    """A session whose workers have run: 330 minutes left, a reserve of 300, and their iterations took an hour. The
    reserve alone gave a worker 30 minutes; no round starts with them, and the check says so with the numbers."""
    from arbor.tests.test_dealer import _measured

    cfg = _config(tmp_path, monkeypatch, reserve_minutes=300, time_budget_minutes=330)
    first = check.check(str(cfg), flags=check.Flags(split="workers"))
    assert _said(first) == [] and first["plan"]["bounds"]["workers"]["worker_s"] == 30 * 60.0, "a first round starts"
    _measured(Path(json.loads(cfg.read_text())["session_root"]))

    doc = check.check(str(cfg), flags=check.Flags(split="workers"))

    assert doc["ok"] and len(_said(doc)) == 1, _said(doc)
    assert (
        "the campaign has 330 minutes left, under the 369 a round starts with: its integration's reserve is "
        "300, and one iteration of this session's workers takes 69 (measured). The master deals no round, and "
        "the run ends `done` at once. `workers.reserve_minutes` or a longer time budget changes it"
    ) in _said(doc)[0]
    dealt = doc["plan"]["bounds"]["workers"]
    assert (dealt["worker_s"], dealt["floor_s"], dealt["iteration_s"], dealt["iteration_from"]) == (
        0.0,
        300 * 60 + 4140.0,
        4140.0,
        "measured",
    )
    assert (
        "no round starts now: less is left than the 369 minutes a round starts with, the reserve and one "
        "worker iteration of 69 minutes, as this session's workers measured"
    ) in plan.text(doc["plan"])


def test_a_stated_reserve_under_one_ab_a_slot_is_warned_of(tmp_path, monkeypatch):
    cfg = _config(tmp_path, monkeypatch, reserve_minutes=45, time_budget_minutes=600)
    doc = check.check(str(cfg), flags=check.Flags(split="workers"))
    assert doc["ok"] and len(_said(doc)) == 1
    assert (
        "`workers.reserve_minutes` is 45 minutes, under one A/B of 150 minutes for each of the 2 slots" in _said(doc)[0]
    )
    assert doc["plan"]["bounds"]["workers"]["reserve_from"] == "config"
    # Under it and under the campaign's time too: both are said, and the second names the keys.
    short = _config(tmp_path / "b", monkeypatch, reserve_minutes=45, time_budget_minutes=30)
    said = _said(check.check(str(short), flags=check.Flags(split="workers")))
    assert len(said) == 2 and "`workers.reserve_minutes` or a longer time budget changes it" in said[1]


@pytest.mark.parametrize(
    "changes, said",
    [
        ({"workers": None}, "--split workers: the config has no `workers` block"),
        (
            {
                "slots": [
                    {"docker_container": "@host", "workspace_root": "/a", "gpu_ids": "0", "port": 9001},
                    {"docker_container": "@host", "workspace_root": "/b", "gpu_ids": "0", "port": 9002},
                ]
            },
            "--split workers: workers: two slots share a card",
        ),
    ],
)
def test_workers_that_do_not_plan_refuse_the_start_as_the_run_would(tmp_path, monkeypatch, changes, said):
    cfg = _config(tmp_path, monkeypatch, **changes)
    doc = check.check(str(cfg), flags=check.Flags(split="workers"))
    assert not doc["ok"] and any(said in r for r in doc["refused"]), doc["refused"]
    assert doc["plan"]["bounds"].get("workers") is None, "no slots to show"
    assert check.check(str(cfg))["ok"], "the same config starts in one loop"


def test_the_kernel_lane_is_said_once_and_reads_off_where_the_master_deals(tmp_path, monkeypatch):
    cfg = _config(tmp_path, monkeypatch, time_budget_minutes=600)
    _lane_pack(tmp_path)

    alone = check.check(str(cfg))["plan"]["bounds"]["kernel_lane"]
    dealt = check.check(str(cfg), flags=check.Flags(split="workers"))
    lane = dealt["plan"]["bounds"]["kernel_lane"]

    assert alone["mode"] == "turns" and alone["asked_by"] == "pack"
    assert lane == {
        "mode": "off",
        "asked_by": "pack",
        "why": "the pack's kernel lane is off: this master deals its map to workers of their own",
    }
    assert "kernel_lane" not in dealt["plan"]["bounds"]["workers"], "one answer, in one place"
    assert dealt["ok"], "a pack's default is not a request of this run's"
    assert "**No kernel lane in this run:** the pack's kernel lane is off" in plan.text(dealt["plan"])
    # The config's own lane with a dealing master is refused, as the start refuses it.
    raw = json.loads(cfg.read_text())
    raw["policy"] = {**raw.get("policy", {}), "kernel_lane": "turns"}
    cfg.write_text(json.dumps(raw))
    asked = check.check(str(cfg), flags=check.Flags(split="workers"))
    assert not asked["ok"] and any("with a master that deals its map" in r for r in asked["refused"])


def test_the_command_takes_the_split(tmp_path, monkeypatch, capsys):
    cfg = _config(tmp_path, monkeypatch, time_budget_minutes=600)
    capsys.readouterr()
    assert check.main(["--config", str(cfg), "--split", "workers"]) == 0
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert len(doc["plan"]["bounds"]["workers"]["slots"]) == 2
    assert "--split" in check.TAKES


def test_a_host_s_run_that_has_started_counts_its_time_from_its_first_start(tmp_path, monkeypatch):
    """Arbor's launcher gives the campaign's time as seconds from its first start. A check of a session that had
    run three of its four hours read the whole four as left, and gave a worker three hours it did not have."""
    import time

    from arbor.tests.test_dealer import _launched

    cfg = _config(tmp_path, monkeypatch)
    _launched(cfg, monkeypatch, seconds=4 * 3600, reserve_minutes=30)
    raw = json.loads(cfg.read_text())
    session = Path(raw["session_root"])

    new = check.check(str(cfg), flags=check.Flags(split="workers"))["plan"]["bounds"]["workers"]["worker_s"]
    assert new == 4 * 3600 - 1800, "a session that has not started has all of it"

    session.mkdir(parents=True, exist_ok=True)
    first = time.time() - 3 * 3600
    (session / "component.json").write_text(json.dumps({"first_start": first}))
    left = check.check(str(cfg), flags=check.Flags(split="workers"))["plan"]["bounds"]["workers"]["worker_s"]
    assert 1790 <= left <= 1800, left  # an hour left, less the half-hour reserve
    # The deadline the session records wins: its host may have moved it.
    (session / "component.json").write_text(json.dumps({"first_start": first, "deadline_epoch": time.time() + 7200}))
    moved = check.check(str(cfg), flags=check.Flags(split="workers"))["plan"]["bounds"]["workers"]["worker_s"]
    assert 5390 <= moved <= 5400, moved
