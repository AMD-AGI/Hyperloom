# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The schemas of the records that cross between the master, its workers and whoever runs them
(docs/schema/roles/): each is what the code writes, in every form the record takes.

The suite's fixture (conftest.py) holds every such record any test leaves behind to its schema. These tests hold the
schemas to the code's own names, and the forms a record takes outside a session.

A rule for every test of a record's reader, wherever it lives: build the reader's input with the record's writer
(``slots.addition``, ``slots.export_base``, the launcher's deliveries), and take it through the intake when the
reader sits behind it. A schema says a field is a string, not what the string is relative to. A record made by
hand, with absolute paths where the writer gives paths relative to the session, passed every test of a reader that
then failed on its first record on a node."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import component, directions, interface, lifecycle, roles, version
from arbor.launcher import integrate, worker
from arbor.lifecycle import MASTER, WORKER
from arbor.tests.conftest import role_record_faults
from arbor.tests.test_roles import _map, _session


def _order(tmp_path: Path) -> tuple[dict, object]:
    """A work order as a stretch's start writes it, on a map of three open directions."""
    campaign, state = _session(tmp_path)
    _map(tmp_path, "active", statuses=("open", "open", "open"))
    s = SimpleNamespace(
        campaign=campaign,
        session_dir=tmp_path,
        arbor_root=tmp_path,
        config_path="/c.json",
        state_path=tmp_path / "session.json",
        limits=lambda: {"max_iters": 9},
        target=lambda: 130.0,
        fire=lambda event, at=None, **detail: None,
    )
    s.scene = lifecycle.Scene(s.campaign, s.session_dir, s.arbor_root, s.config_path)
    stretch = worker.Stretch(s)
    stretch.switch(WORKER, state)
    order = roles.load(tmp_path, roles.ORDER_FILE)
    return order, (stretch, state)


def test_each_schema_names_its_record_and_the_code_s_own_values():
    from arbor import slots

    ids = {
        "work_order": roles.ORDER_SCHEMA,
        "worker_report": roles.REPORT_SCHEMA,
        "role_exit": roles.EXIT_SCHEMA,
        **{slots.ANSWERS[verb]: sid for verb, sid in slots.SCHEMAS.items()},  # a command's answers carry theirs
        slots.ADDITION: slots.ADDITION_SCHEMA,
        "deliveries": "arbor.deliveries/3",  # what a launcher writes for the master carries its id too
        "dropped": "arbor.dropped/3",
    }
    for name, sid in interface.ROLE_SCHEMAS.items():
        s = interface.schema(name)
        assert s["$id"] == sid and sid.endswith(f"/{version.INTERFACES['roles']}"), name
        assert s["additionalProperties"] is False, f"{name}: a field the code adds is added here too"
        if name in ids:
            assert sid == ids[name] and s["properties"]["schema"] == {"const": sid}, name
        else:
            assert "schema" not in s["properties"], f"{name} carries no id of its own"
    order, report, ended = (interface.schema(n)["properties"] for n in ("work_order", "worker_report", "role_exit"))
    assert order["campaign"]["properties"]["mode"]["enum"] == list(component.MODES)
    assert ended["side"]["enum"] == [MASTER, WORKER] and set(ended["side"]["enum"]) == set(lifecycle.ROLES)
    assert ended["outcome"]["enum"] == [roles.ORDERED, roles.REPORTED, roles.ENDED]
    closed = report["directions"]["properties"]["closed"]["items"]["properties"]
    assert closed["status"]["enum"] == list(directions.CLOSED)
    outcomes = interface.schema("integration")["properties"]["additions"]["items"]["properties"]["outcome"]["enum"]
    assert outcomes == [
        integrate.KEPT,
        integrate.DROPPED,
        integrate.CONFLICT,
        integrate.UNMEASURED,
        integrate.NOT_INTEGRATED,
        None,
    ]


def test_a_direction_has_one_shape_wherever_it_travels():
    """An order's directions and a share's are the same entries (``directions.SHARE_KEYS``); a proposal is one with
    the fields a proposal adds."""
    in_order = interface.schema("work_order")["properties"]["map"]["properties"]["directions"]["items"]
    in_share = interface.schema("share")["properties"]["directions"]["items"]
    assert in_order["properties"] == in_share["properties"] and in_order["required"] == in_share["required"] == ["id"]
    assert set(in_order["properties"]) == set(directions.SHARE_KEYS)
    assert in_order["properties"]["kind"]["enum"] == list(directions.KINDS)
    assert in_order["properties"]["lane"]["enum"] == list(directions.LANES)
    assert in_order["properties"]["tier"]["enum"] == list(directions.TIERS)
    proposal = interface.schema("worker_report")["properties"]["directions"]["properties"]["proposals"]["items"]
    assert set(proposal["properties"]) == {
        "id",
        "kind",
        "title",
        "rank",
        "ceiling",
        "why",
        "iteration",
        *directions.LANE_KEYS,
    }


def test_an_order_validates_in_every_form_it_takes(tmp_path: Path):
    order, _ = _order(tmp_path)
    assert interface.check_record("work_order", order) == []
    shares = roles.split_order(order, 3)
    assert [s["share"]["index"] for s in shares] == [1, 2, 3]
    dealt = roles.deal(order, size=2)
    own = roles.localize(dealt, tmp_path / "own", SimpleNamespace(iteration=0))
    in_slot = {**dealt, "slot": {"name": "slot-1", "container": "c-w1", "gpu_ids": [0], "port": 8010, "base": "0" * 40}}
    for doc in (*shares, dealt, own, in_slot):
        assert interface.check_record("work_order", doc) == [], doc.get("share") or doc.get("deal")
    assert (dealt["deal"]["order"], own["from"]["session"]) == (order["id"], order["session"])


def test_a_stretch_s_report_and_each_command_s_end_validate(tmp_path: Path):
    order, (stretch, state) = _order(tmp_path)
    state.lessons += [
        {"iteration": 5, "decision": "KEEP", "change": "fuse norm", "metric": 112.0},
        {"iteration": 6, "decision": "REVERT", "change": "tile 64"},
    ]
    state.iteration, state.best_metric = 6, 112.0
    state.save(tmp_path / "session.json")
    doc = _map(tmp_path, "active", statuses=("done", "open", "killed"))
    doc["proposals"] = [{"id": "m-new", "kind": "increment", "title": "n", "rank": 2, "iteration": 6}]
    directions.save(tmp_path, doc)
    (tmp_path / "invalids.json").write_text(json.dumps([{"iteration": 6, "change": "tile 64", "revisit": None}]))
    stretch.switch(MASTER, state)

    report = roles.load(tmp_path, roles.REPORT_FILE)
    assert interface.check_record("worker_report", report) == []
    assert report["order"] == order["id"] and report["revisit"] and report["directions"]["proposals"]
    round_s = {
        **report,
        "ended": "drained",
        "integration": str(tmp_path / "integration.json"),
        "workers": [{"order": "a1", "ended": "round_end", "session": str(tmp_path), "keeps": 1, "summary": "one KEEP"}],
    }
    assert interface.check_record("worker_report", round_s) == [], "a round's report, of several workers"

    for side, outcome, path in (
        (MASTER, roles.ORDERED, tmp_path / roles.ORDER_FILE),
        (WORKER, roles.REPORTED, tmp_path / roles.REPORT_FILE),
        (MASTER, roles.ENDED, None),
    ):
        ended = roles.write_exit(
            tmp_path, roles.RoleExit(side, outcome, path, reason="done" if outcome == roles.ENDED else None)
        )
        assert interface.check_record("role_exit", ended) == [], outcome
    assert role_record_faults(tmp_path) == [], "and what the session holds, as the suite's fixture reads it"


def test_deal_s_line_and_its_share_validate(tmp_path: Path, capsys):
    order, _ = _order(tmp_path)
    source = tmp_path / roles.ORDER_FILE
    assert roles.main(["deal", "--order", str(source), "--size", "2", "--out", str(tmp_path / "next.json")]) == 0
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])  # after the stretch's own log line
    assert interface.check_record("deal", line) == [] and line["id"] and len(line["directions"]) == 2
    assert interface.check_record("work_order", json.loads((tmp_path / "next.json").read_text())) == []

    assert (
        roles.main(
            [
                "deal",
                "--order",
                str(source),
                "--format",
                "share",
                "--held",
                line["directions"][0],
                "--out",
                str(tmp_path / "share.json"),
            ]
        )
        == 0
    )
    line = json.loads(capsys.readouterr().out)
    share = json.loads((tmp_path / "share.json").read_text())
    assert interface.check_record("deal", line) == [] and "id" not in line and line["held"]
    assert interface.check_record("share", share) == [] and share["directions"]


@pytest.mark.parametrize(
    "name,spoil,says",
    [
        ("work_order", lambda d: d.update(extra=1), "`extra` is not in the schema"),
        ("work_order", lambda d: d.pop("id"), "no `id`"),
        ("work_order", lambda d: d["map"]["directions"][0].update(kind="tweak"), "'tweak' is not one of"),
        ("work_order", lambda d: d["limits"].update(max_iters="9"), "str where the schema takes integer or null"),
    ],
)
def test_a_record_that_is_not_what_its_schema_says_is_named(tmp_path: Path, name, spoil, says):
    order, _ = _order(tmp_path)
    spoil(order)
    faults = interface.check_record(name, order)
    assert len(faults) == 1 and says in faults[0], faults


def test_the_contract_lists_each_record_with_its_schema_file():
    rows = {r["file"]: r for r in interface.contract()["records"]}
    for file, name in (
        (roles.ORDER_FILE, "work_order"),
        (roles.REPORT_FILE, "worker_report"),
        (roles.EXIT_FILE, "role_exit"),
        ("integrate/round-<n>/integration.json", "integration"),
    ):
        assert rows[file]["schema_file"] == f"docs/schema/roles/{name}.schema.json"
        assert (interface.ROOT / rows[file]["schema_file"]).is_file()
    assert (
        rows[roles.ORDER_FILE]["schema"] == roles.ORDER_SCHEMA
        and rows["integrate/round-<n>/integration.json"]["schema"] is None
    )
    on_disk = {p.name[: -len(".schema.json")] for p in interface.ROLE_SCHEMA_DIR.glob("*.schema.json")}
    assert on_disk == set(interface.ROLE_SCHEMAS)
