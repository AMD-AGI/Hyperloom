# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.directions split: one map in N disjoint shares, one component.plan each.

A host runs several
Arbors from one set of directions, each on its own share.
"""

from __future__ import annotations

import json

import pytest

from arbor import component
from arbor import directions as d


def _dir(i: str, rank=None, **extra) -> dict:
    e = {"id": f"m-{i}", "kind": "increment", "title": f"{i} path", "status": "open"}
    if rank is not None:
        e["rank"] = rank
    e.update(extra)
    return e


def _ids(share) -> list[str]:
    return [x["id"] for x in share]


def test_singletons_are_dealt_in_rank_order_so_each_share_starts_high():
    dirs = [_dir("e", 5), _dir("a", 1), _dir("c", 3), _dir("b", 2), _dir("d", 4)]
    s1, s2 = d.split(dirs, 2)
    assert set(_ids(s1)) == {"m-a", "m-c", "m-e"} and set(_ids(s2)) == {"m-b", "m-d"}
    assert _ids(s1) == ["m-e", "m-a", "m-c"]  # the map's order kept inside a share


def test_shares_are_disjoint_and_cover_every_open_direction():
    dirs = [_dir(c, k) for k, c in enumerate("abcdefg", 1)]
    shares = d.split(dirs, 3)
    got = [i for s in shares for i in _ids(s)]
    assert sorted(got) == sorted(_ids(dirs)) and len(got) == len(set(got))
    assert [len(s) for s in shares] == [3, 2, 2]


def test_directions_joined_by_depends_on_stay_together():
    dirs = [
        _dir("a", 1),
        _dir("b", 2, depends_on=["m-a"]),
        _dir("c", 3),
        _dir("d", 4, depends_on=["m-b"]),
        _dir("e", 5),
    ]
    shares = d.split(dirs, 2)
    chain = next(s for s in shares if "m-a" in _ids(s))
    assert {"m-a", "m-b", "m-d"} <= set(_ids(chain))
    assert next(x for x in chain if x["id"] == "m-d")["depends_on"] == ["m-b"]


def test_closed_directions_are_left_out_and_a_dependency_on_one_is_dropped():
    dirs = [_dir("a", 1, status="done", why="iteration 4, +2.1 %"), _dir("b", 2, depends_on=["m-a"]), _dir("c", 3)]
    shares = d.split(dirs, 2)
    assert sorted(i for s in shares for i in _ids(s)) == ["m-b", "m-c"]
    b = next(x for s in shares for x in s if x["id"] == "m-b")
    assert "depends_on" not in b and "status" not in b


def test_fewer_groups_than_shares_is_an_error():
    with pytest.raises(ValueError, match="2 independent group"):
        d.split([_dir("a", 1), _dir("b", 2, depends_on=["m-a"]), _dir("c", 3)], 3)
    with pytest.raises(ValueError):
        d.split([_dir("a")], 0)


def test_one_share_is_the_whole_open_map():
    dirs = [_dir("a", 2), _dir("b", 1)]
    assert _ids(d.split(dirs, 1)[0]) == ["m-a", "m-b"]


def test_every_share_is_a_plan_arbor_accepts():
    dirs = [
        _dir("a", 1, ceiling="3%", why="the decode path is 40 % of a step"),
        _dir("b", 2, kind="rewrite", lane="kernel-plan", plan="plans/moe.md"),
        _dir("c", 3, depends_on=["m-a"]),
    ]
    for share in d.split(dirs, 2):
        assert component.plan_entries({"component": {"plan": share}})[1] == []
        assert all(set(x) <= set(d.SHARE_KEYS) for x in share)


# ── the command ───────────────────────────────────────────────────────────────


def test_split_a_sessions_map_into_files(tmp_path, capsys):
    doc = d.new_doc()
    doc["directions"] = [
        dict(_dir("a", 1), worked=[3], keeps=[], added_at=1, closed_at=None),
        dict(_dir("b", 2), worked=[], keeps=[], added_at=1, closed_at=None),
        dict(_dir("c", 3, status="killed", why="iteration 5: no gain"), worked=[5], keeps=[], added_at=1, closed_at=5),
    ]
    src = tmp_path / "directions.json"
    src.write_text(json.dumps(doc))
    assert d.main(["split", str(src), "--shares", "2", "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "share-1.json: 1 directions (m-a)" in out and "(1 closed directions left out)" in out
    share = json.loads((tmp_path / "out" / "share-2.json").read_text())
    assert share == {"directions": [{"id": "m-b", "kind": "increment", "title": "b path", "rank": 2}]}
    assert component.plan_entries({"component": {"plan": str(tmp_path / "out" / "share-1.json")}})[1] == []


def test_split_a_directions_list_from_a_dossier_part_to_stdout(tmp_path, capsys):
    part = tmp_path / "11.u0-directions.md"
    part.write_text(
        "# Directions\n\n## Map\n\nDIRECTIONS: "
        + json.dumps(
            [
                {"id": "m-attn", "kind": "increment", "title": "attention", "rank": 1},
                {"id": "m-moe", "kind": "increment", "title": "MoE GEMM", "rank": 2},
            ]
        )
        + "\n"
    )
    assert d.main(["split", str(part), "--shares", "2"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert [[x["id"] for x in s["directions"]] for s in got["shares"]] == [["m-attn"], ["m-moe"]]


@pytest.mark.parametrize(
    "content,needle",
    [
        ('[{"id": "x", "kind": "increment", "title": "t"}]', "is not a map ID"),
        (
            '[{"id": "m-a", "kind": "increment", "title": "a"}, {"id": "m-a", "kind": "increment", "title": "b"}]',
            "appears twice",
        ),
        ('[{"id": "m-a", "kind": "increment", "title": "a"}]', "cannot fill 2 shares"),
        ("no map here", "no map to split"),
    ],
)
def test_split_refuses_what_it_cannot_split(tmp_path, capsys, content, needle):
    src = tmp_path / "map.json"
    src.write_text(content)
    assert d.main(["split", str(src), "--shares", "2"]) == 1
    assert needle in capsys.readouterr().err


def test_usage_names_both_commands(capsys):
    assert d.main([]) == 2
    out = capsys.readouterr().out
    assert "arbor.directions check" in out and "arbor.directions split" in out
