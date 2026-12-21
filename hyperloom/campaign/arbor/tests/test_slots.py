# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The worker slots (arbor/slots/): the slots a config's ``workers`` block gives, the config each dealt order's
worker runs from, and the trees that cross between the master's workspace and a slot's. Git is real (``@host``
workspaces, each a copy of one image)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from arbor import slots
from arbor.execute.workspace import HOST


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _image(tmp_path: Path) -> Path:
    """The image's installed tree, which each container's launcher git-inits."""
    image = tmp_path / "image"
    image.mkdir()
    (image / "attn.py").write_text("SPLIT = 1\n")
    (image / "moe.py").write_text("TABLE = 'stock'\n")
    return image


def _container(image: Path, where: Path) -> Path:
    shutil.copytree(image, where)
    _git(where, "init", "-q")
    _git(where, "config", "user.email", "t@t")
    _git(where, "config", "user.name", "t")
    _git(where, "add", "-A")
    _git(where, "commit", "-q", "-m", "image")
    return where


def _keep(repo: Path, path: str, text: str, flags: str | None = None, message: str = "iter-1: keep") -> str:
    (repo / path).write_text(text)
    if flags is not None:
        (repo / "arbor").mkdir(exist_ok=True)
        (repo / "arbor" / "config.json").write_text(
            json.dumps({"server_env": {"HIP_VISIBLE_DEVICES": "0", "A": "1"}, "server_flags": flags})
        )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


CONFIG = {
    "docker_container": "arbor-m12",
    "workspace_root": "/ws",
    "port": 8000,
    "tp": 1,
    "dossier": "d",
    "session_root": "/s/master",
    "server_env": {"X": "1"},
    "server_flags": "--a 1",
}


def test_a_patch_piped_into_a_container_reaches_the_command(monkeypatch) -> None:
    """``git apply -`` through ``docker exec`` reads its patch only with ``-i``: without it, a slot's base and every
    integration merge would apply nothing."""
    from arbor.execute import workspace

    ran: list = []
    monkeypatch.setattr(workspace.subprocess, "run", lambda cmd, **kw: ran.append((cmd, kw.get("input"))))
    workspace.run_in("arbor-m12-w1", ["git", "apply", "-"], workdir="/ws", input=b"diff")
    workspace.run_in("arbor-m12-w1", ["git", "status"], workdir="/ws", capture_output=True)
    assert ran == [
        (["docker", "exec", "-i", "-w", "/ws", "arbor-m12-w1", "git", "apply", "-"], b"diff"),
        (["docker", "exec", "-w", "/ws", "arbor-m12-w1", "git", "status"], None),
    ]


def test_slots_share_out_the_cards_tp_each_with_a_container_and_port_of_their_own() -> None:
    two = slots.plan({**CONFIG, "workers": {"count": 2}})
    assert [(s.name, s.container, s.gpu_ids, s.port) for s in two] == [
        ("w1", "arbor-m12-w1", (0,), 8010),
        ("w2", "arbor-m12-w2", (1,), 8020),
    ]
    assert [s.gpu_ids for s in slots.plan({**CONFIG, "tp": 4, "workers": {"size": 1}})] == [(0, 1, 2, 3), (4, 5, 6, 7)]
    assert len(slots.plan({**CONFIG, "workers": {"gpu_ids": "2,3,4"}})) == 3
    assert (slots.size({"workers": {}}), slots.size({"workers": {"size": 1}})) == (2, 1)
    assert slots.reserve_s({"workers": {"reserve_minutes": 0}}) == 0.0


def test_an_addition_ends_at_the_tree_the_worker_kept_not_where_its_workspace_was_left(tmp_path):
    """A worker killed inside an iteration leaves that iteration's commit at HEAD: never judged, never restored.
    Taken from HEAD, the change reached the master's integration past the worker's own gates."""
    image = _image(tmp_path)
    mine, theirs = _container(image, tmp_path / "master"), _container(image, tmp_path / "w1")
    config = {
        **CONFIG,
        "docker_container": HOST,
        "workspace_root": str(mine),
        "workers": {"slots": [{"docker_container": HOST, "workspace_root": str(theirs), "gpu_ids": "0", "port": 8010}]},
    }
    slot = slots.plan(config)[0]
    at = slots.prepare(slot, slots.export_base(config, tmp_path / "round1"), "round 1")
    session = tmp_path / "session"
    session.mkdir()
    out = tmp_path / "add" / "w1.patch"

    # No kept record: the worker never started its first iteration, and kept nothing.
    _keep(theirs, "attn.py", "SPLIT = 9\n", message="iter-1: never judged")
    assert slots.addition(slot, at, config, out, session) is None and not out.exists()
    # Its start recorded the base as its kept tree: still nothing of its own.
    (session / "kept.json").write_text(json.dumps({"workspace": at}))
    assert slots.addition(slot, at, config, out, session) is None

    # It kept one change, then was killed inside the next iteration, whose commit is at HEAD.
    _git(theirs, "reset", "-q", "--hard", at)
    kept = _keep(theirs, "moe.py", "TABLE = 'tuned'\n", message="iter-1: tuned table")
    (session / "kept.json").write_text(json.dumps({"workspace": kept}))
    cut = _keep(theirs, "attn.py", "SPLIT = 9\n", message="iter-2: cut before it was judged")
    added = slots.addition(slot, at, config, out, session)
    assert added["head"] == kept and added["left"] == {"kept": kept, "workspace": cut}
    assert "tuned" in out.read_text() and "SPLIT = 9" not in out.read_text(), "what it kept, and no more"
    # Without the session the old reading stands: the workspace's HEAD, the unjudged change with it.
    from_head = slots.addition(slot, at, config, tmp_path / "add" / "head.patch")
    assert from_head["head"] == cut and "SPLIT = 9" in (tmp_path / "add" / "head.patch").read_text()

    # A worker that reverted: HEAD is a restore commit whose tree is the kept one. Not left anywhere.
    _git(theirs, "revert", "--no-edit", "HEAD")
    assert _git(theirs, "rev-parse", "HEAD") != kept
    restored = slots.addition(slot, at, config, out, session)
    assert restored["head"] == kept and "left" not in restored


def test_a_dealt_worker_s_config_names_where_its_container_sees_its_own_session(tmp_path):
    """A container sees a session at ``<session_mount>/<the session's name>``. A worker's session is two folders
    below the master's; with the master's mount copied, every dealt worker in a container was refused at its
    start ("the container does not see this session")."""
    slot = slots.plan({**CONFIG, "workers": {"count": 2}})[0]
    where = slots.order_dir(tmp_path / "campaign-7", "o-1")
    stated = slots.worker_config(
        {**CONFIG, "workers": {"count": 2}, "session_mount": "/mnt/shared/sessions/"}, slot, where, {}
    )
    assert stated["session_root"] == str(where / "session")
    assert stated["session_mount"] == "/mnt/shared/sessions/campaign-7/workers/o-1"
    # What the mount check then reads, in the container: <session_mount>/<session name>.
    assert (
        f"{stated['session_mount']}/{Path(stated['session_root']).name}"
        == "/mnt/shared/sessions/campaign-7/workers/o-1/session"
    )
    # A config that does not say has the default mount, and the worker's follows it.
    plain = slots.worker_config({**CONFIG, "workers": {"count": 2}}, slot, where, {})
    assert plain["session_mount"] == "/workspace/sessions/campaign-7/workers/o-1"


def test_a_dealt_worker_s_config_states_that_it_runs_no_kernel_lane(tmp_path):
    """A pack's default lane reaches a campaign that owns its KEEPs and whose master does not deal. A dealt worker
    is such a campaign in its own process; only its own config can say otherwise."""
    from types import SimpleNamespace

    from arbor import stretch

    slot = slots.plan({**CONFIG, "workers": {"count": 2}})[0]
    asked = {**CONFIG, "workers": {"count": 2}, "policy": {"map_worked_flag": 2}}
    doc = slots.worker_config(asked, slot, tmp_path / "o1", {})
    assert doc["policy"] == {"map_worked_flag": 2, "kernel_lane": "off"} and "workers" not in doc
    assert asked["policy"] == {"map_worked_flag": 2}, "the campaign's own config is not written to"
    lane_pack = SimpleNamespace(policy={"kernel_lane": "turns"})
    assert stretch.mode(SimpleNamespace(config=doc, pack=lane_pack)) == "off"
    assert stretch.mode(SimpleNamespace(config=asked, pack=lane_pack)) == "turns", "what the worker would have run"


def test_the_reserve_is_one_ab_a_slot_unless_the_config_states_it():
    """Each slot can bring an addition, and each addition costs the master one A/B. A fixed 45 minutes paid for
    one or two A/Bs of a short bench and for none of a long one, and the round found out after its workers ran."""
    from types import SimpleNamespace

    from arbor.launcher import rounds

    two = {**CONFIG, "workers": {"count": 2}}
    ab = 60.0 * rounds.KNOBS["round_ab_minutes"]
    assert slots.reserve(two) == {"reserve_s": 2 * ab, "reserve_from": "default", "ab_s": ab, "ab_from": "default"}
    assert slots.reserve_s({**CONFIG, "workers": {"count": 3}}) == 3 * ab
    # The config's own number wins, whatever an A/B costs.
    stated = slots.reserve({**CONFIG, "workers": {"count": 2, "reserve_minutes": 75}})
    assert (stated["reserve_s"], stated["reserve_from"], stated["ab_s"]) == (4500.0, "config", ab)
    # An A/B whose time the config states: the reserve follows it, and says it is no guess.
    short = {**two, "policy": {"round_ab_minutes": 20}}
    assert slots.reserve(short) == {"reserve_s": 2400.0, "reserve_from": "default", "ab_s": 1200.0, "ab_from": "stated"}
    # The pack's policy counts as the config's does, for a caller that loaded the campaign.
    campaign = SimpleNamespace(config=two, pack=SimpleNamespace(policy={"round_ab_minutes": 30}, objective={}))
    assert slots.reserve(two, campaign)["reserve_s"] == 3600.0
    # A block that does not plan is refused where it is planned; here it counts one slot.
    assert slots.reserve_s({"workers": {"count": 0}}) == ab


@pytest.mark.parametrize(
    "workers,said",
    [
        (
            {
                "slots": [
                    {"docker_container": "a", "gpu_ids": "0", "port": 1},
                    {"docker_container": "b", "gpu_ids": "0", "port": 2},
                ]
            },
            "two slots share a card",
        ),
        ({"slots": [{"docker_container": "a", "gpu_ids": "0,1", "port": 1}]}, "not tp 1"),
        (
            {
                "slots": [
                    {"docker_container": "a", "gpu_ids": "0", "port": 1},
                    {"docker_container": "a", "gpu_ids": "1", "port": 2},
                ]
            },
            "two slots share a container",
        ),
        ({"slots": [{"docker_container": "arbor-m12", "gpu_ids": "0", "port": 1}]}, "the master's own workspace"),
        ({"count": 0, "gpu_ids": "0"}, "no slot"),
    ],
)
def test_slots_that_cannot_run_side_by_side_are_refused(workers: dict, said: str) -> None:
    with pytest.raises(ValueError, match=said):
        slots.plan({**CONFIG, "workers": workers})


def test_an_order_s_worker_runs_on_its_slot_in_a_session_of_its_own_serving_the_base_s_flags(tmp_path: Path) -> None:
    slot = slots.plan({**CONFIG, "workers": {"count": 2}})[1]
    where = slots.order_dir(tmp_path / "master", "abc123")
    doc = slots.worker_config(
        {**CONFIG, "workers": {"count": 2}},
        slot,
        where,
        {"server_env": {"HIP_VISIBLE_DEVICES": "0", "A": "1"}, "server_flags": "--b 2"},
    )
    assert "workers" not in doc and doc["review_gate"] is False
    assert (doc["docker_container"], doc["gpu_ids"], doc["port"]) == ("arbor-m12-w2", "1", 8020)
    assert (doc["session_root"], doc["dossier"]) == (str(where / "session"), str(where / "dossier"))
    assert (doc["server_env"], doc["server_flags"]) == ({"A": "1"}, "--b 2"), "the slot's gpu_ids set its cards"
    path = slots.write_config(where, doc)
    assert path == tmp_path / "master" / "workers" / "abc123" / "config.json" and json.loads(path.read_text()) == doc


def test_a_slot_starts_at_the_master_s_base_and_hands_back_only_what_its_worker_kept(
    tmp_path: Path, monkeypatch
) -> None:
    for k, v in (("NAME", "t"), ("EMAIL", "t@t")):
        monkeypatch.setenv(f"GIT_AUTHOR_{k}", v)
        monkeypatch.setenv(f"GIT_COMMITTER_{k}", v)
    image = _image(tmp_path)
    mine = _container(image, tmp_path / "master")
    _keep(mine, "attn.py", "SPLIT = 4\n", flags="--fast")
    config = {
        **CONFIG,
        "docker_container": HOST,
        "workspace_root": str(mine),
        "workers": {
            "slots": [{"docker_container": HOST, "workspace_root": str(tmp_path / "w1"), "gpu_ids": "0", "port": 8010}]
        },
    }
    theirs = _container(image, tmp_path / "w1")
    _keep(theirs, "moe.py", "TABLE = 'last round'\n", message="iter-3: an older order's KEEP")
    (theirs / "stray.txt").write_text("left by the last worker\n")
    slot = slots.plan(config)[0]

    base = slots.export_base(config, tmp_path / "round1")
    assert base["commit"] == _git(mine, "rev-parse", "HEAD") and base["config"]["server_flags"] == "--fast"
    at = slots.prepare(slot, base, "round 1, master " + base["commit"][:8])
    assert (theirs / "attn.py").read_text() == "SPLIT = 4\n" and (theirs / "moe.py").read_text() == "TABLE = 'stock'\n"
    assert not (theirs / "stray.txt").exists(), "the last order's tree is gone"
    assert json.loads((theirs / "arbor" / "config.json").read_text())["server_flags"] == "--fast"
    assert _git(theirs, "log", "--format=%s") == "arbor base: round 1, master " + base["commit"][:8] + "\nimage"
    assert at == _git(theirs, "rev-parse", "HEAD")

    assert slots.addition(slot, at, config, tmp_path / "add" / "w1.patch") is None, "nothing kept, nothing back"
    assert not (tmp_path / "add" / "w1.patch").exists()
    _keep(theirs, "moe.py", "TABLE = 'tuned'\n", message="iter-1: tuned table")
    (theirs / "arbor" / "config.json").write_text(json.dumps({"server_env": {"A": "1"}, "server_flags": "--fast --x"}))
    _git(theirs, "commit", "-qam", "iter-2: a flag")
    added = slots.addition(slot, at, config, tmp_path / "add" / "w1.patch")
    patch = Path(added["patch"]).read_text()
    assert "moe.py" in patch and "attn.py" not in patch and "arbor/config.json" not in patch
    assert (added["base_config"]["server_flags"], added["config"]["server_flags"]) == ("--fast", "--fast --x")
    assert (added["base"], added["head"]) == (at, _git(theirs, "rev-parse", "HEAD"))
