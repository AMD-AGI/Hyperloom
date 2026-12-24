# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a campaign is made of (arbor/lifecycle/makeup.py, ``arbor.host`` 2.21): the ``makeup`` block of ``arbor check``, the
warning a start gives a serving pack that says nothing about its skills, the table a start prints, and the ``launch``
block of a start's invocation record (2.25): who launched it and the makeup it started with."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from arbor import interface, master
from arbor.cli import check
from arbor.lifecycle import makeup
from arbor.pack import load_campaign
from arbor.tests.test_component_mode import _fake_iterations, _run, _world

REPO = Path(__file__).resolve().parents[2]


def _pack(root: Path, **keys) -> None:
    """Rewrite the test world's pack.yaml with ``keys`` set (None removes one)."""
    path = root / "packs" / "serve-pack" / "pack.yaml"
    manifest = yaml.safe_load(path.read_text())
    for key, value in keys.items():
        if value is None:
            manifest.pop(key, None)
        else:
            manifest[key] = value
    path.write_text(yaml.dump(manifest))


def _in_tree(tmp_path: Path, pack: str, **config) -> tuple[object, Path]:
    """A campaign on one of the checkout's own packs, so its skills resolve: (campaign, config path)."""
    cfg = tmp_path / "campaign.json"
    cfg.write_text(
        json.dumps(
            {
                "pack": pack,
                "identity": "serving:test",
                "goal": "serve",
                "session_root": str(tmp_path / "session"),
                **config,
            }
        )
    )
    return load_campaign(cfg, REPO), cfg


# ── how a pack states its skills ────────────────────────────────────────────────────────────────────────────────────


def test_a_pack_that_says_nothing_about_its_skills(tmp_path):
    cfg, root, _, _ = _world(tmp_path)
    _pack(root, lifecycle=None, skills=None)

    block = makeup.of(load_campaign(cfg, root), root)

    assert (block["skills"]["stated"], block["skills"]["form"], block["skills"]["loaded"]) == (
        makeup.NOT_PROVIDED,
        None,
        [],
    )
    assert (block["dossier"]["state"], block["map"]["source"], block["profiler"]["loaded"]) == ("none", "none", False)
    assert [line.split(":")[0] for line in block["lacks"]] == ["skills", "dossier", "map", "profiler"]
    said = makeup.warnings(block)
    assert len(said) == 1 and "no dossier, no map and no profiler" in said[0] and "lifecycle: {load: []}" in said[0]


def test_a_pack_that_states_an_empty_list_goes_without_by_its_own_statement(tmp_path):
    cfg, root, _, _ = _world(tmp_path)
    _pack(root, lifecycle={"load": []}, skills=None)

    block = makeup.of(load_campaign(cfg, root), root)

    assert (block["skills"]["stated"], block["skills"]["form"]) == (makeup.EMPTY, "lifecycle")
    assert block["lacks"][0] == "skills: none, by the pack's own statement"
    assert makeup.warnings(block) == [], "the absence is stated: the makeup says it, no warning asks for a decision"


def test_the_older_skills_list_is_every_chapters(tmp_path):
    cfg, root, _, _ = _world(tmp_path)
    _pack(root, lifecycle=None, skills=["profiler", "kernels"])

    block = makeup.of(load_campaign(cfg, root), root)

    assert (block["skills"]["stated"], block["skills"]["form"]) == (makeup.LOADED, "skills")
    assert block["skills"]["use"] == {"*": ["profiler", "kernels"]}
    assert block["profiler"] == {"loaded": True, "chapters": ["*"]}
    assert block["knowledge"]["skills"] == ["kernels"]
    assert [line.split(":")[0] for line in block["lacks"]] == ["dossier", "map"]


def test_a_document_campaign_lacks_nothing(tmp_path):
    cfg, root, _, _ = _world(tmp_path)
    _pack(root, lifecycle=None, skills=None, workload={"kind": "document"})

    block = makeup.of(load_campaign(cfg, root), root)

    assert block["lacks"] == [] and makeup.warnings(block) == []


# ── the checkout's own packs ────────────────────────────────────────────────────────────────────────────────────────


def test_a_pack_that_loads_the_dossier_and_the_profiler(tmp_path):
    campaign, _ = _in_tree(tmp_path, "agentx")

    block = makeup.of(campaign, REPO)

    skills = block["skills"]
    assert (skills["stated"], skills["form"]) == (makeup.LOADED, "lifecycle")
    assert skills["run"]["map.discover"] == ["dossier:discover"] and "dossier:read" in skills["use"]["iterate"]
    assert block["dossier"]["state"] == "written" and "dossier:directions" in block["dossier"]["written_by"]
    assert block["dossier"]["read_by"] == ["dossier:read"]
    assert block["map"] == {"rounds": True, "source": "written"}
    assert block["profiler"]["loaded"] and "iterate" in block["profiler"]["chapters"]
    assert block["lacks"] == [] and makeup.warnings(block) == []
    assert len(block["pack"]["sha256"]) == 64 and block["pack"]["kind"] == "serving"


def test_under_a_host_the_packs_component_list_is_the_one_read(tmp_path):
    standalone, _ = _in_tree(tmp_path, "agentx")
    hosted, _ = _in_tree(tmp_path, "agentx", mode="component")

    assert "benchmark:study" in makeup.of(standalone, REPO)["skills"]["loaded"]
    assert "benchmark:study" not in makeup.of(hosted, REPO)["skills"]["loaded"]


@pytest.mark.parametrize("pack", sorted(p.name for p in (REPO / "packs").iterdir() if (p / "pack.yaml").is_file()))
def test_every_pack_in_the_tree_has_a_makeup(tmp_path, pack):
    """The block is read from any pack the checkout carries, and its table prints."""
    campaign, _ = _in_tree(tmp_path, pack)

    block = makeup.of(campaign, REPO)

    assert set(block) == set(makeup.FIELDS)
    assert block["skills"]["stated"] in makeup.STATED
    assert makeup.table(block).startswith("This campaign is made of:")


# ── the check, the start and the contract ───────────────────────────────────────────────────────────────────────────


def test_the_check_carries_the_makeup_and_the_warning(tmp_path):
    cfg, root, session, _ = _world(tmp_path)
    _pack(root, lifecycle=None, skills=None)

    doc = check.check(cfg)

    assert doc["ok"], "a pack that says nothing about its skills still starts: a warning, this release"
    assert doc["makeup"]["skills"]["stated"] == makeup.NOT_PROVIDED
    assert any("no dossier, no map and no profiler" in warning for warning in doc["warnings"])
    assert interface.check_record("check", doc) == []
    assert not session.exists(), "a check writes nothing in the session"


def test_a_config_that_does_not_load_has_no_makeup(tmp_path):
    doc = check.check(tmp_path / "missing.json")
    assert doc["makeup"] is None and interface.check_record("check", doc) == []


def test_a_start_gives_the_same_warning(tmp_path):
    cfg, root, session, _ = _world(tmp_path)
    _pack(root, lifecycle=None, skills=None)

    _refused, warnings = master.start_refusals(load_campaign(cfg, root), session, write=False)

    assert sum("no dossier, no map and no profiler" in warning for warning in warnings) == 1


def test_the_table_says_what_is_there_and_what_is_not(tmp_path):
    cfg, root, _, _ = _world(tmp_path)
    _pack(root, lifecycle=None, skills=None)

    lines = makeup.table(makeup.of(load_campaign(cfg, root), root), {"version": "1.2.3", "commit": "abcdef0123456789"})

    assert "Arbor" in lines and "1.2.3 (abcdef012345)" in lines
    assert "the pack says nothing about its skills" in lines
    assert lines.count("LACKS ") == 4


def test_the_contract_lists_the_makeup():
    queries = interface.contract()["queries"]["check"]
    assert queries["makeup"] == makeup.FIELDS
    assert "makeup" in queries["fields"]
    assert queries["stated"] == makeup.STATED


# ── how the state is read, and a seeded map ─────────────────────────────────────────────────────────────────────────


def test_the_state_is_the_pack_schemas_word(tmp_path):
    from arbor.pack import schema

    cfg, root, _, _ = _world(tmp_path)
    for keys, want in (
        ({"lifecycle": None, "skills": None}, makeup.NOT_PROVIDED),
        ({"lifecycle": None, "skills": []}, makeup.EMPTY),
        ({"lifecycle": {"load": []}, "skills": None}, makeup.EMPTY),
        ({"lifecycle": None, "skills": ["profiler"]}, makeup.LOADED),
    ):
        _pack(root, **keys)
        doc = yaml.safe_load((root / "packs" / "serve-pack" / "pack.yaml").read_text())
        block = makeup.of(load_campaign(cfg, root), root)
        assert block["skills"]["stated"] == want == schema.skills_stated(doc), keys
    assert (makeup.LOADED, makeup.EMPTY, makeup.NOT_PROVIDED) == (schema.LOADED, schema.EMPTY, schema.NOT_PROVIDED)


def test_a_list_a_host_empties_reads_empty(tmp_path):
    cfg, root, _, _ = _world(tmp_path)  # the test world is a component-mode campaign
    _pack(root, lifecycle={"load": ["profiler"]}, skills=None, component={"lifecycle": {"load": []}})

    block = makeup.of(load_campaign(cfg, root), root)

    assert (block["skills"]["stated"], block["skills"]["loaded"]) == (makeup.EMPTY, [])


def test_a_session_that_holds_a_map_works_that_one(tmp_path):
    campaign, _ = _in_tree(tmp_path, "agentx")
    assert makeup.of(campaign, REPO)["map"]["source"] == "written"

    (tmp_path / "session").mkdir()
    (tmp_path / "session" / "directions.json").write_text("{}")

    block = makeup.of(campaign, REPO)
    assert block["map"] == {"rounds": True, "source": "seeded"} and "the session's own" in makeup.table(block)


# ── who launched it ─────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "config,env,kind,agent,job",
    [
        ({}, {"CLAUDECODE": "1"}, "agent", "claude-code", None),
        ({}, {"CURSOR_AGENT": "1", "SLURM_JOB_ID": "77"}, "agent", "cursor", "77"),
        ({}, {"SLURM_JOB_ID": "77"}, "job", None, "77"),
        ({"mode": "component"}, {"CLAUDECODE": "1"}, "host", "claude-code", None),
    ],
)
def test_who_launched_is_read_from_the_environment(config, env, kind, agent, job):
    said = makeup.launcher(config, env)
    assert (said["kind"], said["agent"], said["job"]) == (kind, agent, job) and set(said) == set(makeup.LAUNCHER)


def test_a_start_nobody_names_is_a_terminals_or_unknown():
    assert makeup.launcher({}, {})["kind"] in ("terminal", "unknown")


def test_a_start_records_who_launched_it_and_what_it_was_made_of(tmp_path, monkeypatch):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    monkeypatch.setenv("CLAUDECODE", "1")
    cfg, root, session, _ = _world(tmp_path)

    assert _run(cfg, "--max-iters", "1") == 0

    last = json.loads((session / "invocation.json").read_text())
    launch = last["launch"]
    assert (launch["launcher"]["kind"], launch["launcher"]["agent"]) == ("host", "claude-code")
    assert launch["makeup"]["pack"]["name"] == "serve-pack" and set(launch["makeup"]) == set(makeup.FIELDS)
    kept = sorted((session / "invocations").glob("*.json"))
    assert any("launch" in json.loads(p.read_text()) for p in kept), "the numbered record keeps it"


def test_the_contract_says_what_a_launch_holds():
    said = interface.contract()["launch"]
    assert said["launcher"] == makeup.LAUNCHER and said["key"] == "launch"


def test_knowledge_sources_that_do_not_read_are_recorded_only_through_the_redaction(monkeypatch, caplog):
    """A source's entry can hold a url with a token, and an error can quote it: the make-up goes on with no source,
    and what the error said never reaches a log as it is."""
    import logging

    from arbor import checkpoints
    from arbor.knowledge import registry

    shaped = "api_key=" + "k" * 32

    def broken(_config):
        raise RuntimeError("the source at https://host/x.git?" + shaped + " does not read")

    monkeypatch.setattr(registry, "resolve", broken)
    with caplog.at_level(logging.DEBUG, logger="arbor.lifecycle.makeup"):
        block = makeup._knowledge({"loaded": [makeup.SEARCH]}, {})

    assert block == {"skills": [makeup.SEARCH], "sources": []}
    records = [r for r in caplog.records if r.name == "arbor.lifecycle.makeup"]
    said = "\n".join(r.getMessage() for r in records)
    assert "the knowledge sources were not read for the make-up" in said and "RuntimeError" in said
    assert shaped not in said and checkpoints.REDACTED in said
    assert all(r.exc_info is None for r in records), "never the traceback as it is"
