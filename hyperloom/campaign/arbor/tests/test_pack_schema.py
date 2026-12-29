# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The pack's definition and its check (arbor/pack/schema.py): one list of keys, a stated schema, typed findings."""

from __future__ import annotations

import ast
import dataclasses
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from arbor import state
from arbor.pack import loader, schema
from arbor.tests.test_iterate import _one_debug_record

ROOT = Path(__file__).resolve().parent.parent.parent
CODE = [p for p in (ROOT / "arbor").rglob("*.py") if "tests" not in p.parts]


def _pack(tmp_path: Path, edit=None, first: str | None = None) -> Path:
    """A copy of the serving template under a checkout-shaped root, its pack.yaml edited as a mapping."""
    root = tmp_path / "root"
    target = root / "packs" / "probe"
    shutil.copytree(ROOT / "packs" / "serving", target)
    (root / ".claude").mkdir(exist_ok=True)
    if not (root / ".claude" / "skills").exists():
        (root / ".claude" / "skills").symlink_to(ROOT / ".claude" / "skills", target_is_directory=True)
    doc = yaml.safe_load((target / "pack.yaml").read_text())
    doc.pop(schema.SCHEMA_KEY, None)  # the copy states no schema until ``first`` gives it one
    if edit:
        edit(doc)
    if first is not None:
        doc = {schema.SCHEMA_KEY: first, **doc}
    (target / "pack.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    return target


def _kinds(report: schema.Report) -> list[str]:
    return [f.kind for f in report.findings]


# ── one list of keys ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_loader_reads_no_key_the_definition_lacks():
    source = (ROOT / "arbor" / "pack" / "loader.py").read_text()
    body = source.split("def load_pack(")[1].split("\ndef ")[0]
    read = set(re.findall(r"""manifest(?:\.get\(|\[)\s*["']([\w\-]+)["']""", body))
    assert read and not read - set(schema.keys()), sorted(read - set(schema.keys()))


def test_the_policy_s_keys_are_the_policy_s_fields():
    fields = {f"policy.{f.name}" for f in dataclasses.fields(state.Policy)}
    assert {path for path in schema.keys() if path.startswith("policy.")} == fields


def test_no_module_reads_a_measurement_key_the_definition_lacks():
    known = {path.rsplit(".", 1)[1] for path in schema.keys() if path.startswith("objective.measurement.")}
    read: dict[str, str] = {}
    for path in CODE:
        for name in re.findall(r"""\bmeasurement(?:\s+or\s+\{\}\))?\.get\(\s*["']([\w\-]+)["']""", path.read_text()):
            read.setdefault(name, path.relative_to(ROOT).as_posix())
    # `guards` is the objective a caller asked for (arbor/objective.py), written into the measurement in memory.
    missing = {name: where for name, where in read.items() if name not in known | {"guards"}}
    assert read and not missing, f"give arbor/pack/schema.py a Key for {missing}"


def _named_problems(source: str) -> set[str]:
    """The kind of every problem a loader's source names: the first element of each tuple it appends, lists or
    builds a list of (``x.append(("kind", ...))``, ``[("kind", ...)]``, ``[("kind", ...) for ...]``). Read from the
    syntax tree and not from the text: how a call is laid over its lines is not what is held here."""
    named = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "append":
            held = node.args
        elif isinstance(node, ast.List):
            held = node.elts
        elif isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            held = [node.elt]
        else:
            continue
        for each in held:
            first = each.elts[0] if isinstance(each, ast.Tuple) and each.elts else None
            if (
                isinstance(first, ast.Constant)
                and isinstance(first.value, str)
                and re.fullmatch(r"[a-z_.]+", first.value)
            ):
                named.add(first.value)
    return named


def test_a_problem_is_read_from_the_loader_however_its_call_is_laid():
    """A made loader: a kind appended, listed and built into a list, each on one line and over several."""
    made = (
        'problems.append(("one.a", message))\n'
        "problems.append(\n    (\n        'one.b',\n        message,\n    )\n)\n"
        'found = [("two.a", m)]\n'
        'found += [\n    ("two.b", m),\n    ("two.c", m),\n]\n'
        'shape = [("three.a", e) for e in errors]\n'
        'shape = [\n    (\n        "three.b",\n        e,\n    )\n    for e in errors\n]\n'
        'table = {"not.a": ("not.b", 1)}\n'
        'other = ("not.c", 2)\n'
    )
    assert _named_problems(made) == {"one.a", "one.b", "two.a", "two.b", "two.c", "three.a", "three.b"}


def test_every_problem_the_loader_names_is_a_kind_and_every_kind_has_a_type():
    named = _named_problems((ROOT / "arbor" / "pack" / "loader.py").read_text(encoding="utf-8"))
    # One of each form the loader writes a problem in: appended, listed, built into a list.
    assert {"knowledge.dir", "dir.results", "retired.plugins", "lifecycle.skill", "component.unknown"} <= named
    assert not named - set(schema.KINDS), sorted(named - set(schema.KINDS))
    assert all(kind.type in schema.TYPES for kind in schema.KINDS.values())
    assert all(
        set(kind.answers()) | set(kind.today) <= {schema.REFUSED, schema.WARNING, schema.SILENT, schema.ERROR}
        for kind in schema.KINDS.values()
    )


def test_validate_pack_says_what_pack_problems_says(tmp_path):
    def edit(doc):
        doc["plugins"] = ["dossier"]
        doc["objective"]["kind"] = "guess"
        doc["validator"]["bench"] = "validator/none.sh"

    pack = loader.load_pack(_pack(tmp_path, edit))
    problems = loader.pack_problems(pack)
    assert loader.validate_pack(pack) == [message for _kind, message in problems]
    assert {"retired.plugins", "objective.kind", "validator.bench"} <= {kind for kind, _message in problems}


# ── the stated schema ────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_pack_that_states_the_current_schema_first_and_lacks_nothing_has_no_finding(tmp_path):
    report = schema.check(_pack(tmp_path, first=schema.ID))
    assert report.findings == [] and report.stated == schema.ID and report.read_as == schema.CURRENT
    assert report.doc()["ok"] == {schema.COMPONENT: True, schema.STANDALONE: True}


@pytest.mark.parametrize(
    "stated, kind, answer",
    [
        (None, "schema.missing", schema.WARNING),
        (f"{schema.NAME}/{schema.CURRENT - 1}", "schema.older", schema.WARNING),
        (f"{schema.NAME}/{schema.CURRENT + 1}", "schema.future", schema.REFUSED),
        ("3", "schema.malformed", schema.REFUSED),
        (3, "schema.malformed", schema.REFUSED),
        ("arbor.pack/v3", "schema.malformed", schema.REFUSED),
    ],
)
def test_the_stated_schema_gets_one_of_three_answers(tmp_path, stated, kind, answer):
    report = schema.check(_pack(tmp_path, first=stated))
    found = [f for f in report.findings if f.kind.startswith("schema.")]
    assert [f.kind for f in found] == [kind]
    assert {found[0].answer(mode) for mode in schema.MODES} == {answer} and found[0].fix
    assert bool(report.refused(schema.STANDALONE)) == (answer == schema.REFUSED)


def test_a_schema_that_is_not_the_first_key_is_said(tmp_path):
    report = schema.check(_pack(tmp_path, lambda doc: doc.update({schema.SCHEMA_KEY: schema.ID})))
    assert _kinds(report) == ["schema.not_first"]


# ── keys ─────────────────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_key_arbor_does_not_know_is_a_warning_with_the_nearest_name(tmp_path):
    def edit(doc):
        doc["polcy"] = {"bundles": True}
        doc["objective"]["measurement"]["noise_band"] = 1.0
        doc["policy"]["acuracy_gate"] = True
        doc["mystery"] = 1

    report = schema.check(_pack(tmp_path, edit, first=schema.ID))
    found = {f.key: f for f in report.findings if f.kind == "key.unknown"}
    assert set(found) == {"polcy", "objective.measurement.noise_band", "policy.acuracy_gate", "mystery"}
    assert "did you mean `policy`" in found["polcy"].message
    assert "did you mean `objective.measurement.noise_band_pct`" in found["objective.measurement.noise_band"].message
    assert "did you mean `policy.accuracy_gate`" in found["policy.acuracy_gate"].message
    assert "did you mean" not in found["mystery"].message
    assert all(f.answer(mode) == schema.WARNING for f in found.values() for mode in schema.MODES)


@pytest.mark.parametrize(
    "path",
    [
        "description",
        "objective.unit",
        "objective.measurement.threshold_rel",
        "objective.measurement.noise_band_pct",
        "validator.protected",
        "constraints",
        "policy.accuracy_gate",
    ],
)
def test_each_critical_key_missing_is_a_warning_that_says_what_arbor_does_without_it(tmp_path, path):
    def edit(doc):
        here = doc
        *parents, last = path.split(".")
        for part in parents:
            here = here[part]
        del here[last]

    report = schema.check(_pack(tmp_path, edit, first=schema.ID))
    assert _kinds(report) == ["key.critical"]
    finding = report.findings[0]
    assert finding.key == path and schema.keys()[path].without in finding.message
    assert finding.type == schema.INCOMPLETE and finding.answer(schema.COMPONENT) == schema.WARNING


def test_a_pack_that_says_nothing_about_its_skills_is_refused_once_it_states_its_schema(tmp_path):
    def nothing(doc):
        doc.pop("skills", None)
        doc.pop("lifecycle", None)
        doc["policy"]["accuracy_gate"] = False  # an explicit false is a statement: no finding for it

    stamped = schema.check(_pack(tmp_path / "a", nothing, first=schema.ID))
    assert [(f.kind, f.type, f.key) for f in stamped.findings] == [
        ("skills.not_provided", schema.UNDECIDED, "lifecycle.load")
    ]
    assert all(stamped.refused(mode) for mode in schema.MODES)
    assert "lifecycle: {load: []}" in stamped.findings[0].fix, "the two ways out: load them, or state the absence"
    assert schema.skills_stated({}) == schema.NOT_PROVIDED

    unstamped = schema.check(_pack(tmp_path / "b", nothing))
    kinds = {f.kind: f for f in unstamped.findings}
    assert set(kinds) == {"schema.missing", "key.critical"} and not unstamped.refused(schema.STANDALONE)
    assert "is refused" in kinds["key.critical"].message


@pytest.mark.parametrize("key, value", [("lifecycle", {"load": []}), ("skills", [])])
def test_a_pack_that_states_it_loads_no_skills_starts_with_a_warning(tmp_path, key, value):
    def empty(doc):
        doc.pop("skills", None)
        doc.pop("lifecycle", None)
        doc[key] = value

    report = schema.check(_pack(tmp_path, empty, first=schema.ID))
    assert [(f.kind, f.type) for f in report.findings] == [("skills.empty", schema.INCOMPLETE)]
    assert not report.refused(schema.COMPONENT) and "by its own statement" in report.findings[0].message
    assert schema.skills_stated({key: value}) == schema.EMPTY
    assert schema.skills_stated({"skills": ["dossier-v1"]}) == schema.LOADED


def test_the_accuracy_gate_is_critical_for_a_serving_workload_only(tmp_path):
    def edit(doc):
        doc["workload"]["kind"] = "document"
        del doc["policy"]["accuracy_gate"]

    assert _kinds(schema.check(_pack(tmp_path, edit, first=schema.ID))) == []


def test_keys_and_files_nothing_reads_are_said(tmp_path):
    pack = _pack(tmp_path, lambda doc: doc["objective"]["measurement"].update(noise_floor="measured"), first=schema.ID)
    (pack / "roadmap.yaml").write_text("directions: []\n")
    report = schema.check(pack)
    assert sorted((f.kind, f.key) for f in report.findings) == [
        ("file.unread", "roadmap.yaml"),
        ("key.unread", "objective.measurement.noise_floor"),
    ]
    assert {f.type for f in report.findings} == {schema.UNREAD}


def test_count_is_an_alias_of_bench_repeats_which_wins_and_the_config_comes_before_the_alias(tmp_path):
    assert schema.bench_repeats({}) == schema.bench_repeats(None, None) == 1
    assert schema.bench_repeats({"count": 3}) == 3
    assert schema.bench_repeats({"count": 3, "bench_repeats": 2}) == 2
    assert schema.bench_repeats({"count": 3}, {"bench_repeats": 4}) == 4, "a config's repeats before a pack's alias"
    assert schema.bench_repeats({"bench_repeats": 2}, {"bench_repeats": 4}) == 2
    assert schema.bench_repeats({"count": "x", "bench_repeats": 0}) == 1
    same = _pack(
        tmp_path / "a", lambda doc: doc["objective"]["measurement"].update(count=2, bench_repeats=2), first=schema.ID
    )
    assert _kinds(schema.check(same)) == []
    differ = _pack(
        tmp_path / "b", lambda doc: doc["objective"]["measurement"].update(count=2, bench_repeats=1), first=schema.ID
    )
    found = schema.check(differ).findings
    assert [(f.kind, f.key) for f in found] == [("key.alias", "objective.measurement.count")]
    assert "which wins" in found[0].message and found[0].answer(schema.STANDALONE) == schema.WARNING


def test_a_tool_is_a_path_in_the_pack_that_must_be_there_or_a_command(tmp_path):
    def edit(doc):
        doc["tools"] = {
            "bench": "validator/bench.sh",
            "gone": "eval/none.py",
            "profile": "python3 -m some.module --flag",
        }

    found = schema.check(_pack(tmp_path, edit, first=schema.ID)).findings
    assert [(f.kind, f.key) for f in found] == [("tools.missing", "tools.gone")]


def test_a_start_is_refused_or_warned_by_the_finding_s_type_in_its_mode(tmp_path):
    def edit(doc):
        doc["objective"]["kind"] = "guess"  # unrunnable
        doc["mystery"] = 1  # unknown
        doc["component"] = {"later": True}  # a component key that is not built

    pack = _pack(tmp_path, edit)  # and it states no schema
    (pack / "notes").mkdir()  # a directory Arbor does not know
    for mode in schema.MODES:
        refused, warnings = schema.start(pack, mode)
        assert refused == ["unknown objective.kind: 'guess'"], mode
        said = " | ".join(warnings)
        assert all(part in said for part in ("does not state its schema", "`mystery`", "notes/", "component.later"))
        assert all(w.startswith("pack probe: ") for w in warnings)
    (pack / "results").mkdir()
    assert any("results/" in r for r in schema.start(pack, schema.COMPONENT)[0])
    assert not any("results/" in r for r in schema.start(pack, schema.STANDALONE)[0])
    assert any("results/" in w for w in schema.start(pack, schema.STANDALONE)[1])
    assert schema.start(_pack(tmp_path / "ok", first=schema.ID), schema.STANDALONE) == ([], [])


def test_the_start_asks_the_pack_s_check_in_both_modes(tmp_path, monkeypatch):
    from arbor import master

    def edit(doc):
        doc["validator"]["bench"] = "validator/none.sh"

    pack = _pack(tmp_path, edit, first=schema.ID)
    (pack / "notes").mkdir()
    campaign = loader.Campaign(
        pack=loader.load_pack(pack),
        config={"pack": "probe"},
        identity="",
        goal="",
        space={},
        session_root=tmp_path / "session",
    )
    refused, warnings = master._pack_answers(campaign)
    assert refused == ["bench script not found: validator/none.sh"], "standalone refuses what cannot run"
    assert any("notes/" in w for w in warnings)


def test_stamp_states_the_schema_first_and_leaves_the_rest_as_it_was(tmp_path):
    pack = _pack(tmp_path)
    path = pack / "pack.yaml"
    path.write_text("# a comment that stays first\n\n" + path.read_text())
    before = path.read_text()
    assert schema.stamp(pack) is True and schema.stamp(pack) is False
    after = path.read_text()
    assert after.replace(f"schema: {schema.ID}\n", "", 1) == before
    assert after.startswith("# a comment that stays first\n\nschema: ")
    assert _kinds(schema.check(pack)) == []


def test_a_pack_arbor_cannot_load_is_unreadable_and_nothing_raises(tmp_path):
    pack = _pack(tmp_path, lambda doc: doc.pop("validator"), first=schema.ID)
    report = schema.check(pack)
    assert ("key.required", "validator") in [(f.kind, f.key) for f in report.findings]
    assert report.refused(schema.STANDALONE) and report.refused(schema.COMPONENT)
    (pack / "pack.yaml").write_text("name: [unclosed\n")
    assert _kinds(schema.check(pack)) == ["yaml.broken"]
    (pack / "pack.yaml").write_text("- a list\n")
    assert _kinds(schema.check(pack)) == ["yaml.broken"]
    (pack / "pack.yaml").unlink()
    assert _kinds(schema.check(pack)) == ["yaml.missing"]


def test_what_the_loader_finds_is_in_the_check_with_its_type_and_today_s_answer(tmp_path):
    def edit(doc):
        doc["triggers"] = {"keep": ["x"]}

    pack = _pack(tmp_path, edit, first=schema.ID)
    (pack / "results").mkdir()
    (pack / "notes").mkdir()
    found = {f.kind: f for f in schema.check(pack).findings}
    assert set(found) == {"retired.triggers", "dir.results", "dir.unknown"}
    assert found["retired.triggers"].type == schema.RETIRED_T
    assert found["dir.unknown"].answer(schema.COMPONENT) == schema.WARNING
    assert found["dir.unknown"].today(schema.COMPONENT) == schema.REFUSED
    assert found["dir.results"].answer(schema.STANDALONE) == found["dir.results"].today(schema.STANDALONE)
    assert "dir.results" not in _kinds(schema.check(pack, allow_results=True))


# ── the tree, and the command ────────────────────────────────────────────────────────────────────────────────────────

#: The packs that state no schema yet. It only shrinks: a pack is stamped, or archived.
UNSTAMPED = 8


def test_a_pack_that_states_the_schema_has_no_finding_and_the_unstamped_ones_only_shrink():
    reports = [schema.check(pack) for pack in schema.packs(ROOT)]
    stamped = [r for r in reports if r.stated == schema.ID]
    assert {"serving", "serving-knowledge", "agentx"} <= {r.pack for r in stamped}
    assert not {r.pack: [f.message for f in r.findings] for r in stamped if r.findings}
    unstamped = [r.pack for r in reports if r.stated is None]
    assert len(unstamped) <= UNSTAMPED, f"{len(unstamped)} packs state no schema; it was {UNSTAMPED}"
    assert all(r.stated in (None, schema.ID) for r in reports)


def test_a_link_to_a_pack_is_its_second_name_and_not_a_second_pack(tmp_path):
    for name in ("b-pack", "a-pack"):
        (tmp_path / "packs" / name).mkdir(parents=True)
        (tmp_path / "packs" / name / schema.MANIFEST).write_text("name: x\n")
    (tmp_path / "packs" / "notes").mkdir()  # no manifest: not a pack
    try:
        (tmp_path / "packs" / "a_pack").symlink_to("a-pack", target_is_directory=True)
    except OSError:
        pytest.skip("this filesystem holds no links")
    assert [p.name for p in schema.packs(tmp_path)] == ["a-pack", "b-pack"]
    names = [p.name for p in schema.packs(ROOT)]
    assert len({p.resolve() for p in schema.packs(ROOT)}) == len(names), "each pack of this tree once"


def test_every_pack_in_the_tree_can_be_checked_and_none_is_unreadable():
    packs = schema.packs(ROOT)
    assert len(packs) >= 4
    for pack in packs:
        report = schema.check(pack)
        assert all(f.kind in schema.KINDS for f in report.findings), pack.name
        assert not [f for f in report.findings if f.type == schema.UNREADABLE], pack.name
        assert not [f for f in report.findings if f.kind in ("key.unknown", "key.type")], (
            pack.name,
            [f.message for f in report.findings if f.kind in ("key.unknown", "key.type")],
        )


def test_the_command_prints_the_findings_as_text_and_as_json_and_the_table_lists_every_kind():
    def run(*args):
        return subprocess.run([sys.executable, "-m", "arbor.pack", *args], capture_output=True, text=True, cwd=ROOT)

    out = run("check", "serving")
    assert out.returncode == 0 and out.stdout.startswith("serving: ")
    docs = json.loads(run("check", "serving", "agentx", "--json").stdout)
    assert [d["pack"] for d in docs] == ["serving", "agentx"]
    assert docs[0]["schema"] == "arbor.pack_check/1" and docs[0]["current"] == schema.ID
    assert all(set(f) >= {"kind", "type", "message", "answer", "today"} for d in docs for f in d["findings"])
    table = run("table").stdout
    assert all(name in table for name in schema.KINDS) and all(name in table for name in schema.TYPES)
    assert run("table", "--markdown").stdout.startswith("| finding | type |")
    assert run("check").returncode == 2


def test_pack_is_a_command_of_arbor_and_the_module_form_is_the_same_command():
    from arbor import version

    assert "pack" in version.COMMANDS

    def run(*args):
        return subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True, cwd=ROOT)

    top, module = run("arbor", "pack", "check", "serving", "--json"), run("arbor.pack", "check", "serving", "--json")
    assert top.returncode == module.returncode == 0 and json.loads(top.stdout) == json.loads(module.stdout)
    assert run("arbor", "pack", "table").stdout == run("arbor.pack", "table").stdout
    assert run("arbor", "pack", "diff", "serving-qwen", "serving").stdout.startswith("serving-qwen against serving")
    assert "python3 -m arbor pack" in run("arbor", "pack", "--help").stdout
    assert "pack check|table|stamp|diff|show" in run("arbor", "--help").stdout


def test_skills_that_do_not_resolve_give_no_owed_finding_and_are_recorded_at_debug_level(tmp_path, monkeypatch, caplog):
    import logging

    from arbor.lifecycle import owed

    def broken(*args, **kwargs):
        raise RuntimeError("the skills do not read")

    monkeypatch.setattr(owed, "never_paid", broken)
    with caplog.at_level(logging.DEBUG, logger="arbor"):
        assert schema.owed_findings(tmp_path / "packs" / "p", {"lifecycle": {"load": ["dossier:read"]}}) == []
    _one_debug_record(caplog, "arbor.pack.schema", "the skills a pack owes were not resolved")
