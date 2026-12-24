# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The pack command in process (arbor/pack/__main__.py), and how a framework's launch line is built
(arbor/frameworks/base.py), one piece at a time.

- the command: a pack by name or directory; a check's report as text, most severe first; a pack as it is loaded
  (``show``), over its base, with where each key and file comes from; the table of findings; each command's output
  and exit code;
- the launch: ``env`` in front of the server (sorted, quoted, notes and redacted values left off), the background
  launch and component mode's ``setsid`` launch with its PID file, the host's entrypoint, the cards a server is
  confined to, and the shell quoting of a bare JSON value.

test_pack_schema.py, test_pack_extends.py and test_pack_diff.py run the command as a subprocess, which the suite's
coverage does not see, and test_frameworks.py and test_frameworks_parity.py hold each framework's commands whole."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest
import yaml

from arbor import frameworks
from arbor.frameworks import base as fw_base
from arbor.pack import __main__ as pack_cli
from arbor.pack import schema

ROOT = Path(__file__).resolve().parents[2]


def _pack(root: Path, name: str, doc: dict, files: dict[str, str] | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / schema.MANIFEST).write_text(yaml.safe_dump(doc, sort_keys=False))
    for rel, text in (files or {}).items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(text)
    return d


# ── the command ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_pack_is_named_under_packs_or_given_by_its_directory(tmp_path, monkeypatch):
    assert pack_cli.resolve("serving") == ROOT / "packs" / "serving"
    assert pack_cli.resolve("serving", root=tmp_path) == tmp_path / "packs" / "serving"
    own = _pack(tmp_path, "mine", {"name": "mine"})
    assert pack_cli.resolve(str(own)) == own
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bare").mkdir()
    assert pack_cli.resolve("bare") == Path("bare"), "a directory here, pack.yaml or not"
    assert pack_cli.resolve("nowhere") == ROOT / "packs" / "nowhere"


def test_a_report_with_nothing_found_is_one_line():
    report = schema.Report(pack="p", dir="/p")
    assert pack_cli.text(report, schema.STANDALONE) == (
        f"p: no schema stated (read as {schema.NAME}/{schema.UNSTATED}); this Arbor reads {schema.ID}: nothing found\n"
    )


def test_a_report_lists_the_most_severe_first_with_the_mode_s_answer_and_the_fix():
    report = schema.Report(
        pack="p",
        dir="/p",
        stated="arbor.pack/3",
        base="serving",
        findings=[
            schema.Finding("schema.older", "an older schema", fix="state arbor.pack/3"),
            schema.Finding("yaml.broken", "pack.yaml is not a mapping"),
            schema.Finding("dir.results", "results/ in the pack"),
        ],
    )
    assert pack_cli.text(report, schema.COMPONENT).splitlines() == [
        f"p: arbor.pack/3; this Arbor reads {schema.ID}; extends serving",
        "  [unreadable: refused] pack.yaml is not a mapping",
        "  [unsafe: refused] results/ in the pack",
        "  [stale: warning] an older schema",
        "      -> state arbor.pack/3",
    ]
    assert "  [unsafe: warning] results/ in the pack" in pack_cli.text(report, schema.STANDALONE)


@pytest.fixture
def derived(tmp_path) -> Path:
    _pack(
        tmp_path,
        "base",
        {"name": "base", "objective": {"metric": "tput", "direction": "max"}, "constraints": ["a", "b"], "extra": 1},
        {"knowledge/k.md": "k\n"},
    )
    return _pack(
        tmp_path,
        "derived",
        {
            "name": "derived",
            "extends": "base",
            "objective": {"metric": "lat"},
            "constraints": {"add": ["c"]},
            "extra": None,
        },
        {"notes.md": "n\n"},
    )


def test_show_says_what_a_derived_pack_takes_edits_and_removes_from_its_base(derived):
    lines = pack_cli.shown(derived).splitlines()
    assert lines[:5] == [
        "# derived, which extends base",
        "# from derived: name, objective.metric",
        "# lists of the base's it edits: constraints",
        "# taken out of the base: extra",
        "# every other key is base's",
    ]
    assert yaml.safe_load("\n".join(lines[5 : lines.index("# files")])) == {
        "name": "derived",
        "objective": {"metric": "lat", "direction": "max"},
        "constraints": ["a", "b", "c"],
    }
    assert lines[lines.index("# files") + 1 :] == ["#   knowledge/k.md   (base)", "#   notes.md   (derived)"]


def test_show_as_json_carries_each_key_s_origin(derived):
    doc = json.loads(pack_cli.shown(derived, as_json=True))
    assert (doc["pack"], doc["extends"], doc["removed"]) == ("derived", "base", ["extra"])
    assert doc["keys"] == {
        "name": "derived",
        "objective.metric": "derived",
        "objective.direction": "base",
        "constraints": "base, edited by derived",
    }


def test_show_of_a_pack_that_extends_nothing_says_so(tmp_path):
    own = _pack(tmp_path, "solo", {"name": "solo", "constraints": ["a"]})
    assert pack_cli.shown(own).splitlines() == [
        "# solo: it extends nothing; this is its own pack.yaml",
        "name: solo",
        "constraints:",
        "- a",
        "# files",
    ]


def test_the_table_has_every_finding_in_type_order_then_the_types_with_their_counts():
    plain, types = pack_cli.table().split("\n\n")
    rows = plain.splitlines()
    assert rows[0].split()[:2] == ["finding", "type"] and len(rows) == len(schema.KINDS) + 1
    order = [pack_cli.ORDER.index(schema.KINDS[r.split()[0]].type) for r in rows[1:]]
    assert order == sorted(order)
    markdown, md_types = pack_cli.table(markdown=True).split("\n\n")
    md = markdown.splitlines()
    assert md[1] == "| " + " | ".join(["---"] * 7) + " |"
    first = sorted(k for k, v in schema.KINDS.items() if v.type == pack_cli.ORDER[0])[0]
    assert md[2].startswith(f"| `{first}` | `{schema.UNREADABLE}` | {schema.KINDS[first].says} |")
    unread = sum(v.type == schema.UNREAD for v in schema.KINDS.values())
    assert f"| `{schema.UNREAD}` | {schema.TYPES[schema.UNREAD][0]} | warning | warning | {unread} |" in md_types


def test_each_command_prints_its_output_and_exits_by_what_it_found(tmp_path, capsys):
    assert pack_cli.main(["table"]) == 0 and capsys.readouterr().out == pack_cli.table()
    copy = _pack(tmp_path, "unstamped", {"name": "unstamped"})
    (copy / schema.MANIFEST).write_text("# a note\n" + (copy / schema.MANIFEST).read_text())
    assert pack_cli.main(["stamp", str(copy)]) == 0
    assert capsys.readouterr().out == f"unstamped: states {schema.ID} now\n"
    assert (copy / schema.MANIFEST).read_text().splitlines()[:2] == ["# a note", f"schema: {schema.ID}"]
    pack_cli.main(["stamp", str(copy)])
    assert capsys.readouterr().out == "unstamped: already states one\n"
    assert pack_cli.main(["show", str(copy)]) == 0 and capsys.readouterr().out == pack_cli.shown(copy)
    assert pack_cli.main(["diff", "serving"]) == 2
    assert "name a pack and the pack to compare it with" in capsys.readouterr().err
    assert pack_cli.main(["check"]) == 2 and "name a pack, or pass --all" in capsys.readouterr().err


def test_diff_prints_text_or_json(capsys):
    assert pack_cli.main(["diff", "serving-qwen", "serving"]) == 0
    assert capsys.readouterr().out.startswith("serving-qwen against serving")
    assert pack_cli.main(["diff", "serving-qwen", "serving", "--json"]) == 0
    out = capsys.readouterr().out
    assert out.endswith("}\n") and isinstance(json.loads(out), dict)


def test_check_exits_2_when_a_start_is_refused_and_prints_one_json_document_per_pack(tmp_path, capsys):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / schema.MANIFEST).write_text("- not\n- a mapping\n")
    assert pack_cli.main(["check", str(broken)]) == 2
    assert "[unreadable: refused]" in capsys.readouterr().out
    assert pack_cli.main(["check", str(broken), "--json"]) == 2
    docs = json.loads(capsys.readouterr().out)
    assert [d["pack"] for d in docs] == ["broken"] and docs[0]["ok"] == {"component": False, "standalone": False}


# ── the launch line ──────────────────────────────────────────────────────────────────────────────────────────────


def test_env_in_front_is_sorted_quoted_and_leaves_notes_and_redacted_values_off():
    env = {"ZED": "1", "A_B": "x y", "_note": "for people", "TOKEN": {"sha256": "ab" * 32}}
    assert fw_base.env_prefix(env) == "env A_B='x y' ZED=1 "
    assert fw_base.env_prefix({"_only": "a note"}) == "" and fw_base.env_prefix({}) == ""


VLLM = {"framework": "vllm", "model_path": "/m", "model_name": "m", "port": 8123}


def test_the_launch_is_backgrounded_with_its_log_and_its_pid_echoed():
    adapter = frameworks.get(VLLM)
    serve = adapter.serve_cmd(VLLM, "--x 1")
    assert adapter.launch_cmd(VLLM, {"K": "v"}, "--x 1") == f"nohup env K=v {serve} > /tmp/server.log 2>&1 & echo $!"
    assert adapter.launch_cmd(VLLM, {}, "--x 1", log_path="/s/my log") == f"nohup {serve} > '/s/my log' 2>&1 & echo $!"


def test_component_mode_s_launch_is_its_own_group_whose_shell_writes_the_pid_first():
    adapter = frameworks.get(VLLM)
    serve = adapter.serve_cmd(VLLM, "")
    inner = f"echo $$ > '/s/server/server pid'; exec env K=v {serve}"
    assert adapter.launch_cmd(VLLM, {"K": "v"}, "", log_path="/s/server/log", pid_file="/s/server/server pid") == (
        f"setsid bash -c {shlex.quote(inner)} > /s/server/log 2>&1 < /dev/null & echo $!"
    )
    assert adapter.launch_cmd(VLLM, {}, "", pid_file="/p").endswith("> /tmp/server.log 2>&1 < /dev/null & echo $!")


def test_a_bare_json_flag_is_quoted_for_the_shell_and_said_once(monkeypatch, capsys):
    monkeypatch.setattr(fw_base, "_QUOTED", set())
    adapter = frameworks.get(VLLM)
    flags = '--compilation-config {"level": 3}'
    line = adapter.launch_cmd(VLLM, {}, flags)
    assert "--compilation-config '{\"level\": 3}'" in line
    adapter.launch_cmd(VLLM, {}, flags)
    assert capsys.readouterr().err.count("quoted a bare JSON value for the shell") == 1


def test_the_host_s_entrypoint_is_the_server_s_command():
    config = {**VLLM, "component": {"entrypoint": ["python3", "-m", "vllm.entrypoints.openai.api_server"]}}
    assert frameworks.get(config).serve_cmd(config, "").startswith("python3 -m vllm.entrypoints.openai.api_server /m ")
    assert frameworks.get({**VLLM, "component": {"entrypoint": []}}).entrypoint(VLLM) == "vllm serve"


def test_the_cards_go_to_rocr_and_hip_counts_them_from_zero():
    adapter = frameworks.get(VLLM)
    assert adapter.device_env({"A": "1", "HIP_VISIBLE_DEVICES": "4"}, "4, 5,6") == {
        "A": "1",
        "ROCR_VISIBLE_DEVICES": "4,5,6",
        "HIP_VISIBLE_DEVICES": "0,1,2",
    }
    assert adapter.device_env({"A": "1"}, None) == {"A": "1"}


@pytest.mark.parametrize(
    "flags,quoted,found",
    [
        ('--a {"x": [1, 2]} --b 1', "--a '{\"x\": [1, 2]}' --b 1", ['{"x": [1, 2]}']),  # spaces inside
        ("--a=[1,2]", "--a='[1,2]'", ["[1,2]"]),  # after an =
        ("--a x{1} --b '{\"k\":1}'", "--a x{1} --b '{\"k\":1}'", []),  # mid-word, quoted
        (
            '--a "say \\"{x}\\"" {"q":"a b"}',
            '--a "say \\"{x}\\"" \'{"q":"a b"}\'',
            ['{"q":"a b"}'],
        ),  # escapes, quotes in
        ("--a \\{x} [1]", "--a \\{x} '[1]'", ["[1]"]),  # an escaped brace
        ('{"a":{"b":[1]}}x --c', '\'{"a":{"b":[1]}}x\' --c', ['{"a":{"b":[1]}}x']),  # runs to a space
    ],
)
def test_a_bare_json_value_is_single_quoted_whole_and_anything_quoted_is_left(flags, quoted, found):
    assert fw_base.quote_bare_json(flags) == (quoted, found)
