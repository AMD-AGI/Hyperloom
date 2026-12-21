# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host contract (arbor/interface.py): generated from the code, versioned, rendered, and held to what Arbor writes."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from arbor import checkpoints, component, interface, lifecycle, triggers, version
from arbor import contract as changes
from arbor.tests.test_iteration_safety import Turn, run, stub, world

REPO = Path(__file__).resolve().parents[2]


def _arbor(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "arbor", *args], cwd=REPO, capture_output=True, text=True, timeout=60)


# ── the contract is the code's ───────────────────────────────────────────────────────────────────────────────────────


def test_every_end_the_code_has_is_in_the_exit_table():
    table = interface.exit_table()
    ends = [e["end"] for e in table]
    assert len(ends) == len(set(ends))
    assert {e["reason"] for e in table if e["reason"]} == set(component.REASONS) | set(interface.STANDALONE_REASONS)
    assert {e["record"] for e in table} == {component.EXIT_RECORD, component.REFUSED_RECORD, None}
    codes = {e["code"] for e in table}
    # The three ends of a session's hand-over are the mode's own names: every copy of Arbor holds them, also one
    # that does not carry the cluster hand-over (arbor/cluster), whose file names the same three.
    for code in (
        0,
        component.EXIT_REFUSED,
        component.EXIT_UNREACHABLE,
        checkpoints.EXIT_PAUSED,
        component.EXIT_HANDOFF,
        component.EXIT_LEASE_HELD,
        component.EXIT_ROLL_CONFIG,
        component.EXIT_STUCK,
    ):
        assert code in codes, code
    assert None in codes  # any other code: a crash
    assert {e["outcome"] for e in table} <= set(interface.OUTCOMES)
    assert set(interface.exit_codes().values()) == codes - {None}
    # A paused run and an aborted one are the two a host most often reads wrong by their code.
    by_end = {e["end"]: e for e in table}
    assert (by_end["paused"]["code"], by_end["paused"]["outcome"]) == (76, interface.PAUSED)
    assert (by_end["aborted"]["code"], by_end["aborted"]["outcome"]) == (0, interface.BROKEN)
    # A standalone run exits 0 where a host's exits 3; its record says resumable all the same.
    assert [(e["end"], e["code"], e["standalone_code"]) for e in table if e["code"] != e["standalone_code"]] == [
        ("unreachable", component.EXIT_UNREACHABLE, 0)
    ]
    assert interface.end_of("no such end") == by_end["crash"] and interface.end_of("sigterm") == by_end["sigterm"]
    assert {e["end"] for e in table if e["outcome"] in interface.CAMPAIGN_ENDS} == {
        "done",
        "deadline",
        "map_exhausted",
        "sigterm",
        "review_rejected",
        "aborted",
        "retraction_conflict",
    }


def test_the_schemas_take_what_the_code_writes():
    exit_schema = interface.schema("exit")["properties"]
    assert exit_schema["reason"]["enum"] == [*component.REASONS, *interface.STANDALONE_REASONS]
    assert exit_schema["outcome"]["enum"] == list(interface.OUTCOMES)
    assert interface.schema("event")["properties"]["kind"]["enum"] == list(lifecycle.KINDS)
    for name, sid in interface.SCHEMAS.items():
        s = interface.schema(name)
        assert s["$id"] == sid and s["properties"]["schema"] == {"const": sid}, name


def test_the_journal_kinds_are_the_ones_the_code_writes():
    """A call of the journal's ``record`` says its kind as a literal, or by a name its module binds to one (the
    lifecycle's ``KIND_EVENT``, or a module's own ``_EVENT`` for it): a name is read as what the module holds."""
    import importlib

    call = r"\brecord\(\s*session(?:_dir)?\s*,\s*"
    found: set[str] = set()
    for path in (REPO / "arbor").rglob("*.py"):
        if "tests" not in path.parts:
            text = path.read_text()
            found |= set(re.findall(call + r'"([a-z_]+)"', text))
            names = set(re.findall(call + r"(_?[A-Z][A-Z_]*)\b", text))
            if names:
                module = importlib.import_module(".".join(path.relative_to(REPO).with_suffix("").parts))
                found |= {getattr(module, name) for name in names}
    assert found == set(lifecycle.KINDS)
    assert {lifecycle.KIND_CHAPTER, lifecycle.KIND_EVENT, lifecycle.KIND_TRIGGER} <= found, "the named ones are read"


def test_the_events_are_the_lifecycles_and_the_ones_that_fire_are_the_triggers():
    events = interface.contract()["events"]
    assert [e["name"] for e in events] == list(lifecycle.EVENT_NAMES)
    assert {e["name"] for e in events if e["fires"]} == set(triggers.FIRED)


def _semver(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split("."))


def test_the_contract_changes_only_with_a_fragment_that_says_so():
    current = f"{interface.VERSION[0]}.{interface.VERSION[1]}"
    fp = interface.fingerprint()
    waiting = interface.contract()["pending"]
    assert waiting == changes.summary() and all(set(c) == {"change", "intent"} for c in waiting)
    if waiting:
        # Ahead of its version by the pending changes: the number, and this fingerprint, are given on main.
        assert interface.FINGERPRINTS.get(current) != fp
    else:
        assert interface.FINGERPRINTS.get(current) == fp, (
            f"the host contract changed (its fingerprint is now {fp}) and no fragment says so: add one with "
            f"`python3 -m arbor.contract new <name> --intent ... --author ...`, name the version it will be as "
            f"@since(<name>) wherever a number would stand, and leave the generated pages as they are. A branch "
            f"takes no number: interface.VERSION and interface.FINGERPRINTS are written on main, with the pages "
            f"(docs/contract-changing.md)"
        )
    assert changes.problems() == []
    assert max(interface.FINGERPRINTS, key=_semver) == current
    assert interface.ID == f"arbor.host/{current}"


def test_the_docs_are_the_contract():
    if changes.pending():
        pytest.skip(
            "a contract change is pending: the pages are the last numbered contract's, and the numbering "
            "writes them (docs/contract-changing.md)"
        )
    assert interface.DOC_FILE.read_text().split(interface.DOC_BEGIN)[1].strip() == interface.markdown().strip(), (
        "docs/interface.md is stale: python3 -m arbor interface --write"
    )


def test_interface_and_version_print_it():
    out = _arbor("interface", "--json")
    assert out.returncode == 0, out.stderr
    doc = json.loads(out.stdout)
    assert doc["interface"] == interface.ID and interface.fingerprint(doc) == interface.fingerprint()
    info = json.loads(_arbor("version", "--json").stdout)
    assert info["interface"] == interface.ID and info["exit_codes"] == interface.exit_codes()
    assert info["timing"]["heartbeat_s"] == component.HEARTBEAT_S and info["exit_codes"]["paused"] == 76
    assert _arbor("interface").stdout.startswith(f"{interface.ID} (")


def test_provenance_names_the_arbor_that_writes():
    p = version.provenance()
    assert set(p) == {"version", "commit"} and p["version"] == version.VERSION
    assert p["commit"] is None or re.fullmatch(r"[0-9a-f]{40}", p["commit"])


def test_validate_says_what_is_wrong():
    s = interface.schema("refused")
    good = {"schema": "arbor.refused/1", "reasons": ["no"], "ts": "t", "arbor": {"version": "0", "commit": None}}
    assert interface.validate(good, s) == []
    bad = {"schema": "arbor.refused/2", "reasons": [], "extra": 1, "arbor": {"version": 0, "commit": None}}
    errors = interface.validate(bad, s)
    for said in (
        "not 'arbor.refused/1'",
        "no `ts`",
        "`extra` is not in the schema",
        "fewer than 1 items",
        "$.arbor.version: int where the schema takes string",
    ):
        assert any(said in e for e in errors), (said, errors)


# ── what Arbor writes validates ──────────────────────────────────────────────────────────────────────────────────────


def test_every_record_a_component_run_writes_validates(tmp_path, monkeypatch):
    """A component run that keeps a change and is then stopped by its host, and a start the host gets refused: each
    record a host reads carries its schema id and the Arbor that wrote it, and validates against its schema."""
    cfg, session, ws = world(tmp_path, component_mode=True)
    stub(
        monkeypatch,
        ws,
        session,
        [
            Turn(edit="x = 2", bench={"tput": 110.0}, bench_out="METRIC: 110"),
            Turn(edit="x = 3", bench=None, bench_out=component.Terminated()),
        ],
    )
    assert run(cfg, 2) == 0
    records = {
        "exit": session / component.EXIT_RECORD,
        "heartbeat": session / component.HEARTBEAT_FILE,
        "keep": session / component.OUTBOX / "0001" / component.KEEP_FILE,
    }
    for name, path in records.items():
        doc = json.loads(path.read_text())
        assert doc["schema"] == interface.SCHEMAS[name] and doc["arbor"] == version.provenance(), name
        assert interface.check_record(name, doc) == [], (name, interface.check_record(name, doc))
    ended = json.loads(records["exit"].read_text())
    assert (ended["reason"], ended["code"], ended["outcome"], ended["resumable"]) == ("sigterm", 0, "finished", False)
    beat = json.loads(records["heartbeat"].read_text())
    assert {"phase_started", "phase_deadline", "loop_epoch"} <= set(beat), "the heartbeat of arbor.host 2.4"
    assert json.loads((session / component.EXIT_FILE).read_text()) == ended, "the host's name: the same record"
    entries = [json.loads(line) for line in (session / lifecycle.JOURNAL).read_text().splitlines()]
    assert {e["kind"] for e in entries} >= {"chapter", "event"}
    for e in entries:
        assert interface.check_record("event", e) == [], e
    start = next(e for e in entries if e["name"] == "session_start")
    assert start["arbor"] == version.provenance()
    # A SIGTERM'd run fires `end` too (arbor.host 2.3), after its record and with it.
    end = [e for e in entries if e.get("name") == "end"]
    assert [{k: e[k] for k in ("reason", "detail", "code", "outcome", "resumable")} for e in end] == [
        {k: ended[k] for k in ("reason", "detail", "code", "outcome", "resumable")}
    ]
    assert entries[-1] == end[0], "the run's last entry"
    assert _arbor("interface", "--check", str(records["keep"])).returncode == 0

    config = json.loads(cfg.read_text())
    config["component"]["deadine"] = 1  # a key the block does not have: refused
    cfg.write_text(json.dumps(config))
    assert run(cfg, 1) == component.EXIT_REFUSED
    refused = json.loads((session / component.REFUSED_RECORD).read_text())
    assert interface.check_record("refused", refused) == [] and "deadine" in " ".join(refused["reasons"])
    assert json.loads((session / component.REFUSED_FILE).read_text()) == refused
    assert component.read_exit(session) is None and not (session / component.EXIT_FILE).exists(), (
        "a refusal clears the run before it: its end is not this start's"
    )


def test_a_copy_without_the_writers_of_the_pages_answers_the_contract_and_says_what_it_lacks(monkeypatch, capsys):
    """A copy of Arbor can carry the contract without the writers of its pages: `--json` and the tables answer,
    and a command that writes a page exits 2 naming the writer the copy does not carry. A writer that is there and
    cannot import a module of its own is a fault, and is raised."""
    import importlib

    real = importlib.import_module

    def absent(name, *args, **kwargs):
        if name.startswith("arbor.interface_"):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(interface.importlib, "import_module", absent)
    for flag in ("--guide", "--html", "--write"):
        assert interface.main([flag]) == 2
        said = capsys.readouterr().err
        assert "this copy of Arbor does not write the contract's pages" in said and "arbor.interface_" in said
    assert interface.main(["--json"]) == 0 and interface.main(["--markdown"]) == 0 and interface.main([]) == 0
    capsys.readouterr()

    def broken(name, *args, **kwargs):
        if name == "arbor.interface_guide":
            raise ModuleNotFoundError("No module named 'yaml'", name="yaml")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(interface.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError):
        interface.main(["--guide"])


# ── the contract's module stays a file ──────────────────────────────


def test_the_contract_s_module_is_a_file_that_the_client_and_the_tool_read():
    """``arbor/interface.py`` stays a file, with its tables and builders in ``arbor/interface_parts/``, and does
    not become a package of its own name. Two things read the FILE: the reference client takes a folder for
    Arbor's package when ``__main__.py`` and ``interface.py`` are files in it (``host._where``; a client of an
    earlier commit, or a host's own copy of it, asks the same of this tree), and the contract's tool reads the
    version and every fingerprint from the file's text (``contract._numbers``)."""
    from arbor import host

    module = Path(interface.__file__).resolve()
    package = module.parent
    assert module.name == "interface.py" and (package / "__main__.py").is_file()
    root, name, _python = host._where(arbor=package.parent)
    assert (root, name) == (package.parent, package.name)
    numbered, prints = changes._numbers(module.read_text(encoding="utf-8"))
    assert numbered == tuple(interface.VERSION) and prints == interface.FINGERPRINTS


def test_the_file_gives_each_name_as_its_part_says_it():
    """The document is made by the parts, each from its own names, and the rest of the engine reads the same
    names through ``arbor/interface.py``. A name said again in the file would change what the engine reads and
    leave the document, and so the fingerprint, as it was: nothing would say that the two differ. So every name
    the file takes from a part is that part's own object."""
    import ast
    import importlib

    tree = ast.parse(Path(interface.__file__).read_text(encoding="utf-8"))
    taken = [
        (node.module, alias.name, alias.asname or alias.name)
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("arbor.interface_parts.")
        for alias in node.names
    ]
    assert taken, "the file takes its tables and builders from arbor/interface_parts"
    said_again = [
        given
        for module, name, given in taken
        if getattr(interface, given) is not getattr(importlib.import_module(module), name)
    ]
    assert not said_again, said_again
