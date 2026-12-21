# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Arbor's host interface, ``arbor.host``: one contract, generated from the code.

A launcher or a host (a scheduler, a cluster job, a host that runs Arbor as one of its components) depends on what
Arbor takes at its start, what it writes while it runs, and how it ends. ``python3 -m arbor interface --json`` prints
that contract, built from the constants the code itself uses, so it cannot drift from what runs:

- ``channels``: the five ways a launcher and Arbor talk: the start, messages in, events out, results out, the end;
- ``commands`` and ``config``: what a launcher starts, and the component block's keys;
- ``exit``: every way a run ends, with its exit code, its ``outcome`` (``OUTCOMES``: what kind of end it is), whether
  starting the same command again can help (``resumable``), the record that says so, and what a host should do;
- ``events`` and ``journal``: the lifecycle's events, the ones that fire, and the journal they are written to;
- ``records``: each file Arbor writes for others, with its schema id and, for the host's records, its JSON Schema in
  ``docs/schema/host/``;
- ``timing``: what a host plans by: the deadline's margin, the heartbeat, SIGTERM's grace, the phase caps, the
  iteration estimate;
- ``interfaces``: ``version --json``'s per-part versions, beside it.

``docs/interface.md`` is rendered from it: ``python3 -m arbor interface --write``. So is the guide,
``docs/interface-guide.md`` (``arbor/interface_guide.py``): the same contract in reading order, for a person, and
as one HTML page, ``docs/interface-guide.html`` (``arbor/interface_page.py``).

The contract's version is semver (``VERSION``). An additive change raises the minor, a breaking one the major.
``FINGERPRINTS`` holds each version's fingerprint, and a test fails when the contract changes and its version does
not. Version 1 is the interface hosts integrated against before it was published (``version --json``'s ``component``
1 to 5); 2.0 publishes it as it is, every host record now carrying its schema id and the Arbor that wrote it. 2.1
adds ``run --exit-at-handover`` (a host deals each worker report), the booking of an iteration a crash left at the
next start, and a group's umask on a group's session directory. 2.2: one driver per session, a second exits 73
(``lease_held``) once the session lock is still held after a minute. 2.3: the exit record in both modes
(``exit.json``; ``component_exit.json`` stays its alias under a host), with each end's ``code``, ``outcome`` and
``resumable``; ``end`` on every path, after the record; a refused start's record in both modes, which clears the
record of the run before it; a worker's pause exits 76, as every command's does; the config's top-level keys a
launcher sets, and the callbacks' protocol. 2.4: the heartbeat in both modes, with the phase's start and deadline (its
cap plus ``phase_grace_s``) and the loop's own time beside the thread's; the phase watchdog, which ends a run whose
phase runs past its deadline with exit 70 (``stuck``), as a crash ends. 2.5: the inbox (``messages``,
``arbor/inbox.py``): a message per file, ``arbor send`` to write one, each answered by a ``message`` event; STOP,
PAUSE, review.json and conflicts.json its aliases; a host's verdict on a KEEP, booked; a host's deadline, moved; and
under a host, the user's own ``~/.arbor/settings.env`` is not read. 2.6: each journal entry's ``seq``, its line number,
taken under a lock, a host's watermark; a verdict read twice is booked once. 2.7: ``arbor check``, what a start would
meet without starting it, and ``arbor status``, where a session is, each one JSON object (``queries``). 2.8: SIGTERM in
both modes: a standalone run stopped books the iteration in flight, writes its exit record and fires ``end``, as a
host's does; a deliberate stop holds the unmeasured streak. 2.9: ``component.interface``, the contract a host says it
speaks; one this Arbor does not serve is a warning at the start (``declared_mismatch``), never a refusal. 2.10: the
client and the skills: ``arbor.host``, the reference client in the standard library alone (``client``); the launcher
skill family (``skills``); what each event carries (``events``' ``fields``); the map and the KB export among the
records; and ``arbor check`` takes the start's own flags (``queries.check.takes``). 2.11: the cleanups. Every event
fires: ``review_decided``, ``map_exhausted`` and ``deadline_near`` are wired, and the three that never fired are
retired (``retired_events``: a callback or a trigger skill on one is a warning for one release). One way to run a
launcher's command (``launcher_commands``, arbor/commands.py): a list, a string split as a shell would, or a declared
shell line; one ``{name}`` placeholder syntax; a timeout; the status journaled as kind ``command``. The roles records'
schema ids carry the roles interface's version (``/3``; ``/1`` read for one release). Each command keeps its own
invocation record, naming the command that started it. 2.12: measure before map (arbor/profile_gate.py): a set map
waits for a profile of the served config, so ``map_set`` fires after one, a host's ``component.profile`` standing for
the root's; a launcher opts out with ``profile_before_map`` false and its reason, among the config's top-level keys.

2.13 and every later version: its paragraph, what the version added as its change said it, is in a module of
``arbor/interface_parts/``, a module a range of versions, named for the range's first (``history_2_75.py`` holds
2.75 and the versions after it, up to the next module's first). ``python3 -m arbor.contract number`` writes a new
version's paragraph there at a release, and makes the module of a range that has none yet (arbor/contract.py).

``vocabulary`` lists every name the contract defines: a launcher skill cites only those (arbor/skillcheck.py).

The records validate with ``validate``, a JSON Schema subset in the standard library alone, so a host can check a
record without installing anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

# The library names the module bound that the entry's own code does not use, bound as before:
# every name the module had, it still has, and a test reaches a library through it.
import importlib as importlib
import re as re
from collections.abc import Iterable as Iterable
from collections.abc import Iterator as Iterator

# Every name of every part, given back by an import: `arbor.interface_parts.<name>` is the part's own object.
from arbor.interface_parts.names import (
    _REFUSED_RECORD as _REFUSED_RECORD,
    _DOCS as _DOCS,
    _EXIT_RECORD as _EXIT_RECORD,
    _SCHEMA_GLOB as _SCHEMA_GLOB,
    _TWO_COLUMNS as _TWO_COLUMNS,
    _THREE_COLUMNS as _THREE_COLUMNS,
    _FOUR_COLUMNS as _FOUR_COLUMNS,
    _STORE_TRUE as _STORE_TRUE,
    NAME as NAME,
    _pending as _pending,
    ROOT as ROOT,
    SCHEMA_DIR as SCHEMA_DIR,
    DOC_FILE as DOC_FILE,
    DOC_BEGIN as DOC_BEGIN,
    EXIT_SCHEMA as EXIT_SCHEMA,
    REFUSED_SCHEMA as REFUSED_SCHEMA,
    HEARTBEAT_SCHEMA as HEARTBEAT_SCHEMA,
    EVENT_SCHEMA as EVENT_SCHEMA,
    KEEP_SCHEMA as KEEP_SCHEMA,
    MESSAGE_SCHEMA as MESSAGE_SCHEMA,
    CHECK_SCHEMA as CHECK_SCHEMA,
    STATUS_SCHEMA as STATUS_SCHEMA,
    USAGE_SCHEMA as USAGE_SCHEMA,
    METRIC_SCHEMA as METRIC_SCHEMA,
    ACCOUNT_SCHEMA as ACCOUNT_SCHEMA,
    DECISION_SCHEMA as DECISION_SCHEMA,
    REVIEW_SCHEMA as REVIEW_SCHEMA,
    CHECKPOINT_SCHEMA as CHECKPOINT_SCHEMA,
    SCHEMAS as SCHEMAS,
    ROLE_SCHEMA_DIR as ROLE_SCHEMA_DIR,
    ROLE_SCHEMAS as ROLE_SCHEMAS,
)
from arbor.interface_parts.ends import (
    FINISHED as FINISHED,
    HANDED_OVER as HANDED_OVER,
    BROKEN as BROKEN,
    NEEDS_PERSON as NEEDS_PERSON,
    RESUMABLE as RESUMABLE,
    PAUSED as PAUSED,
    REFUSED as REFUSED,
    OUTCOMES as OUTCOMES,
    _PAUSED_END as _PAUSED_END,
    _REFUSED_END as _REFUSED_END,
    _EXIT as _EXIT,
    exit_codes as exit_codes,
    _STANDALONE_CODES as _STANDALONE_CODES,
    STANDALONE_REASONS as STANDALONE_REASONS,
    CAMPAIGN_ENDS as CAMPAIGN_ENDS,
    exit_table as exit_table,
    _ENDS as _ENDS,
    end_of as end_of,
    campaign_ended as campaign_ended,
)
from arbor.interface_parts.tables import (
    CHANNELS as CHANNELS,
    LAUNCHER_KEYS as LAUNCHER_KEYS,
    callbacks_protocol as callbacks_protocol,
    queries as queries,
    client as client,
    skills as skills,
    _dealing_verbs as _dealing_verbs,
    _dealing_reserve as _dealing_reserve,
    dealing as dealing,
    _lane_launch as _lane_launch,
    _lane_other as _lane_other,
    lanes as lanes,
    KERNEL_LANE as KERNEL_LANE,
    BY_SAYS as BY_SAYS,
    attribution as attribution,
    caller as caller,
    launch as launch,
    timing as timing,
)
from arbor.interface_parts.rows import (
    _row_forge as _row_forge,
    _row_notes as _row_notes,
    _row_measured as _row_measured,
    _row_verdict as _row_verdict,
    session as session,
)
from arbor.interface_parts.validation import (
    SCHEMA_WORDS as SCHEMA_WORDS,
    SCHEMA_NAMED as SCHEMA_NAMED,
    shape as shape,
    shape_digest as shape_digest,
    schemas as schemas,
    _TYPES as _TYPES,
    _is as _is,
    _value_errors as _value_errors,
    _object_parts as _object_parts,
    _array_parts as _array_parts,
    validate as validate,
    schema as schema,
    check_record as check_record,
)
from arbor.interface_parts.document import (
    _host_records_last as _host_records_last,
    _host_records_next as _host_records_next,
    _host_records as _host_records,
    _other_records_last as _other_records_last,
    _other_records_next as _other_records_next,
    _other_records as _other_records,
    _contract_tables as _contract_tables,
    _journal_says as _journal_says,
)
from arbor.interface_parts.words import (
    _PATH_WORD as _PATH_WORD,
    _CAPS_WORD as _CAPS_WORD,
    _TICKED as _TICKED,
    _NAME as _NAME,
    _prose_names as _prose_names,
    _doc_names as _doc_names,
    _schema_names as _schema_names,
)
from arbor.interface_parts.page import (
    _cell as _cell,
    _md_ends as _md_ends,
    _md_events as _md_events,
    _md_records as _md_records,
    _md_config as _md_config,
    _md_commands as _md_commands,
    _md_messages as _md_messages,
    _md_queries as _md_queries,
    _md_client as _md_client,
    _md_lanes as _md_lanes,
    _md_dealing as _md_dealing,
    _md_attribution as _md_attribution,
    NotInThisCopy as NotInThisCopy,
    _writer as _writer,
)


#: The contract's version: (major, minor). Written by ``python3 -m arbor.contract number`` at a release and by nothing
#: else: a change to the contract adds a file under ``arbor/contract_pending/`` and takes no number (arbor/contract.py).
VERSION: tuple[int, int] = (2, 95)
ID = f"{NAME}/{VERSION[0]}.{VERSION[1]}"


#: Each version's fingerprint (``fingerprint()``): the contract without the provenance of the Arbor that prints it,
#: at the release that wrote the version's number. ``number`` adds a version here; an entry never changes.
FINGERPRINTS: dict[str, str] = {
    "2.0": "c34edaf5c17369c3",
    "2.1": "e7ad4929c94616e1",
    "2.2": "e0d531178b3f9416",
    "2.3": "ec5181fb023ffd22",
    "2.4": "a73f2dc9eb6230da",
    "2.5": "62e768138a2f1646",
    "2.6": "2a80c0cf14324022",
    "2.7": "6e314ea2e07b00cf",
    "2.8": "e362c6ad5237e914",
    "2.9": "a59dc714e2a41be8",
    "2.10": "77ff41252ccf78fd",
    "2.11": "f460a83e8cb26b37",
    "2.12": "e439aca4a828a9ae",
    "2.13": "255dc7c02e62e2af",
    "2.14": "3ea3c657b47d6412",
    "2.15": "353f1698073814f8",
    "2.16": "ef79477ea8ad161f",
    "2.17": "111c91f75b6dbecd",
    "2.18": "5ffb176e67c9761c",
    "2.19": "47b5c08396debba3",
    "2.20": "d50c0f73d9cdc3c8",
    "2.21": "0490a6f576b1159e",
    "2.22": "088852c4f7ffa7d0",
    "2.23": "3140cfdee0359c20",
    "2.24": "ea6645558ba5635f",
    "2.25": "80556eedd62a78d6",
    "2.26": "9a2969ac4dd16cca",
    "2.27": "b4e5186488521e21",
    "2.28": "cf8967847f3f20f4",
    "2.29": "3fa97dfb1e4116ae",
    "2.30": "b4b531966d3bfc42",
    "2.31": "82e0e1c851446114",
    "2.32": "d9309b2f90a98e01",
    "2.33": "44fd7559fa23083c",
    "2.34": "2a721f382cfe8aa8",
    "2.35": "0f034ca914592420",
    "2.36": "4a8d2789fa61844b",
    "2.37": "7eb860d62dd008a0",
    "2.38": "5a16d81bf51988e0",
    "2.39": "4272b6a5984f1d25",
    "2.40": "c9e011e3e8365186",
    "2.41": "c3acd28cd00a4400",
    "2.42": "722af02b28ceb827",
    "2.43": "f438d1ba33181f49",
    "2.44": "fe4ff2866d5172d1",
    "2.45": "240f3344ead4e71f",
    "2.46": "2a7e29308f2317e1",
    "2.47": "8055eddede7025d4",
    "2.48": "e8bc3ce6c9abfd7f",
    "2.49": "d885d7d4d8c8de35",
    "2.50": "a0101da072f3fd7e",
    "2.51": "e33f1d3dd61feb5b",
    "2.52": "b11650c61b261d71",
    "2.53": "46ce9493a8742b90",
    "2.54": "eae05dc3fbe95b29",
    "2.55": "dca05e5fbb9c9a30",
    "2.56": "2bb40273ef2f7757",
    "2.57": "6f51d15c06a06638",
    "2.58": "853891ebc42adad4",
    "2.59": "3b9e489df587ebcb",
    "2.60": "8a088368284f76e5",
    "2.61": "cc4202646ad42c7c",
    "2.62": "87f9e117341b7b57",
    "2.63": "3c8218815f12df92",
    "2.64": "0a6df178728403ed",
    "2.65": "22b5b1479154f2dd",
    "2.66": "f4a381efb53ece54",
    "2.67": "822a46281de47671",
    "2.68": "7031a14bad380e39",
    "2.69": "a006c99b27d1934c",
    "2.70": "1c6ee5aaa073a99d",
    "2.71": "886c6f74c98e7162",
    "2.72": "0087a3326b44492d",
    "2.73": "adbaf9e0c9bc47f0",
    "2.74": "080d36f5b3b0a145",
    "2.75": "034e987cfe9bf617",
    "2.76": "ad08f1d7947ba87c",
    "2.77": "58c521824755cedf",
    "2.78": "6d82b20e2cec4afb",
    "2.79": "1d6adee476240ec4",
    "2.80": "22ae063f0dabcc3b",
    "2.81": "f048279b9878778c",
    "2.82": "8dbb4a46771b48b7",
    "2.83": "e05b235999bdac00",
    "2.84": "9abe4c9d473866bf",
    "2.85": "030989b2c2bc167e",
    "2.86": "a2d6f0cc1659404d",
    "2.87": "480b1ccf360981f8",
    "2.88": "920306a8f7baed85",
    "2.89": "91537c712b71549e",
    "2.90": "09f3596485a6fbd5",
    "2.91": "3a18803668eded24",
    "2.92": "3c022e5e5f451ccf",
    "2.93": "e266de1ffa200f5a",
    "2.94": "540989e4777b9b6d",
    "2.95": "1b25aad0a04e948a",
}


def declared_mismatch(declared) -> str | None:
    """A host's ``component.interface`` against this Arbor's contract: what to warn of at the start, or None when this
    Arbor serves it. The host names the contract it speaks: "2" (any 2.N) or "2.N" (2.N or later). Never a refusal."""
    import re

    text = str(declared).strip()
    found = re.fullmatch(r"(\d+)(?:\.(\d+))?", text)
    if found is None or isinstance(declared, bool):
        return (
            f'component.interface {declared!r} is not a contract version: "{VERSION[0]}" or '
            f'"{VERSION[0]}.N" (this Arbor speaks {ID})'
        )
    major, minor = int(found.group(1)), found.group(2)
    if major != VERSION[0]:
        return (
            f"the host speaks {NAME}/{text}, and this Arbor {ID}: another major version, whose ends, records "
            f"and messages may not be the ones the host reads"
        )
    if minor is not None and int(minor) > VERSION[1]:
        return (
            f"the host speaks {NAME}/{text}, and this Arbor {ID}: what {major}.{VERSION[1] + 1} to {text} added "
            f"is not in this Arbor"
        )
    return None


def _contract_head() -> dict:
    """The contract's first keys: what it is, the commands, the config, the messages, the outcomes and the exits."""
    from arbor import component
    from arbor.records import inbox
    from arbor import version

    return {
        "interface": ID,
        "arbor": version.provenance(),
        "interfaces": dict(version.INTERFACES),
        # The changes merged since the last release (arbor/contract.py): the contract is then ahead of ``interface``.
        "pending": _pending(),
        "channels": dict(CHANNELS),
        "commands": list(version.COMMANDS),
        "config": {
            "modes": list(component.MODES),
            "top_level": dict(LAUNCHER_KEYS),
            "component_keys": list(component.BLOCK_KEYS),
        },
        "callbacks": callbacks_protocol(),
        "messages": inbox.contract(),
        "queries": queries(),
        "outcomes": dict(OUTCOMES),
        "campaign_ends": list(CAMPAIGN_ENDS),
        "exit": exit_table(),
        "exit_codes": exit_codes(),
    }


def contract() -> dict:
    """The contract, as ``interface --json`` prints it."""
    from arbor import component, lifecycle, triggers
    from arbor.measure import commands

    fired = set(triggers.FIRED)
    host_records = _host_records()
    other_records = _other_records()
    return {
        **_contract_head(),
        "journal": _journal_says(),
        "events": [
            {
                "name": name,
                "when": when,
                "fires": name in fired,
                **({"fields": dict(lifecycle.EVENT_FIELDS[name])} if name in lifecycle.EVENT_FIELDS else {}),
            }
            for name, when in lifecycle.EVENTS
        ],
        "retired_events": dict(lifecycle.RETIRED_EVENTS),
        "launcher_commands": commands.contract(),
        "records": (
            [
                {"file": f, "schema": s, "schema_file": f"docs/schema/host/{n}.schema.json", "written": w, "modes": m}
                for f, s, n, w, m in host_records
            ]
            + [
                {
                    "file": f,
                    "schema": s,
                    "schema_file": n and f"docs/schema/roles/{n}.schema.json",
                    "written": w,
                    "modes": list(component.MODES),
                }
                for f, s, n, w in other_records
            ]
        ),
        **_contract_tables(),
    }


def fingerprint(doc: dict | None = None) -> str:
    """The contract's fingerprint: sha256 of its canonical JSON, without ``arbor`` (the Arbor that printed it)."""
    doc = dict(contract() if doc is None else doc)
    doc.pop("arbor", None)
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def vocabulary(doc: dict | None = None) -> set[str]:
    """Every name the contract defines: its keys at every depth and its values that are names; in its prose and its
    record schemas' (``SCHEMA_DIR``), the names quoted in backticks, the paths and files named, and the names in
    capitals (STOP, SIGTERM); the schemas' ids, properties and values. A launcher skill cites these alone
    (arbor/skillcheck.py)."""
    doc = contract() if doc is None else doc
    found: set[str] = set()
    _doc_names(doc, found)
    for path in sorted([*SCHEMA_DIR.glob(_SCHEMA_GLOB), *ROLE_SCHEMA_DIR.glob(_SCHEMA_GLOB)]):
        _schema_names(json.loads(path.read_text()), found)
    return found


def _md_head(doc: dict) -> list[str]:
    """The tables' first lines: the contract's name, its fingerprint and the channels."""
    # The version's recorded fingerprint, not this tree's: a branch that changes the contract takes no number, and
    # a line of this page that every such branch changed would be one where any two of them meet.
    numbered = doc["interface"].rpartition("/")[2]
    out = [
        f"## The contract: `{doc['interface']}`",
        "",
        f"Fingerprint `{FINGERPRINTS.get(numbered, fingerprint(doc))}`. Changes merged since the last release "
        f"are in `arbor/contract_pending/`, and `python3 -m arbor interface --json` names them "
        f"(`pending`); the tables below include them. The per-part versions beside it (`version --json`): "
        + ", ".join(f"{k} {v}" for k, v in doc["interfaces"].items())
        + ".",
        "",
        "### The channels",
        "",
        "| Channel | Today |",
        _TWO_COLUMNS,
    ]
    out += [f"| {k} | {_cell(v)} |" for k, v in doc["channels"].items()]
    return out


def markdown(doc: dict | None = None) -> str:
    """The contract as the tables ``docs/interface.md`` carries below its marker."""
    doc = contract() if doc is None else doc
    sections = (
        _md_head,
        _md_ends,
        _md_events,
        _md_records,
        _md_config,
        _md_commands,
        _md_messages,
        _md_queries,
        _md_client,
        _md_lanes,
        _md_dealing,
        _md_attribution,
    )
    return "\n".join(line for section in sections for line in section(doc)) + "\n"


def write(root: Path = ROOT) -> list[Path]:
    """Regenerate ``docs/interface.md``'s tables and the guide (``docs/interface-guide.md``); the files that
    changed."""
    interface_guide = _writer("interface_guide")
    doc = root / DOC_FILE.relative_to(ROOT)
    head = doc.read_text().split(DOC_BEGIN)[0] if doc.is_file() else "# Arbor's host interface\n"
    body = f"{head.rstrip()}\n\n{DOC_BEGIN}\n\n{markdown()}"
    changed = []
    if not doc.is_file() or doc.read_text() != body:
        doc.write_text(body)
        changed.append(doc)
    return changed + interface_guide.write(root)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m arbor interface",
        description="Arbor's host interface: the contract a launcher or a host reads.",
    )
    p.add_argument("--json", action=_STORE_TRUE, help="the contract as JSON")
    p.add_argument("--markdown", action=_STORE_TRUE, help="the tables docs/interface.md carries")
    p.add_argument("--guide", action=_STORE_TRUE, help="the contract as a guide for a person (docs/interface-guide.md)")
    p.add_argument("--html", action=_STORE_TRUE, help="the guide as one HTML page (docs/interface-guide.html)")
    p.add_argument("--write", action=_STORE_TRUE, help="regenerate docs/interface.md's tables and the guide")
    p.add_argument("--check", metavar="FILE", help="check a host record against its schema: exit 1 when it fails")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return _answer(args)
    except NotInThisCopy as exc:
        print(
            f"[interface] this copy of Arbor does not write the contract's pages: it does not carry {exc}",
            file=sys.stderr,
        )
        return 2


def _answer(args: argparse.Namespace) -> int:
    if args.write:
        for path in write():
            print(f"wrote {path.relative_to(ROOT)}")
        return 0
    if args.check:
        doc = json.loads(Path(args.check).read_text())
        name = next((n for n, s in SCHEMAS.items() if doc.get("schema") == s), None) if isinstance(doc, dict) else None
        if name is None:
            print(f"{args.check}: no `schema` this Arbor knows ({', '.join(SCHEMAS.values())})", file=sys.stderr)
            return 1
        errors = check_record(name, doc)
        for e in errors:
            print(f"{args.check}: {e}", file=sys.stderr)
        return 1 if errors else 0
    if args.markdown:
        print(markdown(), end="")
        return 0
    if args.html:
        print(_writer("interface_page").page(), end="")
        return 0
    if args.guide:
        print(_writer("interface_guide").guide(), end="")
        return 0
    if args.json:
        print(json.dumps(contract(), indent=2))
        return 0
    print(f"{ID} ({fingerprint()}): python3 -m arbor interface --json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
