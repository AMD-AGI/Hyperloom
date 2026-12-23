# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host contract: the contract's page, section by section, and who writes it.

A part of ``arbor.interface`` (``arbor/interface.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import importlib
import json

from arbor.interface_parts.names import _FOUR_COLUMNS, _THREE_COLUMNS, _TWO_COLUMNS


# ── docs/interface.md ─────────────────────────────────────────────────────────


def _cell(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value) or "-"
    return str(value).replace("|", "\\|")


def _md_ends(doc: dict) -> list[str]:
    """The tables' lines for how a run ends: the outcomes, and every end with its code."""
    out: list[str] = []
    out += ["", "### How a run ends", "", "| Outcome | Means |", _TWO_COLUMNS]
    out += [f"| `{k}` | {_cell(v)} |" for k, v in doc["outcomes"].items()]
    out += [
        "",
        "The campaign itself has ended at an `end` whose outcome is "
        + ", ".join(f"`{o}`" for o in doc["campaign_ends"])
        + ".",
        "",
    ]
    out += ["| End | Code | Outcome | Resumable | Record | A host should |", "| --- | --- | --- | --- | --- | --- |"]

    def code(e: dict) -> str:
        if e["code"] is None:
            return "any other"
        if e.get("standalone_code", e["code"]) != e["code"]:
            return f"{e['code']} (standalone: {e['standalone_code']})"
        return _cell(e["code"])

    out += [
        f"| `{e['end']}` | {code(e)} | `{e['outcome']}` | "
        f"{_cell(e['resumable'])} | {_cell(e['record'])} | {_cell(e['host'])} |"
        for e in doc["exit"]
    ]
    return out


def _md_events(doc: dict) -> list[str]:
    """The tables' lines for the journal and the events, with what each carries."""
    out: list[str] = []
    j = doc["journal"]
    out += [
        "",
        "### Events",
        "",
        f"Journal: `{j['file']}` (`{j['schema']}`), entries of kind "
        + ", ".join(f"`{k}`" for k in j["kinds"])
        + f". `seq`: {j['seq']}",
        "",
        (
            "Each event's entry carries `schema`, `seq`, `at`, `kind`, `name` and `iteration`, and the keys it carries "
            "below; a callback gets the same entry."
        ),
        "",
        "| Event | When | Fires | Carries |",
        _FOUR_COLUMNS,
    ]
    out += [
        f"| `{e['name']}` | {_cell(e['when'])} | {_cell(e['fires'])} | "
        + (", ".join(f"`{k}`" for k in e["fields"]) if e.get("fields") else "-")
        + " |"
        for e in doc["events"]
    ]
    out += ["", "| Event | Key | Says |", _THREE_COLUMNS]
    out += [
        f"| `{e['name']}` | `{k}` | {_cell(v)} |" for e in doc["events"] for k, v in (e.get("fields") or {}).items()
    ]
    if doc.get("retired_events"):
        out += [
            "",
            "Retired events: "
            + "; ".join(f"`{k}`, {v}" for k, v in doc["retired_events"].items())
            + ". A callback or a trigger skill on one is a warning for one release, then an unknown event.",
        ]
    return out


def _md_records(doc: dict) -> list[str]:
    """The tables' lines for the records, the schemas' shapes and the timing."""
    out: list[str] = []
    out += [
        "",
        "### Records",
        "",
        "| File | Schema | Schema file | Written | Modes |",
        "| --- | --- | --- | --- | --- |",
    ]
    out += [
        f"| `{r['file']}` | {_cell(r['schema'])} | {_cell(r['schema_file'])} | {_cell(r['written'])} | "
        f"{_cell(r['modes'])} |"
        for r in doc["records"]
    ]
    sc = doc["schemas"]
    out += ["", "### The schemas' shapes", "", _cell(sc["what"]) + ".", "", "| Schema file | Shape |", _TWO_COLUMNS]
    out += [f"| {_cell(k)} | `{v}` |" for k, v in sc["shapes"].items()]
    out += ["", "### Timing", "", "| Name | Value |", _TWO_COLUMNS]
    for k, v in doc["timing"].items():
        out.append(f"| `{k}` | {_cell(json.dumps(v) if isinstance(v, dict) else v)} |")
    return out


def _md_config(doc: dict) -> list[str]:
    """The tables' lines for the config's keys and the callbacks."""
    out: list[str] = []
    out += ["", "### The config's top-level keys a launcher sets", "", "| Key | What |", _TWO_COLUMNS]
    out += [f"| `{k}` | {_cell(v)} |" for k, v in doc["config"]["top_level"].items()]
    out += ["", "### The component block's keys", "", ", ".join(f"`{k}`" for k in doc["config"]["component_keys"])]
    cb = doc["callbacks"]
    out += ["", "### Callbacks", "", "| | |", _TWO_COLUMNS]
    out += [
        f"| where | {_cell('; '.join(f'`{k}`: {v}' for k, v in cb['where'].items()))} |",
        f"| form | `{json.dumps(cb['form'])}` |",
        f"| a command | {_cell(cb['command'])} |",
        f"| checked | {_cell(cb['checked'])} |",
        f"| its environment | {', '.join(f'`{e}`' for e in cb['env'])} |",
        f"| how it runs | {_cell(cb['run'])} |",
    ]
    return out


def _md_commands(doc: dict) -> list[str]:
    """The tables' lines for the commands a launcher hands Arbor."""
    out: list[str] = []
    lc = doc["launcher_commands"]
    out += [
        "",
        "### The commands a launcher hands Arbor",
        "",
        "Forms: " + "; ".join(f"`{k}`, {v}" for k, v in lc["forms"].items()) + f". Placeholders: "
        f"{lc['placeholders']}. Each run is journaled as kind `{lc['journal']['kind']}`, its name the command's, "
        "with "
        + "; ".join(f"`{k}`: {v}" for k, v in lc["journal"]["fields"].items())
        + f"; {lc['journal']['callback']}.",
        "",
        "| Command | Set in | Forms | Placeholders | Timeout | Waited for | Its status |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    out += [
        f"| `{name}` | {_cell(spec['set'])} | {_cell(spec['forms'])} | "
        f"{_cell('; '.join(f'`{{{k}}}` {v}' for k, v in spec['placeholders'].items()) or '-')} | "
        f"{_cell(spec['timeout'])} | {_cell(spec['waits'])} | {_cell(spec['status'])} |"
        for name, spec in lc["each"].items()
    ]
    return out


def _md_messages(doc: dict) -> list[str]:
    """The tables' lines for the messages: the inbox, the kinds, the answers and the values a body takes."""
    out: list[str] = []
    m = doc["messages"]
    out += [
        "",
        "### Messages",
        "",
        f"The inbox: `{m['dir']}`, a message per file (`{m['schema']}`), written as "
        f"{m['write']}. Each is answered by a `{m['event']}` event and moved to `{m['answered']}`; a file that is "
        f"not a message goes to `{m['not_messages']}`. Delivery: {m['delivery']}.",
        "",
        "| Kind | Body | What it does | When it acts |",
        _FOUR_COLUMNS,
    ]
    out += [
        f"| `{k}` | {_cell('; '.join(f'`{key}` ({v})' for key, v in spec['body'].items()) or '-')} | "
        f"{_cell(spec['effect'])} | {_cell(spec['acted_at'])} |"
        for k, spec in m["kinds"].items()
    ]
    out += ["", "| Answer | Means |", _TWO_COLUMNS]
    out += [f"| `{k}` | {_cell(v)} |" for k, v in m["answers"].items()]
    out += [
        "",
        "Values a body takes: "
        + "; ".join(f"`{key}`: " + ", ".join(f"`{v}`" for v in values) for key, values in m["values"].items())
        + ".",
    ]
    return out


def _md_queries(doc: dict) -> list[str]:
    """The tables' lines for each command that answers a question."""
    out: list[str] = []
    for name, q in doc["queries"].items():
        out += [
            "",
            f"### `arbor {name}`",
            "",
            f"`{q['command']}` prints one JSON object (`{q['schema']}`). It writes {q['writes']}. Exit: {q['exit']}.",
            "",
            "| Key | Says |",
            _TWO_COLUMNS,
        ]
        out += [f"| `{k}` | {_cell(v)} |" for k, v in q["fields"].items()]
        if q.get("takes"):
            out += [
                "",
                "It takes the start's own flags, as `arbor run` reads them:",
                "",
                "| Flag | Means |",
                _TWO_COLUMNS,
            ]
            out += [f"| `{k}` | {_cell(v)} |" for k, v in q["takes"].items()]
    return out


def _md_client(doc: dict) -> list[str]:
    """The tables' lines for the reference client and the launcher skills."""
    out: list[str] = []
    c = doc["client"]
    out += [
        "",
        f"### The reference client: `{c['module']}`",
        "",
        f"`{c['file']}` speaks `{c['speaks']}`. It needs {c['needs']}.",
        "",
        "| Function | Does |",
        _TWO_COLUMNS,
    ]
    out += [f"| `{k}` | {_cell(v)} |" for k, v in c["functions"].items()]
    out += ["", "What it adds to what it reads:", "", "| Read by | Key | Says |", _THREE_COLUMNS]
    out += [f"| `{fn}` | `{k}` | {_cell(v)} |" for fn, keys in c["adds"].items() for k, v in keys.items()]
    sk = doc["skills"]
    out += [
        "",
        "### Launcher skills",
        "",
        f"Type `{sk['type']}`, in "
        + (", ".join(f"`{f}`" for f in sk["families"]) or "no family")
        + f". Build one: {sk['build']}. "
        f"Each cites {sk['cites']}.",
    ]
    return out


def _md_lanes(doc: dict) -> list[str]:
    """The tables' lines for a kernel campaign's lanes."""
    out: list[str] = []
    ln = doc["lanes"]
    out += [
        "",
        "### Lanes: a kernel campaign",
        "",
        _cell(ln["what"]) + f". The kernel lane is `{ln['kernel']}`.",
        "",
        "| Step | Command | Does |",
        _THREE_COLUMNS,
    ]
    out += [f"| {row['step']} | `{_cell(row['command'])}` | {_cell(row['does'])} |" for row in ln["launch"]]
    out += ["", "| Config key | For a kernel lane |", _TWO_COLUMNS]
    out += [f"| `{k}` | {_cell(v)} |" for k, v in ln["config"].items()]
    out += ["", "| Stage | Lane | Intent | Done when |", _FOUR_COLUMNS]
    out += [
        f"| `{s['name']}` {s['title']} | `{s['lane']}` | `{s['intent']}` | {_cell(s['done_when'])} |"
        for s in ln["stages"]
    ]
    out += [
        "",
        f"The agent declares a stage's result ({', '.join(f'`{r}`' for r in ln['results'])}) on one line: "
        f"`{_cell(ln['declaration'])}`",
        "",
        "| Record | Holds |",
        _TWO_COLUMNS,
    ]
    out += [f"| `{k}` | {_cell(v)} |" for k, v in ln["records"].items()]
    out += ["", f"The end: {_cell(ln['end'])}.", ""]
    out += [f"- `{k}`: {_cell(v)}" for k, v in ln["other"].items()]
    return out


def _md_dealing(doc: dict) -> list[str]:
    """The tables' lines for dealing a map to workers in slots."""
    out: list[str] = []
    dl = doc["dealing"]
    out += [
        "",
        "### Dealing: workers in slots",
        "",
        _cell(dl["what"]) + ".",
        "",
        "| Verb | Command | Answer | Writes | Does |",
        "| --- | --- | --- | --- | --- |",
    ]
    out += [
        f"| `{v['verb']}` | `{_cell(v['command'])}` | `{v['answer']}` (`{v['schema_file']}`) | {_cell(v['writes'])} "
        f"| {_cell(v['does'])} |"
        for v in dl["verbs"]
    ]
    out += [
        "",
        f"- **Refused:** {_cell(dl['refused'])}.",
        f"- **The worker's deadline:** {_cell(dl['deadline'])}.",
        f"- **The reserve:** {_cell(dl['reserve']['what'])}.",
        *[f"  - `reserve_from` `{k}`: {_cell(v)}" for k, v in dl["reserve"]["reserve_from"].items()],
        f"  - **The round's floor:** {_cell(dl['reserve']['floor'])}.",
        *[f"    - `iteration_from` `{k}`: {_cell(v)}" for k, v in dl["reserve"]["iteration_from"].items()],
        *[f"  - `ab_from` `{k}`: {_cell(v)}" for k, v in dl["reserve"]["ab_from"].items()],
        f"- **The kernel lane:** {_cell(dl['kernel_lane'])}.",
        f"- **Dealing:** `{_cell(dl['deal'])}`.",
        f"- **The dealt order:** {_cell(dl['order'])}.",
        f"- **The client:** {_cell(dl['client'])}.",
        f"- **Paths:** {_cell(dl['paths'])}",
        (
            "- The three answers are a command's answers to the launcher, not records between a master and a "
            "worker; their schemas are beside the roles' for that reason."
        ),
    ]
    return out


def _md_attribution(doc: dict) -> list[str]:
    """The tables' lines for the attribution of an end and for the session's rows."""
    out: list[str] = []
    at, se = doc["attribution"], doc["session"]
    out += [
        "",
        "### Attribution: why an iteration or a run ended",
        "",
        _cell(at["where"]) + ".",
        "",
        "Verdicts: "
        + ", ".join(f"`{v}`" for v in at["verdicts"])
        + ". Controls: "
        + ", ".join(f"`{c}`" for c in at["controls"])
        + ".",
        "",
        "| `by` | Whose fault |",
        _TWO_COLUMNS,
    ]
    out += [f"| `{k}` | {_cell(v)} |" for k, v in at["by"].items()]
    out += [
        "",
        "Causes: " + ", ".join(f"`{c}`" for c in at["causes"]) + ".",
        "",
        "A run's end can also name a round's cause, which no row carries: "
        + "; ".join(f"`{c}`: {_cell(says)}" for c, says in at["round_causes"].items())
        + ".",
        "",
        f"### The session: `{se['file']}`",
        "",
        f"Format {se['format']}; its rows are in `{se['rows']}`.",
        "",
        "| Row key | Says |",
        _TWO_COLUMNS,
    ]
    out += [f"| `{k}` | {_cell(v)} |" for k, v in se["row"].items()]
    out += ["", f"{_cell(se['without'])}. `node`: {_cell(se['node'])}."]
    return out


class NotInThisCopy(Exception):
    """A command needs a writer of the contract's pages that this copy of Arbor does not carry. Its text is the
    writer's module."""


def _writer(name: str):
    """``arbor.<name>``, a writer of the contract's pages, imported now that a command asks for it. A copy of Arbor
    can carry the contract without the writers of its pages: the contract answers there, and its pages are not
    written."""
    try:
        return importlib.import_module(f"arbor.{name}")
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("arbor.interface_"):
            raise  # a writer is here and a module it needs is not: a fault, not a smaller copy
        raise NotInThisCopy(exc.name) from None
