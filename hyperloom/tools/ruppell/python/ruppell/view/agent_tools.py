# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The tools of the agent in `ruppell view` (agent.py), as the model is told of them: each tool's name, what it
gives and the schema of its input; the check of an input against its schema, before the tool runs; and the
blocks of a message that carry text and a tool's result to the model.
"""

from __future__ import annotations

import math
from typing import Optional

from ruppell.view.agent_limits import SQL_ROWS
from ruppell.view.markers import MAX_LABEL

#: JSON Schema's words for a value's type: what a tool's schema says, and what the check of an input reads.
OBJECT, ARRAY, INTEGER, NUMBER, BOOLEAN, STRING = "object", "array", "integer", "number", "boolean", "string"
#: How many items an array, or characters a string, may have where its schema names no most.
NO_LIMIT = 1 << 30


# -- a tool's schema ----------------------------------------------------------------------------------
def _obj(props: dict, required=()) -> dict:
    return {"type": OBJECT, "properties": props, "required": list(required), "additionalProperties": False}


def _integer(**more) -> dict:
    """An integer's schema, with what else it says: a description, the least, the most."""
    return {"type": INTEGER, **more}


def _string(**more) -> dict:
    """A string's schema, with what else it says: a description, the values it may be, its most characters."""
    return {"type": STRING, **more}


def _array(items: dict, **more) -> dict:
    """An array's schema, of items of one schema, with what else it says: its most items, a description."""
    return {"type": ARRAY, "items": items, **more}


_NS = _integer(description="ns from the run's origin")
_PROC = _string(description="a process's directory name, as listed in <run>")
_PROCS = _array(_string(), maxItems=64, description="processes; default all")
_STEPS = _array(_integer(), maxItems=500, description="step ids")
_STEP_SPAN = {"first_step": _integer(), "last_step": _integer()}
_TRACK = _integer(minimum=0)  # a track, by its index in its process
_LIMIT = _integer(minimum=1, maximum=100)  # the most rows a call of the steps or the findings tool asks for
_TOP = _integer(minimum=1, maximum=50)  # the most rows of a table, a process
_ID = _string(maxLength=20)  # one of the agent's markers: a proposal's id, or a kept marker's number as text
_MARK = {
    "kind": _string(enum=["point", "range"]),
    "t0": _NS,
    "t1": _NS,
    "proc": _PROC,
    "track": _TRACK,
    "label": _string(maxLength=MAX_LABEL),
    "note": _string(maxLength=4000),
}
MARK_FIELDS = tuple(_MARK)

#: A step's fields that the steps tool gives, in their order.
STEP_FIELDS = (
    "step",
    "kind",
    "phase",
    "start",
    "period_ns",
    "rows",
    "running",
    "ctx_max",
    "busy",
    "skew",
    "kernel_ns",
    "comm_wait_ns",
    "comm_refused",
    "host_blocks",
    "idle_ns",
    "last",
    "counted",
)
#: What the steps tool sorts by: for each of its sorts, a step's value, and whether the sort goes up when a call
#: names no order (by a step's id and by its start it does; by the others the largest comes first).
STEP_SORTS = {
    "step": (lambda s: s["step"], True),
    "start": (lambda s: s["start"], True),
    "duration": (lambda s: s["period_ns"], False),
    "busy": (lambda s: s.get("busy") or 0, False),
    "skew": (lambda s: s.get("skew") or 0, False),
    "comm_wait": (lambda s: max((s.get("comm_wait_ns") or {}).values(), default=0), False),
    "idle": (lambda s: max((s.get("idle_ns") or {}).values(), default=0), False),
}

TOOLS = [
    {
        "name": "run_facts",
        "description": "The run's facts beyond <run>: what was recorded, checks, stragglers, the index's build.",
        "input_schema": _obj({}),
    },
    {
        "name": "steps",
        "description": "Steps from the step table, one row per step across ranks; filter by kind, step ids or time, "
        "sort, and get a summary by kind (count, median, p90, max period). A row's fields: kind and "
        "phase; start and period_ns; rows (tokens in the batch) and running (requests); busy, the least "
        "busy rank's GPU share of the step; skew, the spread of kernel time across ranks over its mean; "
        "kernel_ns, comm_wait_ns (time inside collectives spent waiting for another rank), idle_ns and "
        "host_blocks, each per process; last, for the step's collective with the largest wait, the "
        "process the others waited for (it arrived last; other collectives in the step can wait the "
        "other way); counted, present when the step was a hardware-counter step, whose kernels ran "
        "serialized, so its times are not the program's.",
        "input_schema": _obj(
            {
                "kind": _string(description="decode, prefill, mixed, ...; default all"),
                **_STEP_SPAN,
                "t0": _NS,
                "t1": _NS,
                "sort": _string(enum=list(STEP_SORTS)),
                "order": _string(enum=["asc", "desc"]),
                "limit": _LIMIT,
            }
        ),
    },
    {
        "name": "analysis",
        "description": "GPU kernel time by category, module, kernel or op over a time range (each kernel clipped to "
        "it) or over steps, per process: total, count, mean, max, collective wait, share.",
        "input_schema": _obj(
            {
                "group": _string(enum=["category", "module", "kernel", "op"]),
                "t0": _NS,
                "t1": _NS,
                "steps": _STEPS,
                **_STEP_SPAN,
                "procs": _PROCS,
                "top": _TOP,
            },
            ["group"],
        ),
    },
    {
        "name": "stats",
        "description": "birdeye's tables (ruppell's report: kernel summary, op and category tables, "
        "collectives, per-rank tables) over a time range or steps. Ask for the tables you need with "
        "`sheets`: the time by step kind, weighted to every step the run recorded (what to rank by on a "
        "sampled run), is category_by_step_kind, kernel_by_step_kind, module_by_step_kind (a module is "
        "a scope with its layers' numbers folded, the backward pass apart) and op_by_step_kind; steps "
        "has each kind's steps, period and kernel time, with medians. One call in place of SQL "
        "groupings.",
        "input_schema": _obj(
            {
                "t0": _NS,
                "t1": _NS,
                "steps": _STEPS,
                **_STEP_SPAN,
                "procs": _PROCS,
                "sheets": _array(
                    _string(maxLength=60), maxItems=12, description="only these tables, by name; default all"
                ),
                "rank": _integer(description="the rank whose per-rank tables are shown"),
                "top": _TOP,
            }
        ),
    },
    {
        "name": "events",
        "description": "One track's events in a time range, as rows (index i, name, start, end, duration; a "
        "kernel's module), filtered by a name substring and sorted by start or duration.",
        "input_schema": _obj(
            {
                "proc": _PROC,
                "track": _TRACK,
                "t0": _NS,
                "t1": _NS,
                "query": _string(maxLength=200),
                "sort": _string(enum=["start", "dur"]),
                "limit": _integer(minimum=1, maximum=200),
            },
            ["proc", "track", "t0", "t1"],
        ),
    },
    {
        "name": "kernel",
        "description": "One kernel's details, as the Details tab shows them: its module and op (and the op's "
        "input shapes), graph replay, collective call and wait, launch, step; with peers, the same "
        "kernel on the other ranks.",
        "input_schema": _obj({"proc": _PROC, "i": _integer(minimum=0), "peers": {"type": BOOLEAN}}, ["proc", "i"]),
    },
    {
        "name": "rank_step",
        "description": "One step on every rank, aligned at each rank's start: busy share over the step, host "
        "blocks, idle gaps and the collectives that waited. Says which rank the others waited for.",
        "input_schema": _obj({"step": _integer()}, ["step"]),
    },
    {
        "name": "findings",
        "description": "The rules' findings: without id, every finding's title, severity and impact; with id, one "
        "finding with its occurrences.",
        "input_schema": _obj({"id": _string(maxLength=100), "limit": _LIMIT}),
    },
    {
        "name": "compare",
        "description": "This run against the second run the viewer was started with (--compare), by kind of step "
        "and batch.",
        "input_schema": _obj({}),
    },
    {
        "name": "sql",
        "description": "One read-only SELECT over the run database (DuckDB). Views: kernels, copies, activities, "
        "steps, api, cpu_ops, ranges (with names joined and dur_ns), and the tables names, ops, "
        "scopes, sigs, colls, ranks, procs, graphs. Times are absolute ns: subtract origin_ns. At most "
        f"{SQL_ROWS} rows come back.",
        "input_schema": _obj({"query": _string(maxLength=8000)}, ["query"]),
    },
    {
        "name": "markers",
        "description": "The run's markers (notes people, and you, placed on the timeline; kept ones are shared with "
        "everyone who opens the run): label, note, time, process, author. And your proposals in this "
        "conversation that the person has not kept or dismissed yet.",
        "input_schema": _obj({}),
    },
    {
        "name": "add_marker",
        "description": "Propose a marker on the timeline: a point (t0) or a range (t0 to t1), on every rank, on one "
        "process (proc), or on one of its tracks (proc and track), with a label of a few words and a "
        "short markdown note. The person sees it faint and dashed and keeps it (then everyone who opens "
        "the run sees it) or dismisses it. Propose markers only on what your answer points to, a few at "
        "most, and link each: [label](ruppell:marker/ID) with the id this returns.",
        "input_schema": _obj(_MARK, ["t0", "label"]),
    },
    {
        "name": "update_marker",
        "description": "Change one of your own markers: a proposal from this conversation (its id, like a3), or one "
        "the person kept from it (its number, as text). Give only the fields to change.",
        "input_schema": _obj({"id": _ID, **_MARK}, ["id"]),
    },
    {
        "name": "remove_marker",
        "description": "Withdraw one of your own markers: a proposal from this conversation, or one the person kept "
        "from it.",
        "input_schema": _obj({"id": _ID}, ["id"]),
    },
    {
        "name": "screenshot",
        "description": "A picture of the timeline as the person sees it now (the row names, the ruler with the "
        "marker lane, the visible rows), or of a time range within their view. It shows the view "
        "as it is: you cannot move it.",
        "input_schema": _obj({"t0": _NS, "t1": _NS}),
    },
]
for _t in TOOLS:
    _t["eager_input_streaming"] = True
SCHEMAS = {t["name"]: t["input_schema"] for t in TOOLS}
#: The tools that work in a conversation: they are given it, and the way to the page.
CONVERSATION_TOOLS = ("markers", "screenshot", "add_marker", "update_marker", "remove_marker")


# -- the check of an input ----------------------------------------------------------------------------
def _check_object(schema: dict, v, path: str) -> Optional[str]:
    """Why v is not the object a schema asks for, or None: the fields it must have, none the schema has not,
    and each field by its own schema."""
    if not isinstance(v, dict):
        return f"{path}: an object"
    for k in schema.get("required", []):
        if k not in v:
            return f"{path}.{k}: required"
    props = schema.get("properties", {})
    if schema.get("additionalProperties") is False and set(v) - set(props):
        return f"{path}: unknown {', '.join(sorted(set(v) - set(props)))}"
    for k, sv in v.items():
        e = check_input(props[k], sv, f"{path}.{k}") if k in props else None
        if e:
            return e
    return None


def _check_array(schema: dict, v, path: str) -> Optional[str]:
    """Why v is not the array a schema asks for, or None: a list, no longer than it may be, each item by the
    items' schema."""
    if not isinstance(v, list):
        return f"{path}: an array"
    if len(v) > schema.get("maxItems", NO_LIMIT):
        return f"{path}: at most {schema['maxItems']} items"
    for i, x in enumerate(v):
        e = check_input(schema.get("items", {}), x, f"{path}[{i}]")
        if e:
            return e
    return None


def _check_scalar(schema: dict, v, path: str) -> Optional[str]:
    """Why v is not of a schema's plain type (an integer, a number, true or false, a string of a length), or
    None."""
    t = schema.get("type")
    if t == INTEGER:
        if isinstance(v, bool) or not isinstance(v, int):
            return f"{path}: an integer"
    elif t == NUMBER:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return f"{path}: a number"
    elif t == BOOLEAN:
        if not isinstance(v, bool):
            return f"{path}: true or false"
    elif t == STRING:
        if not isinstance(v, str):
            return f"{path}: a string"
        if len(v) > schema.get("maxLength", NO_LIMIT):
            return f"{path}: at most {schema['maxLength']} characters"
    return None


def _check_bounds(schema: dict, v, path: str) -> Optional[str]:
    """Why v is none of the values a schema lists, or outside its bounds, or None."""
    t = schema.get("type")
    if "enum" in schema and v not in schema["enum"]:
        return f"{path}: one of {', '.join(map(str, schema['enum']))}"
    if t in (INTEGER, NUMBER):
        if "minimum" in schema and v < schema["minimum"]:
            return f"{path}: at least {schema['minimum']}"
        if "maximum" in schema and v > schema["maximum"]:
            return f"{path}: at most {schema['maximum']}"
    return None


def check_input(schema: dict, v, path: str = "input") -> Optional[str]:
    """Why v does not fit the schema (the subset TOOLS use), or None."""
    t = schema.get("type")
    if t == OBJECT:
        return _check_object(schema, v, path)
    if t == ARRAY:
        return _check_array(schema, v, path) or _check_bounds(schema, v, path)
    return _check_scalar(schema, v, path) or _check_bounds(schema, v, path)


# -- the blocks of a message for the model ------------------------------------------------------------
def text_block(text: str, **more) -> dict:
    """A block of text, with what else it carries (the mark of a cache breakpoint)."""
    return {"type": "text", "text": text, **more}


def tool_result(tool_use_id: str, content) -> dict:
    """What a tool gave, for the call it answers."""
    return {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}


def not_run(tool_use_id: str, why: str) -> dict:
    """The answer to a call whose tool did not run: an error, with why."""
    return {"type": "tool_result", "tool_use_id": tool_use_id, "is_error": True, "content": why}
