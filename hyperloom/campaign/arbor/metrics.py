# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Metrics: what Arbor measures about a run, in one file and by one standard.

A session's numbers were in a dozen places, each in its own shape, and some were nowhere: what an agent's turn
spent was read back out of transcripts, when anyone did. From ``arbor.host`` @since(metrics-file) a session has
``<session>/metrics.jsonl``: one JSON object a line (``arbor.metric/1``), appended by whatever part of Arbor learns
a number, under the lock rule the journal has. Arbor writes the file and talks to no collector: whatever uploads or
plots it reads the file, when it likes.

- **The registry** (``REGISTRY``): every metric is declared here once, with its name, kind, unit, the labels it may
  carry, what it means, where it comes from, and the contract version that first wrote it (``since``). ``emit``
  refuses a name the registry lacks. The reference page (``docs/metrics.md``) is generated from it.
- **Two kinds.** A ``scalar`` is a fact of the run that holds or changes rarely (a version, a model's context
  window): it is written when it is learned and again when it changes, and the last record wins. A ``series`` is a
  value per event (a turn's tokens).
- **Names** are ``<area>.<thing>[.<part>]``, lower case, a numeric metric's unit as its last word (``_tokens``,
  ``_s``, ``_bytes``, ``_count``, ``_pct``). A ``text`` metric names something (a version, a model) and has no suffix.
- **Labels** are a closed set (``LABELS``), so a reader groups without guessing.
- **Published names never change.** A name once published keeps its meaning, its kind and its unit, and is never
  removed or reused: a metric that changes is a new name. ``metrics_published.json`` is the list, and a test holds
  the registry to it. Names are added without a contract version; a reader passes over a name it does not know. A
  new kind or unit is a version, since a reader's code branches on those.
- **What Arbor writes into a record:** a registered ``text`` value and the closed labels, each a short name. Its
  own code writes no prompt, no path, no environment value and no cost in money (tokens only). This is a rule for
  whoever registers a metric, held by review: the file takes any short string as a label.
- **Emitting never fails a run:** a write that fails is counted, and said once on the command's own output. A
  session whose storage is full then has no metrics, and nothing in the session says so: the command's log does.
- **The lock is the journal's** (arbor/lifecycle/__init__.py), and like the journal's it has no timeout: a reader that
  holds a lock on the file holds a turn's end as it would hold a journal entry.

``python3 -m arbor metrics --session D [--name N] [--json]`` reads a session's file; ``--names`` prints the registry
of the Arbor that is asked, so a reader learns which names it writes.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from arbor import rawline

#: Decimal places a record's time and a summary's sum are rounded to.
_DECIMALS = 3
#: Two labels of a metric, as a record writes them.
_ITERATION_LABEL = "iteration"
_ROUND_LABEL = "round"
#: A metric's units, as the registry and a record write them.
_TEXT = "text"
_TOKENS = "tokens"
_COUNT = "count"
_PCT = "pct"
_OWN = "own"
#: The contract's change a metric came with.
_SINCE_FILE = "@since(metrics-file)"
_SINCE_CAMPAIGN = "@since(metrics-campaign)"
_UTF8 = "utf-8"
#: argparse's action for a flag.
_STORE_TRUE = "store_true"

SCHEMA = "arbor.metric/1"
FILE = "metrics.jsonl"
PUBLISHED_FILE = Path(__file__).with_name("metrics_published.json")
DOC_FILE = Path(__file__).resolve().parent.parent / "docs" / "metrics.md"

SCALAR, SERIES = "scalar", "series"
KINDS: tuple[str, ...] = (SCALAR, SERIES)
#: A metric's unit: what its value is. ``text`` names something; ``own`` is the workload's own unit, which the
#: record's ``unit`` then says (``tok/s``).
UNITS: dict[str, str] = {
    "tokens": "a count of model tokens",
    "s": "seconds",
    "bytes": "bytes",
    "count": "a count of things",
    "pct": "a percentage: a share (0 to 100), or a relative change, which can be negative or above 100; the "
    "metric's meaning says which",
    "text": "a name: a version, a model. The value is a string",
    "own": "the workload's own unit, which the record's `unit` says",
}
#: The suffix a numeric metric's name ends with, by its unit. ``text`` and ``own`` have none.
SUFFIX: dict[str, str] = {"tokens": "_tokens", "s": "_s", "bytes": "_bytes", "count": "_count", "pct": "_pct"}
AREAS: dict[str, str] = {
    "agent": "what an agent's turn is and spends",
    "campaign": "what the campaign decided and gained",
    "map": "the directions: open, closed, by area",
    "env": "what the run runs on, and uses of it",
    "time": "where a run's time goes",
}
#: The labels a record may carry, and what each is. A metric names the ones it takes.
LABELS: dict[str, str] = {
    "iteration": "the iteration the value belongs to; absent for a turn outside one",
    "role": "whose turn or step it is: the turn's label (`agent`, `critic`, a chapter's skill, a trigger's)",
    "phase": "the phase of an iteration: the agent's turn, the server's start, the bench, the checks, the critic",
    "chapter": "the lifecycle's chapter or run skill the value belongs to (`map.discover`, `round_end`, `iterate`)",
    "stage": "a kernel lane's stage, S1 to S5",
    "source": "a knowledge package's id",
    "direction": "the map's direction",
    "area": "the direction's area",
    "gpu": "a card's id",
    "model": "the model, as the agent's CLI names it",
    "round": "the map's round",
    "order": "a dealt work order's id: the value was booked in that worker's own session, not the campaign's",
}
#: The record's keys.
RECORD: dict[str, str] = {
    "schema": f"`{SCHEMA}`",
    "at": "when it was written, ISO 8601 UTC",
    "epoch": "the same, in seconds since the epoch, with its fraction",
    "name": "the metric's name: one of the registry's (`python3 -m arbor metrics --names`); a reader passes over a "
    "name it does not know",
    "kind": "`scalar` (the last record of a name and its labels wins) or `series` (a value per event)",
    "value": "a number; a string for a `text` metric",
    "unit": "one of the units (`tokens`, `s`, `bytes`, `count`, `pct`, `text`), or, for an `own` metric, the "
    "workload's unit itself",
    "labels": "`{label: value}` from the closed set the registry names for the metric; `{}` when it has none",
}
#: The rule a reader can rely on, as the contract states it.
RULE = (
    "a published name keeps its meaning, kind and unit, and is never removed or reused: a metric that changes "
    "is a new name. Names are added without a contract version, so a reader passes over a name it does not "
    "know. A new kind or unit is a contract version"
)


@dataclass(frozen=True)
class Metric:
    name: str
    kind: str
    unit: str
    labels: tuple[str, ...]
    meaning: str
    source: str
    since: str


_TURN = (_ITERATION_LABEL, "role", "model")
_ROW = (_ITERATION_LABEL, "order", "chapter")
_ROW_FROM = "the session's saved rows, after they are booked (arbor/records/row_metrics.py)"
_STATE_FROM = "the campaign's saved state (arbor/records/row_metrics.py); the campaign's session only, not a worker's"
_TURN_FROM = "the agent's CLI, as its SDK reports the turn (arbor/policy/claude_loop/)"
#: Every metric Arbor writes. ``since`` is the ``arbor.host`` version that first wrote it.
REGISTRY: dict[str, Metric] = {
    m.name: m
    for m in (
        Metric(
            name="agent.sdk.version",
            kind=SCALAR,
            unit=_TEXT,
            labels=(),
            meaning="the agent SDK's version",
            source="the installed package",
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.cli.version",
            kind=SCALAR,
            unit=_TEXT,
            labels=(),
            meaning="the agent CLI's version",
            source="the turn's first message",
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.model",
            kind=SCALAR,
            unit=_TEXT,
            labels=("role",),
            meaning="the model a role's turns ran on, as the CLI names it",
            source="each assistant message",
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.context.window_tokens",
            kind=SCALAR,
            unit=_TOKENS,
            labels=("model",),
            meaning="the model's context window",
            source="the turn's result",
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.turn.input_tokens",
            kind=SERIES,
            unit=_TOKENS,
            labels=_TURN,
            meaning="input tokens a turn sent that were neither read from nor written to the cache, summed over its calls and "
            "its starts, a sub-agent's included. A start that ended without a result, on an SDK whose messages carry no "
            "usage, counts none: a zero there is not a free turn. The four token counts are what a start's last result "
            "says: what a sub-agent run in the background spends after it is not in them, so a turn with "
            "such sub-agents can read a little under its transcripts",
            source=_TURN_FROM,
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.turn.output_tokens",
            kind=SERIES,
            unit=_TOKENS,
            labels=_TURN,
            meaning="output tokens a turn received, summed the same way",
            source=_TURN_FROM,
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.turn.cache_read_tokens",
            kind=SERIES,
            unit=_TOKENS,
            labels=_TURN,
            meaning="input tokens a turn read from the cache",
            source=_TURN_FROM,
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.turn.cache_creation_tokens",
            kind=SERIES,
            unit=_TOKENS,
            labels=_TURN,
            meaning="input tokens a turn wrote to the cache",
            source=_TURN_FROM,
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.turn.calls_count",
            kind=SERIES,
            unit=_COUNT,
            labels=_TURN,
            meaning="the model calls of a turn that its stream showed: its assistant messages, each counted once by its id, "
            "a sub-agent's included where the SDK shows them. A message without an id is counted as a call of its own. "
            "It can be under the calls made: an SDK does not show every call of a sub-agent run in the background, "
            "while the tokens, which come from the result, hold them",
            source=_TURN_FROM,
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.turn.starts_count",
            kind=SERIES,
            unit=_COUNT,
            labels=_TURN,
            meaning="how many times the turn was started: more than one when a start could not reach its model and the turn was "
            "started again",
            source="the loop",
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.turn.wall_s",
            kind=SERIES,
            unit="s",
            labels=_TURN,
            meaning="a turn's seconds, from its first start to its end, with the waits between starts for a model out of "
            "reach inside it. An iteration's row adds those waits up as `model_wait_s`: the two are not added",
            source="the loop's clock",
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.turn.api_s",
            kind=SERIES,
            unit="s",
            labels=_TURN,
            meaning="the seconds a turn's model calls took, as the CLI counts them, "
            "summed over its starts. Calls that overlap are each counted, so it can be more than `wall_s`",
            source="the turn's result",
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.context.peak_tokens",
            kind=SERIES,
            unit=_TOKENS,
            labels=_TURN,
            meaning="the largest context a turn's own calls sent: one call's input, read from the cache or not. A sub-agent's "
            "context is another's and is not counted",
            source=_TURN_FROM,
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.context.final_tokens",
            kind=SERIES,
            unit=_TOKENS,
            labels=_TURN,
            meaning="the context of a turn's last own call",
            source=_TURN_FROM,
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.context.peak_pct",
            kind=SERIES,
            unit=_PCT,
            labels=_TURN,
            meaning="the peak as a share of the model's context window; absent when the CLI did not say the window",
            source=_TURN_FROM,
            since=_SINCE_FILE,
        ),
        Metric(
            name="agent.context.compactions_count",
            kind=SERIES,
            unit=_COUNT,
            labels=_TURN,
            meaning="how many times a turn's context was compacted",
            source="the CLI's compaction messages",
            since=_SINCE_FILE,
        ),
        Metric(
            name="campaign.verdict",
            kind=SERIES,
            unit=_TEXT,
            labels=_ROW,
            meaning="an iteration's verdict: KEEP, REVERT, PROBE or NOT_MEASURED. With `order`, the iteration is a dealt "
            "worker's, booked in its own session: its KEEP is the integration's to confirm in the campaign's. A "
            "retraction is written as a KEEP too: `campaign.cause` says `retraction` for it",
            source=_ROW_FROM,
            since=_SINCE_CAMPAIGN,
        ),
        Metric(
            name="campaign.cause",
            kind=SERIES,
            unit=_TEXT,
            labels=_ROW,
            meaning="why the iteration ended as it did, in the outcome's own word. "
            "A retraction is booked as a KEEP that claims no reading (a kept change taken back): its cause here is "
            "`retraction`, so a reader that counts the KEEPs that stand takes two off for each",
            source=_ROW_FROM,
            since=_SINCE_CAMPAIGN,
        ),
        Metric(
            name="campaign.by",
            kind=SERIES,
            unit=_TEXT,
            labels=_ROW,
            meaning="whose doing the outcome was, in the outcome's own word",
            source=_ROW_FROM,
            since=_SINCE_CAMPAIGN,
        ),
        Metric(
            name="campaign.metric",
            kind=SERIES,
            unit=_OWN,
            labels=_ROW,
            meaning="the gate's reading of a KEEP, a REVERT or a PROBE that served, as booked, on the node that measured it",
            source=_ROW_FROM,
            since=_SINCE_CAMPAIGN,
        ),
        Metric(
            name="campaign.gain_baseline_pct",
            kind=SERIES,
            unit=_PCT,
            labels=_ROW,
            meaning="a relative change: that reading against the session's baseline in force when it was booked, on the "
            "baseline's scale, "
            "positive when better (a `min` objective turns the sign); absent while the session has no baseline. With "
            "`order`, the baseline is the worker's session's: its round's base",
            source=_ROW_FROM,
            since=_SINCE_CAMPAIGN,
        ),
        Metric(
            name="time.iteration.wall_s",
            kind=SERIES,
            unit="s",
            labels=_ROW,
            meaning="an iteration's seconds, from its start to its verdict",
            source=_ROW_FROM,
            since=_SINCE_CAMPAIGN,
        ),
        Metric(
            name="campaign.objective",
            kind=SCALAR,
            unit=_TEXT,
            labels=(),
            meaning="the metric the campaign optimizes, by its name",
            source=_STATE_FROM,
            since=_SINCE_CAMPAIGN,
        ),
        Metric(
            name="campaign.baseline",
            kind=SCALAR,
            unit=_OWN,
            labels=(),
            meaning="the campaign's baseline. It is written again when it changes: a "
            "confirmed round end makes its base tree's reading the baseline",
            source=_STATE_FROM,
            since=_SINCE_CAMPAIGN,
        ),
        Metric(
            name="campaign.best",
            kind=SCALAR,
            unit=_OWN,
            labels=(),
            meaning="the bar now: the best reading kept, on the node that holds it",
            source=_STATE_FROM,
            since=_SINCE_CAMPAIGN,
        ),
        Metric(
            name="campaign.compounded_gain_pct",
            kind=SERIES,
            unit=_PCT,
            labels=(_ITERATION_LABEL,),
            meaning="a relative change: the bar against the baseline, on the baseline's scale, written each time the bar "
            "moves; `iteration` is "
            "the session's then",
            source=_STATE_FROM,
            since=_SINCE_CAMPAIGN,
        ),
        Metric(
            name="map.directions.open_count",
            kind=SERIES,
            unit=_COUNT,
            labels=(_ROUND_LABEL,),
            meaning="the campaign's map: directions open. The "
            "map's counts are written with a row, when they have changed since the row before: a map that changes "
            "between two rows (a round that begins after its map's row) is said at the next row, an iteration later",
            source=_STATE_FROM,
            since=_SINCE_CAMPAIGN,
        ),
        Metric(
            name="map.directions.pending_count",
            kind=SERIES,
            unit=_COUNT,
            labels=(_ROUND_LABEL,),
            meaning="directions of a map that is written and waits to start",
            source=_STATE_FROM,
            since=_SINCE_CAMPAIGN,
        ),
        Metric(
            name="map.directions.closed_count",
            kind=SERIES,
            unit=_COUNT,
            labels=(_ROUND_LABEL,),
            meaning="directions closed. A map with none open, none waiting and some closed is exhausted",
            source=_STATE_FROM,
            since=_SINCE_CAMPAIGN,
        ),
    )
}

_FAILED = {"count": 0, "said": False}


def problems(name: str, value, labels: dict | None) -> list[str]:
    """Why a record cannot be written as given; [] when it can."""
    metric = REGISTRY.get(name)
    if metric is None:
        return [f"{name!r} is not a registered metric (arbor/metrics.py REGISTRY)"]
    found = []
    if metric.unit == _TEXT:
        if not isinstance(value, str) or not value or len(value) > 200:
            found.append(f"{name}: a text metric's value is a string of 1 to 200 characters")
    elif (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (isinstance(value, float) and not math.isfinite(value))
    ):
        found.append(f"{name}: the value is a finite number")
    for key, val in (labels or {}).items():
        if key not in metric.labels:
            found.append(f"{name}: {key!r} is not one of its labels ({', '.join(metric.labels) or 'none'})")
        elif isinstance(val, bool) or not isinstance(val, (str, int)) or (isinstance(val, str) and len(val) > 200):
            found.append(f"{name}: label {key!r} is a short string or an integer")
    return found


def record(name: str, value, labels: dict | None = None, unit: str | None = None, now: float | None = None) -> dict:
    """One record, as it is written. ``unit`` is said only for an ``own`` metric: the workload's unit."""
    metric = REGISTRY[name]
    epoch = time.time() if now is None else now
    clean = {k: v for k, v in (labels or {}).items() if v is not None}
    return {
        "schema": SCHEMA,
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch)),
        "epoch": round(epoch, _DECIMALS),
        "name": name,
        "kind": metric.kind,
        "value": value,
        "unit": (unit or _OWN) if metric.unit == _OWN else metric.unit,
        "labels": clean,
    }


@contextlib.contextmanager
def _locked(fh):
    """The journal's lock on the open file ``fh``, held for the block; no lock where the host has none."""
    from arbor import lifecycle

    locked = lifecycle._lock(fh.fileno())
    try:
        yield
    finally:
        if locked:
            lifecycle._unlock(fh.fileno())


def emit_many(session_dir, rows: list[tuple]) -> int:
    """Append one record for each ``(name, value, labels)`` or ``(name, value, labels, unit)`` to the session's
    file, under one lock; how many were written. A label whose value is None is left out. Never raises: a row that
    is not a registered metric's, and a write that fails, are counted and said once in the process's life."""
    lines, bad = [], []
    for row in rows:
        name, value, labels = row[0], row[1], (row[2] if len(row) > 2 else None)
        labels = {k: v for k, v in (labels or {}).items() if v is not None}
        found = problems(name, value, labels)
        if found:
            bad += found
            continue
        lines.append(json.dumps(record(name, value, labels, row[3] if len(row) > 3 else None)) + "\n")
    written = 0
    if lines and session_dir:
        try:
            with (Path(session_dir) / FILE).open("a", encoding=_UTF8) as fh, _locked(fh):
                fh.write("".join(lines))
                fh.flush()
                written = len(lines)
        except OSError as exc:
            bad.append(f"{FILE} could not be written: {exc}")
    if bad:
        _FAILED["count"] += len(bad)
        if not _FAILED["said"]:
            _FAILED["said"] = True
            try:
                print(
                    f"[arbor] metrics: {bad[0]}"
                    + (f" (and {len(bad) - 1} more)" if len(bad) > 1 else "")
                    + "; a metric that cannot be written never fails a run, and this is said once",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001 - an output that is gone does not make this raise either
                # A metric is written on a run's last step too: one unbuffered line and no logger (arbor/rawline.py).
                rawline.write(
                    "a metric that was not written could not be said either", prefix="metrics: ", exc_info=exc, err=True
                )
    return written


def emit(session_dir, name: str, value, **labels) -> bool:
    """Append one record; whether it was written. Never raises."""
    return emit_many(session_dir, [(name, value, labels)]) == 1


def failed() -> int:
    """How many records this process could not write."""
    return _FAILED["count"]


def read(session_dir, name: str | None = None) -> list[dict]:
    """The session's records, in the order written; a line that is not a record is passed over."""
    out = []
    try:
        lines = (Path(session_dir) / FILE).read_text(encoding=_UTF8, errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            doc = json.loads(line)
        except ValueError:
            continue
        if isinstance(doc, dict) and doc.get("schema") == SCHEMA and (name is None or doc.get("name") == name):
            out.append(doc)
    return out


def summary(records: list[dict]) -> list[dict]:
    """One line a name: a scalar's last value for each of its label sets; a series' count, sum, least and most."""
    by_name: dict[str, list[dict]] = {}
    for rec in records:
        by_name.setdefault(str(rec.get("name")), []).append(rec)
    out = []
    for name in sorted(by_name):
        recs = by_name[name]
        kind, unit = recs[-1].get("kind"), recs[-1].get("unit")
        if kind == SCALAR:
            last: dict[str, dict] = {}
            for rec in recs:
                last[json.dumps(rec.get("labels") or {}, sort_keys=True)] = rec
            out.append(
                {
                    "name": name,
                    "kind": kind,
                    "unit": unit,
                    "values": [
                        {"labels": r.get("labels") or {}, "value": r.get("value"), "at": r.get("at")}
                        for r in last.values()
                    ],
                }
            )
            continue
        values = [r["value"] for r in recs if isinstance(r.get("value"), (int, float))]
        out.append(
            {
                "name": name,
                "kind": kind,
                "unit": unit,
                "count": len(recs),
                "sum": round(sum(values), _DECIMALS) if values else None,
                "min": min(values) if values else None,
                "max": max(values) if values else None,
                "last": recs[-1].get("value"),
                "last_at": recs[-1].get("at"),
            }
        )
    return out


def names() -> list[dict]:
    """The registry, for a reader: each metric this Arbor writes."""
    return [
        {
            "name": m.name,
            "kind": m.kind,
            "unit": m.unit,
            "labels": list(m.labels),
            "since": m.since,
            "meaning": m.meaning,
            "source": m.source,
        }
        for m in sorted(REGISTRY.values(), key=lambda m: m.name)
    ]


def published() -> list[dict]:
    """The names once published (``metrics_published.json``): ``{name, kind, unit, labels, since}``."""
    return json.loads(PUBLISHED_FILE.read_text(encoding=_UTF8))["metrics"]


def unpublished_changes() -> list[str]:
    """Where the registry and the published list disagree: a published name gone or changed, and a registered name
    not yet published. [] when they agree (a test holds it)."""
    found = []
    listed = {p["name"]: p for p in published()}
    for name, p in listed.items():
        metric = REGISTRY.get(name)
        if metric is None:
            found.append(
                f"{name} was published (since {p['since']}) and is gone from the registry: a published "
                f"name is never removed"
            )
        elif (metric.kind, metric.unit, metric.since, list(metric.labels)) != (
            p["kind"],
            p["unit"],
            p["since"],
            list(p.get("labels") or []),
        ):
            found.append(
                f"{name} was published as {p['kind']}, {p['unit']}, since {p['since']}, with the labels "
                f"{p.get('labels')}, and the registry says {metric.kind}, {metric.unit}, since "
                f"{metric.since}, {list(metric.labels)}: a metric that changes is a new name"
            )
    for name in REGISTRY:
        if name not in listed:
            found.append(
                f"{name} is registered and not in {PUBLISHED_FILE.name}: add it there, with its kind, unit, "
                f"labels and since"
            )
    return found


def name_problems() -> list[str]:
    """Where a registered metric breaks the standard's own rules for names, kinds, units and labels."""
    found = []
    for m in REGISTRY.values():
        parts = m.name.split(".")
        if len(parts) < 2 or parts[0] not in AREAS or m.name != m.name.lower():
            found.append(f"{m.name}: a name is <area>.<thing>[.<part>], lower case, its area one of {', '.join(AREAS)}")
        if m.kind not in KINDS or m.unit not in UNITS:
            found.append(f"{m.name}: its kind is one of {KINDS} and its unit one of {tuple(UNITS)}")
        suffix = SUFFIX.get(m.unit)
        if suffix and not m.name.endswith(suffix):
            found.append(f"{m.name}: a {m.unit} metric's name ends with {suffix}")
        if not suffix and m.name.endswith(tuple(SUFFIX.values())):
            found.append(f"{m.name}: a {m.unit} metric's name does not end with a unit's suffix")
        found += [
            f"{m.name}: {label!r} is not a label ({', '.join(LABELS)})" for label in m.labels if label not in LABELS
        ]
    return found


def markdown() -> str:
    """``docs/metrics.md``: the standard and the registry, for people."""
    out = [
        "# Metrics",
        "",
        "<!-- generated by `python3 -m arbor metrics --write` from arbor/metrics.py: do not edit -->",
        "",
        f"A session's numbers are in one file, `<session>/{FILE}`: one JSON object a line (`{SCHEMA}`), "
        "appended as Arbor learns each number. Arbor writes the file and talks to no collector; whatever uploads "
        "or plots it reads the file.",
        "",
        "```bash",
        "python3 -m arbor metrics --session <session>            # one line a metric",
        "python3 -m arbor metrics --session <session> --json     # the records",
        "python3 -m arbor metrics --names                        # the names this Arbor writes",
        "```",
        "",
        "## A record",
        "",
        "| Key | Says |",
        "| --- | --- |",
    ]
    out += [f"| `{key}` | {says} |" for key, says in RECORD.items()]
    out += [
        "",
        "## The rules",
        "",
        f"- **Published names never change:** {RULE}.",
        (
            "- **Two kinds:** a `scalar` is a fact that holds or changes rarely, written when it is learned and "
            "again when it changes, and its last record wins. A `series` is a value per event."
        ),
        "- **Names:** `<area>.<thing>[.<part>]`, lower case, a numeric metric's unit as its last word. The "
        "areas: " + "; ".join(f"`{a}`, {says}" for a, says in AREAS.items()) + ".",
        "- **Units:** " + "; ".join(f"`{u}`, {says}" for u, says in UNITS.items()) + ".",
        "- **Labels,** a closed set: " + "; ".join(f"`{k}`, {says}" for k, says in LABELS.items()) + ".",
        (
            "- **What Arbor writes into a record:** registered names and short labels. Its own code writes no "
            "prompt, no path, no environment value and no cost in money."
        ),
        (
            "- **Emitting never fails a run:** a record that cannot be written is counted and said once, on the "
            "command's own output."
        ),
        (
            "- **Not in the file:** a model call made outside a turn's own agent session (the knowledge reader's, "
            "the evolve policy's orchestrator's)."
        ),
        "",
        "## The metrics",
        "",
        "`since` is the `arbor.host` version that first wrote the metric.",
        "",
        "| Name | Kind | Unit | Labels | Since | What it is | From |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    out += [
        f"| `{m['name']}` | {m['kind']} | {m['unit']} | {', '.join(m['labels']) or '-'} | {m['since']} | "
        f"{m['meaning']} | {m['source']} |"
        for m in names()
    ]
    return "\n".join(out) + "\n"


def write() -> list[Path]:
    """Regenerate ``docs/metrics.md``; the files that changed."""
    text = markdown()
    if DOC_FILE.is_file() and DOC_FILE.read_text(encoding=_UTF8) == text:
        return []
    DOC_FILE.write_text(text, encoding=_UTF8, newline="\n")
    return [DOC_FILE]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python3 -m arbor metrics",
        description="A session's metrics (arbor/metrics.py): it reads, and changes nothing.",
    )
    p.add_argument("--session", help="the session directory")
    p.add_argument("--name", help="only this metric")
    p.add_argument("--json", action=_STORE_TRUE, help=f"the records, as JSON ({SCHEMA} each)")
    p.add_argument("--names", action=_STORE_TRUE, help="the registry: every metric this Arbor writes")
    p.add_argument("--write", action=_STORE_TRUE, help="regenerate docs/metrics.md from the registry")
    args = p.parse_args(argv)
    if args.write:
        for path in write():
            print(f"wrote {path}")
        return 0
    if args.names:
        rows = names()
        if args.json:
            print(
                json.dumps(
                    {
                        "schema": SCHEMA,
                        "kinds": list(KINDS),
                        "units": dict(UNITS),
                        "labels": dict(LABELS),
                        "metrics": rows,
                    },
                    indent=1,
                )
            )
        else:
            for m in rows:
                print(f"{m['name']:36} {m['kind']:6} {m['unit']:7} since {m['since']:5} {m['meaning']}")
        return 0
    if not args.session:
        p.error("--session is required (or --names, for the registry)")
    records = read(args.session, args.name)
    if args.json:
        print(json.dumps(records, indent=1))
        return 0
    if not records:
        print(f"no metrics in {Path(args.session) / FILE}" + (f" named {args.name}" if args.name else ""))
        return 0
    for row in summary(records):
        if row["kind"] == SCALAR:
            for v in row["values"]:
                labels = ", ".join(f"{k}={val}" for k, val in sorted(v["labels"].items()))
                print(f"{row['name']:36} {v['value']} {row['unit']}" + (f"  [{labels}]" if labels else ""))
        elif row["sum"] is None:  # a series of words (a verdict, a cause): nothing to add up
            print(f"{row['name']:36} n={row['count']} last={row['last']} {row['unit']}")
        else:
            print(
                f"{row['name']:36} n={row['count']} sum={row['sum']} min={row['min']} max={row['max']} "
                f"last={row['last']} {row['unit']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
