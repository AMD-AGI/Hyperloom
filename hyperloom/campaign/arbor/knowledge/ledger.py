# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Knowledge ledger — typed, provenance-carrying environment facts.

``knowledge/*.md`` is human-owned and read-only to the agent. The ledger is the
agent-owned counterpart: append-only JSONL the agent writes when an iteration
establishes something durable about the environment.

Four record types:

``FACT``
    Measured and reproducible. Carries an instrument and a config fingerprint,
    so it can go stale when the environment moves out from under it.
``ASSUMPTION``
    Believed but unverified. Must carry a ``falsifier`` — the cheapest
    experiment that would prove it wrong.
``UNKNOWN``
    A named gap that blocks a decision. Also carries a falsifier.
``DEAD_END``
    Tried, did not work. Carries ``revisit_if`` so a later iteration knows the
    condition under which it is worth re-opening.

A record is superseded by a later record with the same ``id``. Nothing is ever
deleted — the file is the audit trail; ``current()`` is the view.

A ``FACT`` or ``DEAD_END`` that shows an earlier KEEP's change invalid names that
KEEP's iteration in ``retracts``; the harness then takes the change back
(arbor/records/retraction.py). A record without one is written without the key.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

#: A finding's status until it is closed.
_OPEN = "open"

RECORD_TYPES = ("FACT", "ASSUMPTION", "UNKNOWN", "DEAD_END")

# An open ASSUMPTION/UNKNOWN is worth probing; a FACT/DEAD_END is settled.
PROBEABLE_TYPES = ("ASSUMPTION", "UNKNOWN")

LEDGER_FILENAME = "ledger.jsonl"

# Used when a record declares no cost estimate. A server run takes tens of minutes and
# an eval run a few, so this sits between them: an unestimated probe is assumed
# non-trivial but not a server booking.
DEFAULT_COST_MIN = 15.0


@dataclass
class Finding:
    """One ledger record. ``id`` is the identity — later records supersede."""

    id: str
    type: str
    claim: str
    evidence: str = ""
    instrument: str = ""
    falsifier: str = ""
    revisit_if: str = ""
    status: str = _OPEN              # open | closed
    gates: list[str] = field(default_factory=list)
    config_keys: list[str] = field(default_factory=list)
    config_fingerprint: str = ""
    cost_est_min: float | None = None
    amdahl_share: float | None = None
    iteration: int = 0
    ts: float = field(default_factory=time.time)
    # The image and operating point it was measured at (arbor/measure/scope.py),
    # stamped by the harness on DEAD_END and FACT records.
    scope: dict | None = None
    # The iteration of an earlier KEEP this FACT or DEAD_END shows invalid, which the
    # harness then reverts (arbor/records/retraction.py); None for every other record.
    retracts: int | None = None

    def __post_init__(self) -> None:
        self.type = str(self.type or "").upper()
        self.status = str(self.status or _OPEN).lower()
        # The agent writes records by hand, and a field of the wrong type must not reach the arithmetic that ranks
        # them: an `amdahl_share` written as a sentence made every later iteration fail in probe_value
        # A number that does not parse is unknown, as if it were left out.
        self.cost_est_min = _number(self.cost_est_min)
        self.amdahl_share = _number(self.amdahl_share)
        self.gates = _strings(self.gates)
        self.config_keys = _strings(self.config_keys)
        try:
            self.iteration = int(self.iteration or 0)
        except (TypeError, ValueError):
            self.iteration = 0

    @property
    def valid(self) -> bool:
        return bool(self.id) and self.type in RECORD_TYPES and bool(self.claim)

    def is_stale(self, current_fingerprints: dict[str, str]) -> bool:
        """True when the config this was measured under has since changed.

        A record with no ``config_keys`` makes no environmental claim and never
        goes stale — that is the right default for DEAD_END and for facts about
        upstream code rather than about this machine.
        """
        if not self.config_keys or not self.config_fingerprint:
            return False
        expected = current_fingerprints.get(self.id)
        if expected is None:
            return False
        return expected != self.config_fingerprint


def _number(value: Any) -> float | None:
    """``value`` as a float: a number, or a string holding only one ("0.93", or "93%" as 0.93); else None."""
    if isinstance(value, bool) or value is None:
        return None
    number = None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text, scale = value.strip(), 1.0
        if text.endswith("%"):
            text, scale = text[:-1].strip(), 0.01
        try:
            number = float(text) * scale
        except ValueError:
            return None
    return number if number is not None and math.isfinite(number) else None


def _strings(value: Any) -> list[str]:
    """``value`` as a list of strings: one string is a list of one; anything else that is not a list is empty."""
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if v is not None]
    return []


def fingerprint(config: dict[str, Any], keys: list[str]) -> str:
    """Stable short hash of the subset of ``config`` named by ``keys``.

    Missing keys are recorded as null rather than skipped, so a key appearing or
    disappearing changes the fingerprint — that is a real environment change.
    """
    if not keys:
        return ""
    subset = {k: config.get(k) for k in sorted(keys)}
    blob = json.dumps(subset, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def ledger_path(session_root: str | Path) -> Path:
    return Path(session_root) / LEDGER_FILENAME


def load(path: str | Path) -> list[Finding]:
    """Read every record, oldest first. Malformed lines are skipped, not raised.

    The ledger is written by an agent mid-campaign; one bad line must not be
    able to take down the loop that is trying to read it.
    """
    p = Path(path)
    if not p.exists():
        return []
    out: list[Finding] = []
    known = set(Finding.__dataclass_fields__)
    # A byte that is not UTF-8 (a write cut inside a character) damages its line, not the file. Replaced, a cut line
    # is not JSON and is skipped below like any other; a record with one bad byte in its text is still read. The
    # collectors read the ledger the same way (arbor/collect/knowledge.py).
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            raw = json.loads(line)
        except (ValueError, TypeError):
            continue
        if not isinstance(raw, dict):
            continue
        try:
            f = Finding(**{k: v for k, v in raw.items() if k in known})
        except TypeError:
            continue
        if f.valid:
            out.append(f)
    return out


def append(path: str | Path, finding: Finding) -> None:
    """Add one record as a line of its own. A file whose last line is not ended (a write cut by a crash, or a record
    the agent wrote without its newline) gets the newline first: else this record would join that line, and ``load``
    would skip both."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = asdict(finding)
    if doc.get("retracts") is None:
        doc.pop("retracts", None)      # every record but a retraction reads as before
    ended = _ends_a_line(p)
    with p.open("a") as fh:
        fh.write(("" if ended else "\n") + json.dumps(doc, default=str) + "\n")


def _ends_a_line(p: Path) -> bool:
    """Whether the file is missing or empty, or its last byte ends a line."""
    try:
        with p.open("rb") as fh:
            fh.seek(0, 2)
            if fh.tell() == 0:
                return True
            fh.seek(-1, 2)
            return fh.read(1) == b"\n"
    except OSError:
        return True


def current(findings: list[Finding]) -> list[Finding]:
    """Collapse to one record per id — the last one written wins."""
    by_id: dict[str, Finding] = {}
    for f in findings:
        by_id[f.id] = f
    return list(by_id.values())


def stale_fingerprints(findings: list[Finding], config: dict[str, Any]) -> dict[str, str]:
    """Recompute each finding's fingerprint against the live config."""
    return {f.id: fingerprint(config, f.config_keys) for f in findings if f.config_keys}


def probe_value(f: Finding, gate_counts: dict[str, int]) -> float:
    """Rank open uncertainties: (downstream work unblocked x share) / cost.

    ``gate_counts`` maps a finding id to the number of other findings that list
    it in their ``gates``. The Amdahl share defaults to a neutral 1.0 so that a
    finding nobody has profiled yet is not silently ranked to the bottom — an
    unprofiled component is exactly the kind of thing worth a cheap probe.
    """
    if f.type not in PROBEABLE_TYPES or f.status != _OPEN:
        return 0.0
    blocked = 1 + gate_counts.get(f.id, 0)
    share = f.amdahl_share if f.amdahl_share is not None else 1.0
    cost = f.cost_est_min if f.cost_est_min else DEFAULT_COST_MIN
    return (blocked * share) / max(cost, 1.0)


def gate_counts(findings: list[Finding]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for f in findings:
        for g in f.gates:
            counts[g] = counts.get(g, 0) + 1
    return counts


def open_probes(findings: list[Finding]) -> list[Finding]:
    """Open ASSUMPTION/UNKNOWN records, most valuable probe first."""
    counts = gate_counts(findings)
    probeable = [f for f in findings if probe_value(f, counts) > 0]
    return sorted(probeable, key=lambda f: probe_value(f, counts), reverse=True)


def image_changed(f: Finding, scope: dict | None) -> bool:
    """True when ``f`` was recorded on an image other than the current one.

    Both images must be known: a record or an iteration without one says
    nothing about whether it moved.
    """
    then = f.scope.get("image") if isinstance(f.scope, dict) else None
    now = (scope or {}).get("image")
    return bool(then and now and then != now)


def regime_mark(f: Finding, op_knobs) -> str:
    """`[REGIME: C32 only]` on a dead end that names an operating-point knob.

    Most big settings are policies that flip sign with concurrency or length
    (serving-playbook amd-knobs.md §0 rule 7): a kill at one point is a row of
    a table, not a verdict on the knob.
    """
    from arbor.measure.knobs import named_in
    keys = f.config_keys if isinstance(f.config_keys, list) else []
    if not named_in(f"{f.claim} {' '.join(map(str, keys))}", op_knobs):
        return ""
    conc = f.scope.get("concurrency") if isinstance(f.scope, dict) else None
    return f" **[REGIME: C{conc} only]**" if conc is not None else " **[REGIME: one operating point only]**"


def _probe_lines(probes: list[Finding], counts: dict, max_records: int) -> list[str]:
    """The view's section of open probes, the first ``max_records`` in the order given; nothing when there is none."""
    if not probes:
        return []
    lines = ["### Open uncertainties — ranked by (blocked x share) / cost\n",
             "Resolving one of these is a valid PROBE iteration.\n"]
    for f in probes[:max_records]:
        v = probe_value(f, counts)
        cost = f.cost_est_min or DEFAULT_COST_MIN
        bits = [f"**{f.id}** [{f.type}] {f.claim}"]
        if f.falsifier:
            bits.append(f"falsifier: {f.falsifier}")
        bits.append(f"~{cost:.0f} min")
        if counts.get(f.id):
            bits.append(f"blocks {counts[f.id]}")
        lines.append(f"- (v={v:.3f}) " + " — ".join(bits))
    lines.append("")
    return lines


def _fact_lines(facts: list[Finding], fps: dict, max_records: int) -> list[str]:
    """The view's section of facts, a stale one flagged; nothing when there is none."""
    if not facts:
        return []
    lines = ["### Established facts\n"]
    for f in facts[:max_records]:
        mark = " **[STALE — config moved, re-measure before trusting]**" if f.is_stale(fps) else ""
        src = f" _(iter {f.iteration}"
        src += f", {f.instrument}" if f.instrument else ""
        src += f", {f.evidence}" if f.evidence else ""
        src += ")_"
        lines.append(f"- **{f.id}**: {f.claim}{mark}{src}")
    lines.append("")
    return lines


def _dead_lines(dead: list[Finding], scope: dict | None, max_records: int) -> list[str]:
    """The view's section of dead ends, each flagged where its kill may not hold now; nothing when there is none."""
    if not dead:
        return []
    from arbor.measure import knobs
    op_knobs = knobs.op_dependent()
    lines = ["### Dead ends — do not retry without the stated condition\n"]
    for f in dead[:max_records]:
        cond = f" — revisit if: {f.revisit_if}" if f.revisit_if else ""
        mark = " **[STALE: image changed, re-test]**" if image_changed(f, scope) else ""
        mark += regime_mark(f, op_knobs)
        lines.append(f"- **{f.id}**: {f.claim}{mark}{cond}")
    lines.append("")
    return lines


def render(findings: list[Finding], config: dict[str, Any] | None = None,
           max_records: int = 40, scope: dict | None = None) -> str:
    """Markdown view of the ledger for the agent's program.

    Ordered so the agent reads what to do next before what is already settled:
    open probes (ranked), then facts, then dead ends. Stale facts are shown but
    flagged — a stale number is still a lead, it is just not evidence.

    ``scope`` is the current iteration's (arbor/measure/scope.py): a dead end
    recorded on another image is flagged for a re-test, since a kill on one
    image is stale on the next. A dead end that names a knob whose best value
    depends on the operating point (the serving playbook's knobs.json) is
    flagged as holding only where it was measured.
    """
    findings = current(findings)
    if not findings:
        return ""

    fps = stale_fingerprints(findings, config or {})
    counts = gate_counts(findings)

    probes = open_probes(findings)
    facts = [f for f in findings if f.type == "FACT"]
    dead = [f for f in findings if f.type == "DEAD_END"]

    facts.sort(key=lambda f: (f.is_stale(fps), -f.iteration))
    dead.sort(key=lambda f: -f.iteration)

    lines = [f"## Knowledge ledger ({len(findings)} records)\n"]
    lines += _probe_lines(probes, counts, max_records)
    lines += _fact_lines(facts, fps, max_records)
    lines += _dead_lines(dead, scope, max_records)
    return "\n".join(lines).strip()


def parse_agent_blocks(output: str) -> list[Finding]:
    """Extract ``LEDGER: {json}`` lines from agent output.

    One record per line keeps parsing trivial and partial output usable — a
    truncated run still yields every complete record written before the cut.
    """
    out: list[Finding] = []
    known = set(Finding.__dataclass_fields__)
    for line in output.splitlines():
        line = line.strip()
        if not line.upper().startswith("LEDGER:"):
            continue
        payload = line.split(":", 1)[1].strip()
        try:
            raw = json.loads(payload)
        except (ValueError, TypeError):
            continue
        if not isinstance(raw, dict):
            continue
        try:
            f = Finding(**{k: v for k, v in raw.items() if k in known})
        except TypeError:
            continue
        if f.valid:
            out.append(f)
    return out
