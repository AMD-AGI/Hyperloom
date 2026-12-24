# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Directions: the agent's lines as they are read, and the graph of what depends on what.

A part of ``arbor.directions``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json

from arbor.directions.layout import (
    CITE_RE,
    CLOSED,
    ID_RE,
    KINDS,
    LANES,
    MAX_OPS,
    OPEN,
    Parsed,
    STATUSES,
    TIERS,
    _HEAD,
    _INCREMENT,
    _INCREMENT_LANE,
    _JSON_START,
    _KERNEL_PLAN_LANE,
    _PLAN_STATUS,
    _REWRITE,
    _UNRANKED,
    _UPSTREAM_LANE,
)


def _status(raw) -> str | None:
    s = str(raw).strip().lower().replace(" ", "_").replace("-", "_")
    return s if s in STATUSES else None


def unmeasured(d: dict) -> bool:
    """A direction ranked without measured evidence: it ranks below the measured ones (the map's order, a deal to
    workers, a split into shares) until it is ranked again on a profile."""
    return d.get("measured") is False


def _measured(raw) -> bool | None:
    """A direction's ``measured`` as the agent gave it; None when it did not say."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str) and raw.strip().lower() in ("true", "false", "yes", "no"):
        return raw.strip().lower() in ("true", "yes")
    return None


def _entry(raw, listed: bool) -> tuple[dict | None, str | None]:
    """One direction from the agent, validated. ``listed``: an entry of a DIRECTIONS list."""
    if not isinstance(raw, dict):
        return None, "not a JSON object"
    did = str(raw.get("id", "")).strip().strip("`").lower()
    if not ID_RE.match(did):
        return None, f"id {raw.get('id')!r} is not a map ID (m-<component>)"
    e: dict = {"id": did}
    err = _named(raw, e, listed) or _stated(raw, e, listed) or _ranked(raw, e) or _lane_fields(raw, e, did)
    return (None, err) if err else (e, None)


def _named(raw: dict, e: dict, listed: bool) -> str | None:
    """A direction's kind and title, validated into ``e``; an error or None. ``listed``: an entry of a
    DIRECTIONS list, which states both."""
    did = e["id"]
    if listed or raw.get("kind") is not None:
        kind = str(raw.get("kind") or "").strip().lower()
        if kind not in KINDS:
            return f"{did}: kind {raw.get('kind')!r} is not increment or rewrite"
        e["kind"] = kind
    if listed or raw.get("title") is not None:
        title = str(raw.get("title") or "").strip()
        if listed and not title:
            return f"{did}: no title"
        e["title"] = title[:160]
    return None


def _stated(raw: dict, e: dict, listed: bool) -> str | None:
    """A direction's status and its why, validated into ``e``; an error or None. A DIRECTION line that states
    no status adds a direction or ranks one again."""
    did = e["id"]
    if raw.get("status") is not None or listed:
        s = _status(raw.get("status", OPEN))
        if s is None:
            return f"{did}: status {raw.get('status')!r} is not one of {', '.join(STATUSES)}"
        e["status"] = s
    elif not ("kind" in e and e.get("title")) and _measured(raw.get("measured")) is None:
        return (
            f"{did}: a DIRECTION line carries a status (to close or reopen) or a kind and a title (to add); "
            "or `measured` with its ceiling, to rank it again on a profile"
        )
    why = str(raw.get("why") or "").strip()
    if e.get("status") in CLOSED and not why:
        return f"{did}: a closed direction says why (the evidence: iteration, number, ledger id)"
    if e.get("status") == _PLAN_STATUS and e.get("kind") == _INCREMENT:
        return f"{did}: plan closes a rewrite, not an increment"
    if why:
        e["why"] = why[:400]
    return None


def _ranked(raw: dict, e: dict) -> str | None:
    """A direction's rank, ceiling, ``measured`` and tier, validated into ``e``; an error or None."""
    did = e["id"]
    if raw.get("rank") is not None:
        try:
            e["rank"] = int(raw["rank"])
        except (TypeError, ValueError):  # a rank that is no number is no rank
            pass
    if raw.get("ceiling") is not None:
        e["ceiling"] = str(raw["ceiling"]).strip()[:60]
    if _measured(raw.get("measured")) is not None:
        e["measured"] = _measured(raw.get("measured"))
    if raw.get("tier") is not None and str(raw["tier"]).strip():
        tier = str(raw["tier"]).strip().lower()
        if tier not in TIERS:
            return f"{did}: tier {raw['tier']!r} is not one of {', '.join(TIERS)}"
        e["tier"] = tier
    return None


def _lane_fields(raw: dict, e: dict, did: str) -> str | None:
    """The v2 fields, validated into ``e`` as given (no defaults added); an error or None."""
    return (
        _lane_plan(raw, e, did)
        or _depends_on(raw, e, did)
        or _ops(raw, e, did)
        or _nodes(raw, e, did)
        or _upstream(raw, e, did)
        or _reopens(raw, e, did)
        or _cited(raw, e, did)
    )


def _lane_plan(raw: dict, e: dict, did: str) -> str | None:
    """A direction's lane and plan, validated into ``e``; an error or None."""
    if raw.get("lane") is not None:
        lane = str(raw["lane"]).strip().lower()
        if lane not in LANES:
            return f"{did}: lane {raw['lane']!r} is not one of {', '.join(LANES)}"
        e["lane"] = lane
    if raw.get("plan") is not None and str(raw["plan"]).strip():
        e["plan"] = str(raw["plan"]).strip()[:300]
    if e.get("lane") == _KERNEL_PLAN_LANE and not e.get("plan"):
        return f"{did}: a kernel-plan lane names its plan (a file in the dossier)"
    return None


def _depends_on(raw: dict, e: dict, did: str) -> str | None:
    """The directions a direction waits for, validated into ``e``, each once; an error or None."""
    if raw.get("depends_on") is not None:
        deps = raw["depends_on"] if isinstance(raw["depends_on"], list) else [raw["depends_on"]]
        out = []
        for x in deps:
            x = str(x).strip().strip("`").lower()
            if not ID_RE.match(x):
                return f"{did}: depends_on {x!r} is not a map ID"
            if x == did:
                return f"{did}: depends on itself"
            if x not in out:
                out.append(x)
        e["depends_on"] = out
    return None


def _ops(raw: dict, e: dict, did: str) -> str | None:
    """The op names a direction covers, validated into ``e``, each once; an error or None."""
    if raw.get("ops") is not None:
        names = []
        for op in raw["ops"] if isinstance(raw["ops"], list) else [raw["ops"]]:
            if not isinstance(op, str) or not op.strip():
                return f"{did}: ops {op!r} is not an op name"
            if op.strip()[:200] not in names:
                names.append(op.strip()[:200])
        if names:
            e["ops"] = names[:MAX_OPS]
    return None


def _nodes(raw: dict, e: dict, did: str) -> str | None:
    """The number of nodes a direction asks for, validated into ``e``; an error or None."""
    if raw.get("nodes") is not None:
        n = raw["nodes"]
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            return f"{did}: nodes {n!r} is not a whole number of at least 1"
        e["nodes"] = n
    return None


def _upstream(raw: dict, e: dict, did: str) -> str | None:
    """An upstream lane's repository, pull request and commit, validated into ``e``; an error or None."""
    if raw.get("upstream") is not None or e.get("lane") == _UPSTREAM_LANE:
        up = raw.get("upstream")
        if not isinstance(up, dict) or not all(str(up.get(k) or "").strip() for k in ("repo", "pr", "commit")):
            return (
                f'{did}: an upstream lane names its upstream: {{"repo": …, "pr": …, "commit": …}}, '
                f'and "image" when it needs one'
            )
        e["upstream"] = {
            k: str(up[k]).strip()[:200] for k in ("repo", "pr", "commit", "image") if str(up.get(k) or "").strip()
        }
    return None


def _reopens(raw: dict, e: dict, did: str) -> str | None:
    """What a direction reopens, validated into ``e``; an error or None."""
    if raw.get("reopens") is not None:
        ro = raw["reopens"]
        rnd = ro.get("round") if isinstance(ro, dict) else None
        if isinstance(rnd, bool) or not isinstance(rnd, int) or rnd < 1 or not str(ro.get("why") or "").strip():
            return f'{did}: reopens is {{"round": <the round that closed it>, "why": "<what changed since>"}}'
        e["reopens"] = {"round": rnd, "why": str(ro["why"]).strip()[:400]}
    return None


def _cited(raw: dict, e: dict, did: str) -> str | None:
    """A close's evidence, validated into ``e``; an error or None."""
    if raw.get("evidence") is not None:
        ev, err = _evidence(raw["evidence"])
        if err:
            return f"{did}: {err}"
        e["evidence"] = ev
    return None


def _evidence(raw) -> tuple[dict | None, str | None]:
    """A close's evidence: the iterations, ledger ids and artifacts it cites."""
    if not isinstance(raw, dict):
        return None, 'evidence is {"iterations": [N, …], "ledger": ["<id>", …], "artifacts": ["<path>", …]}'
    ev: dict = {}
    its = raw.get("iterations", raw.get("iteration"))
    if its is not None:
        its = its if isinstance(its, list) else [its]
        if not its or not all(isinstance(i, int) and not isinstance(i, bool) for i in its):
            return None, "evidence.iterations are iteration numbers"
        ev["iterations"] = sorted(set(its))
    for k in ("ledger", "artifacts"):
        v = raw.get(k)
        if v is not None:
            v = [str(x).strip()[:300] for x in (v if isinstance(v, list) else [v]) if str(x).strip()]
            if v:
                ev[k] = v[:20]
    if not ev:
        return None, "evidence cites nothing (iterations, ledger ids or artifacts)"
    return ev, None


def lane_of(d: dict) -> str:
    """A direction's lane: as given, else increment for an increment and kernel-plan for a rewrite."""
    return d.get("lane") or (_KERNEL_PLAN_LANE if d.get("kind") == _REWRITE else _INCREMENT_LANE)


def _cycle(entries) -> list[str] | None:
    """The first dependency cycle a depth-first walk finds, as a path back to its start."""
    deps = {e["id"]: e.get("depends_on") or [] for e in entries}
    state: dict[str, int] = {}  # 1 on the walk's stack, 2 finished
    stack: list[str] = []

    def walk(n):
        state[n] = 1
        stack.append(n)
        for m in deps.get(n, []):
            if state.get(m) == 1:
                return stack[stack.index(m) :] + [m]
            if m not in state:
                found = walk(m)
                if found:
                    return found
        state[n] = 2
        stack.pop()
        return None

    for n in deps:
        if n not in state:
            found = walk(n)
            if found:
                return found
    return None


def _graph_errors(entries) -> list[str]:
    ids = {e["id"] for e in entries}
    errs = [
        f"DIRECTIONS: {e['id']} depends on {x}, which is not on the list"
        for e in entries
        for x in e.get("depends_on") or []
        if x not in ids
    ]
    if errs:
        return errs
    cyc = _cycle(entries)
    return [f"DIRECTIONS: a dependency cycle: {' -> '.join(cyc)}"] if cyc else []


def topo_order(dirs) -> list[str]:
    """The IDs in an order the dependencies allow, ties by rank then list order; [] on a cycle."""
    pos = {d["id"]: k for k, d in enumerate(dirs)}
    key = {d["id"]: (d["rank"] if isinstance(d.get("rank"), int) else _UNRANKED, pos[d["id"]]) for d in dirs}
    need = {d["id"]: {x for x in d.get("depends_on") or [] if x in pos} for d in dirs}
    out: list[str] = []
    while need:
        ready = [i for i, n in need.items() if not n]
        if not ready:
            return []
        nxt = min(ready, key=key.get)
        out.append(nxt)
        del need[nxt]
        for n in need.values():
            n.discard(nxt)
    return out


def deps_met(doc: dict, d: dict) -> bool:
    """Every direction ``d`` depends on is closed (one no longer on the map counts as met)."""
    status = {x["id"]: x.get("status") for x in doc.get("directions") or []}
    return all(status.get(x, "done") in CLOSED for x in d.get("depends_on") or [])


def parse_agent_lines(output: str) -> Parsed:
    """``DIRECTIONS: [...]`` and ``DIRECTION: {...}`` lines, as ``ledger.parse_agent_blocks`` reads LEDGER.

    The JSON may run over several lines or sit in a fenced block. A list is
    taken whole or not at all, and the last valid list wins; every rejection is
    kept, with its reason, for the next prompt.
    """
    p = Parsed()
    dec = json.JSONDecoder()
    text = output or ""
    for m in _HEAD.finditer(text):
        word = m.group(1).upper()
        rest = text[m.end() :]
        start = _JSON_START.match(rest).end()
        if start >= len(rest) or rest[start] not in "[{":
            p.errors.append(f"{word}: no JSON after the colon")
            continue
        try:
            raw, _ = dec.raw_decode(rest[start:])
        except ValueError as exc:
            p.errors.append(f"{word}: not valid JSON ({exc})")
            continue
        if word == "DIRECTION":
            e, err = _entry(raw, listed=False)
            (p.closes.append(e) if e else p.errors.append(f"DIRECTION: {err}"))
            continue
        items, source = raw, ""
        if isinstance(raw, dict):
            items, source = raw.get("directions"), str(raw.get("source") or "")[:200]
        if not isinstance(items, list) or not items:
            p.errors.append("DIRECTIONS: expected a non-empty list of directions")
            continue
        entries, errs, seen = [], [], set()
        for i, item in enumerate(items):
            e, err = _entry(item, listed=True)
            if err:
                errs.append(f"DIRECTIONS[{i}]: {err}")
            elif e["id"] in seen:
                errs.append(f"DIRECTIONS[{i}]: {e['id']} appears twice")
            else:
                seen.add(e["id"])
                entries.append(e)
        errs = errs or _graph_errors(entries)
        if errs:
            p.errors.extend(errs[:8])
            continue
        p.new_map, p.source = entries, source
    return p


def cited(text: str, ids) -> tuple[list[str], list[str]]:
    """The map IDs ``text`` cites: (on the map, not on it).

    A token counts for the longest map ID it equals or extends at a separator,
    so ``m-moe-experts-sweep`` works ``m-moe-experts`` and does not credit ``m-moe``.
    """
    hits, stray = [], []
    for tok in CITE_RE.findall(text or ""):
        tok = tok.lower().rstrip("-_.")
        best = max(
            (i for i in ids if tok == i or tok[len(i) : len(i) + 1] in ("-", "_", ".") and tok.startswith(i)),
            key=len,
            default=None,
        )
        bucket, value = (hits, best) if best else (stray, tok)
        if value not in bucket:
            bucket.append(value)
    return hits, stray
