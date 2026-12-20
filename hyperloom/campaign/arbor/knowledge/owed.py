# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Lookups a lane owes: the points in a kernel plan where the agent searches the knowledge packages before it goes on.

Left to itself an agent hardly looks anything up: with the reference pages readable, or behind the search, lanes ran
whole stages without one call. So a lane can be seeded to owe a lookup (``arbor.stages seed --lookups owed``, or the
config's ``knowledge.lookups: "owed"``) at the two points where what is already known decides the most:

- **before a design is built:** an item's first declaration on a stage that builds (a stage kind's ``lookup``: which
  language, which existing kernel or tuned table);
- **after a stage has failed twice:** every declaration on that item from then on, with a call made after its last
  fail.

A declaration that owes one cites it in its evidence:

    STAGE: {..., "evidence": {"artifacts": [...], "knowledge": ["<citation>", ...]}}

or says what it searched and that nothing covers it: ``"knowledge": ["none: <what was searched>"]``. The harness holds
it to the session's own log of knowledge calls (``<session>/knowledge/queries.jsonl``): a call since the point where
the lookup became owed, and every citation one a call returned. A declaration that does not pay is refused, as one
without its artifacts is, and the lane's section of the program says so. Off by default: a lane that was not seeded
with it owes nothing.
"""

from __future__ import annotations

from pathlib import Path

#: The value that turns it on, in stages.json's ``lookups`` and the config's ``knowledge.lookups``.
OWED = "owed"
KEY = "lookups"
#: Fails of one item after which every declaration on it owes a lookup.
FAILS = 2
#: What a declaration writes when a search found nothing that covers it.
NONE = "none:"
_JUDGED = ("pass", "fail", "stop")
_VERBS = ("find", "ask", "get")


def wanted(config: dict | None) -> bool:
    """Whether a campaign's config asks for owed lookups (``knowledge.lookups: "owed"``)."""
    return str(((config or {}).get("knowledge") or {}).get(KEY) or "").strip().lower() == OWED


def on(st: dict | None) -> bool:
    """Whether the lane was seeded to owe lookups."""
    return (st or {}).get(KEY) == OWED


def trigger(st: dict, iid: str, builds: bool, start: int = 0) -> tuple[str, int] | None:
    """Why a declaration on ``iid`` owes a lookup, and the first iteration whose knowledge calls pay for it; ``None``
    when it owes none. ``builds``: the item's stage builds (its kind's ``lookup``). ``start``: the lane's first
    iteration."""
    if not on(st):
        return None
    tries = ((st.get("items") or {}).get(iid) or {}).get("attempts") or []
    fails = [a["iteration"] for a in tries if a.get("harness") == "fail"]
    if len(fails) >= FAILS:
        return (f"{iid} has failed {len(fails)} times", fails[-1] + 1)
    paid = any(a.get("harness") in _JUDGED and (a.get("evidence") or {}).get("knowledge") for a in tries)
    if builds and not paid:
        return (f"{iid} builds a design", int(start or 0))
    return None


def _calls(root, since: int) -> list[dict]:
    from arbor.knowledge import search
    out = []
    for rec in search._records(Path(root)):
        # A refused call returned nothing, and neither did one that failed (it is logged since the log says where a
        # call was made): neither is a lookup, and a page a failed `get` only asked for was never read.
        if rec.get("refused") or rec.get("failed") or rec.get("verb") not in _VERBS:
            continue
        it = rec.get("iteration")
        if it is None or it >= since:          # a call made with no iteration set (by hand) counts
            out.append(rec)
    return out


def _pages(calls: list[dict]) -> set[tuple[str, str]]:
    """The (source, page) of every citation the calls returned or were asked for."""
    from arbor.knowledge import search
    pages: set[tuple[str, str]] = set()
    for rec in calls:
        cites = list(rec.get("hits") or []) + list(rec.get("claims") or [])
        if rec.get("verb") == "get":
            cites.append(str(rec.get("query") or ""))
        for cite in cites:
            m = search.CITE_RE.match(str(cite).strip())
            if m:
                pages.add((m["id"], m["path"]))
    return pages


def missing(root, entry: dict, why: str, since: int) -> list[str]:
    """Why a declaration that owes a lookup has not paid it; [] when it has."""
    from arbor.knowledge import search

    said = [str(x).strip() for x in (entry.get("evidence") or {}).get("knowledge") or [] if str(x).strip()]
    how = ("search first (`python3 -m arbor.knowledge find \"<question>\"`, then `get` or `ask`), and cite what you "
           "used in the STAGE line's evidence: \"knowledge\": [\"<citation>\", ...], or [\"none: <what you "
           "searched>\"] when nothing covers it")
    calls = _calls(root, since)
    if not calls:
        return [f"a lookup is owed ({why}) and the session's knowledge log has no call since iteration {since}: {how}"]
    if not said:
        return [f"a lookup is owed ({why}): {how}"]
    pages, bad = _pages(calls), []
    for item in said:
        if item.lower().startswith(NONE):
            if len(item) <= len(NONE) + 3:
                bad.append(f"`{item}` does not say what was searched")
            continue
        m = search.CITE_RE.match(item)
        if not m:
            bad.append(f"`{item[:80]}` is not a citation (<source>@<pin>:<path>#L<start>-<end>) or `none: ...`")
        elif (m["id"], m["path"]) not in pages:
            bad.append(f"`{item[:120]}` was not returned by a knowledge call since iteration {since}")
    return [f"a lookup is owed ({why}): " + "; ".join(bad)] if bad else []


def owes_text(why: str, since: int) -> str:
    """The line the lane's section of the program gives an item that owes a lookup."""
    return (f"**A lookup is owed before you declare this stage** ({why}): search the knowledge packages "
            f"(`python3 -m arbor.knowledge find \"<question>\"`, then `get` or `ask`; calls from iteration {since} "
            "count), and put what you used in the STAGE line's evidence as \"knowledge\": [\"<citation>\", ...], or "
            "[\"none: <what you searched>\"] when nothing covers it. Without it the declaration is refused.")
