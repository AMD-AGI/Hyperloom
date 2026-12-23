# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``ask``: a reader sub-agent's cited answer to one question, its quotes checked before the caller sees it.

1. **Retrieval:** the question's best ``ASK_CHUNKS`` chunks from the campaign's combined index, at most
   ``ASK_PER_SOURCE`` from one source, each with its citation, its source's trust and its text.
2. **The reader:** a separate SDK session, never the caller's. Its working directory is the cache, and the pages'
   folders are its other directories. Its tools are Read, Grep and Glob, and nothing that writes, runs or fetches. It
   has ``READER_TURNS`` turns and a budget (``max_budget_usd``). It answers to ``SCHEMA``: an answer, claims each with a
   citation and a verbatim quote, what it did not find, and caveats.
3. **The check:**
   - **The quote:** every claim's quote must be in the lines its citation names, give or take ``QUOTE_SLACK`` lines,
     at the cited pin, after normalising whitespace, case and quote marks. A claim that fails is dropped, and the
     reply counts it.
   - **The size:** the answer is cut at ``ANSWER_CHARS``, to ``CLAIMS`` claims, each quote at ``QUOTE_CHARS``; the whole
     reply within ``ASK_CHARS``, its caveats, then what was not found, then its last claims going first.
   - **No claim left:** the answer is withheld. An answer nothing checks out for is not passed on.
   - **Corrections:** a kept claim whose cited lines a correction covers (the source's ``stale`` file) carries it as a
     ``CORRECTION`` line, which ``_fit`` never cuts. The reader sees the corrections beside its excerpts too.
4. **Reuse:** the reply is cached by the question, the model and the sources' pins (``<cache>/answers/``). The same
   question at the same pins is answered from it, marked ``cached``.

**The model:** the config's ``knowledge.reader_model``, else ``ARBOR_KNOWLEDGE_READER_MODEL``, else
``READER_MODEL``. Its budget per call: ``knowledge.reader_budget_usd``, else ``READER_BUDGET_USD``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
import traceback
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

from arbor.knowledge import cache, index, search

log = logging.getLogger(__name__)

#: The types of the answer's schema.
_STRING = "string"
_ARRAY = "array"
#: The answer's key for its claims.
_CLAIMS = "claims"

#: The reader's model when the config names none (``knowledge.reader_model``); the golden set compares readers.
READER_MODEL = "claude-sonnet-5-5"
READER_BUDGET_USD = 0.25
READER_TURNS = 8
ASK_CHUNKS, ASK_PER_SOURCE, EXCERPT_CHARS = 30, 10, 1600
ANSWER_CHARS, CLAIMS, QUOTE_CHARS, QUOTE_SLACK, ASK_CHARS = 1200, 6, 200, 3, 3000
SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": _STRING},
        "claims": {
            "type": _ARRAY,
            "items": {
                "type": "object",
                "properties": {"text": {"type": _STRING}, "cite": {"type": _STRING}, "quote": {"type": _STRING}},
                "required": ["text", "cite", "quote"],
            },
        },
        "not_found": {"type": _ARRAY, "items": {"type": _STRING}},
        "caveats": {"type": _ARRAY, "items": {"type": _STRING}},
    },
    "required": ["answer", _CLAIMS, "not_found", "caveats"],
}
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").translate(_QUOTES)
    return re.sub(r"\s+", " ", text).strip().casefold()


def retrieve(ctx: search.Context, question: str, n: int = ASK_CHUNKS) -> tuple[list[dict], dict]:
    """The question's best chunks with their text, and the synced sources (id to (source, manifest))."""
    synced = {s.id: (s, m) for s in ctx.sources if (m := cache.current(s)) is not None}
    if not synced:
        return [], synced
    where = cache.combined([m for _, m in synced.values()])
    aliases = search.expand(question, list(synced.values()))
    per, picked = {}, []
    for h in index.search(where, question, limit=n * 3, aliases=aliases, sources=list(synced)):
        if per.get(h.source, 0) >= ASK_PER_SOURCE:
            continue
        per[h.source] = per.get(h.source, 0) + 1
        picked.append(h)
        if len(picked) >= n:
            break
    text = index.texts(where, [h.chunk for h in picked])
    return [
        {
            "cite": search.cite(h.source, h.pin, h.path, h.start, h.end),
            "source": h.source,
            "trust": synced[h.source][0].trust,
            "title": h.title,
            "heading": h.heading,
            "text": text.get(h.chunk, "")[:EXCERPT_CHARS],
            "caveat": h.caveat,
        }
        for h in picked
    ], synced


def prompt(question: str, chunks: list[dict], roots: dict[str, str]) -> str:
    """What the reader is asked: the question, the rules, where each source's pages are, and the excerpts."""
    lines = [
        (
            "You answer one question for an engineer's agent, from the knowledge excerpts below and the pages they come "
            "from, and from nothing else. The agent never reads the pages: your answer is what it gets."
        ),
        "",
        f"QUESTION: {question}",
        "",
        "RULES",
        f"- Answer in at most {ANSWER_CHARS} characters, plainly, with the numbers and names the sources give.",
        f"- Give at most {CLAIMS} claims. Each cites where it comes from: an excerpt's citation as given, or a "
        "narrower line range of the same page (source@pin:path#Lstart-end). Its `quote` is copied verbatim from those "
        f"lines, at most {QUOTE_CHARS} characters. A claim whose quote is not in its cited lines is dropped.",
        (
            "- Trust, most first: measured, vendor, curated, community, technique-only. A technique-only source is "
            "another vendor's: say so; its techniques may transfer to AMD, its numbers, instructions and tile "
            "sizes do not."
        ),
        (
            "- When sources disagree, say so and cite both. What the question asks and the sources do not say goes in "
            "`not_found`. Never guess, and never answer from memory."
        ),
        (
            "- An excerpt with a CORRECTION line has a line known to be wrong: answer with the correction, never the "
            "wrong line, and say so in `caveats`."
        ),
        "- You may read more of a page when an excerpt is not enough (Read, Grep, Glob). The pages are:",
    ]
    lines += [f"    {sid}: {root}" for sid, root in sorted(roots.items())]
    lines += ["", "EXCERPTS"]
    for n, c in enumerate(chunks, 1):
        where = c["title"] + (f" › {c['heading']}" if c["heading"] else "")
        lines += [f"[{n}] {c['cite']} ({c['source']}, {c['trust']}) {where}", c["text"].strip()]
        if c.get("caveat"):
            lines.append(f"CORRECTION: {c['caveat']}")
        lines.append("")
    return "\n".join(lines)


def corrections(claims: list[dict], synced: dict) -> list[str]:
    """The corrections to the lines the kept claims cite, once each: the reply carries them whatever the reader did."""
    out: list[str] = []
    for c in claims:
        m = search.CITE_RE.match(c["cite"])
        if not m:
            continue
        try:
            fixes = cache.corrections(synced[m["id"]][0])[0].get(m["path"], [])
        except cache.SyncError:
            continue
        lo, hi = int(m["start"]), int(m["end"] or m["start"])
        for line, claim, right in fixes:
            note = search._flat(f"{m['id']}:{m['path']} line {line}: {claim} -> {right}", search.CORRECTION_CHARS)
            if lo <= line <= hi and note not in out:
                out.append(note)
    return out


def _output(msg) -> dict | None:
    """The schema's object a session's result message carries: its structured output, else its text read as JSON;
    None when neither is an object."""
    data = msg.structured_output
    if data is None and msg.result:
        try:
            data = json.loads(msg.result)
        except ValueError:
            data = None
    return data if isinstance(data, dict) else None


def run_reader(text: str, cwd: Path, dirs: list[str], model: str, budget_usd: float) -> dict:
    """The reader's session: ``{"output": <the schema's object or None>, "cost_usd", "turns", "error"}``."""
    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

    options = ClaudeAgentOptions(
        cwd=str(cwd),
        add_dirs=list(dirs),
        model=model,
        max_turns=READER_TURNS,
        max_budget_usd=budget_usd,
        allowed_tools=["Read", "Grep", "Glob"],
        disallowed_tools=["Bash", "Edit", "Write", "NotebookEdit", "WebFetch", "WebSearch", "Task", "Agent"],
        output_format={"type": "json_schema", "schema": SCHEMA},
    )

    async def go() -> dict:
        out = {"output": None, "cost_usd": None, "turns": None, "error": ""}
        try:
            async for msg in query(prompt=text, options=options):
                if isinstance(msg, ResultMessage):
                    out.update(cost_usd=msg.total_cost_usd, turns=msg.num_turns)
                    if msg.is_error:
                        out["error"] = f"{msg.subtype}: {search.error_words(msg.result or '')}"
                    out["output"] = _output(msg)
        except Exception as e:  # noqa: BLE001 - the SDK raises on a session that ends in error (its turn cap)
            # The session is given the gateway's credential: its traceback is recorded through the redaction.
            from arbor import checkpoints

            log.debug("the session of an ask ended in an error: %s", checkpoints.redact(traceback.format_exc()))
            out["error"] = out["error"] or f"{type(e).__name__}: {search.error_words(e)}"
        return out

    return asyncio.run(go())


def verify(claims: list, synced: dict) -> tuple[list[dict], list[dict]]:
    """The claims whose quote is in their cited lines, at the cited pin; and the ones dropped, with why."""
    kept, dropped = [], []
    for c in claims if isinstance(claims, list) else []:
        if not isinstance(c, dict):
            continue
        cite, quote = str(c.get("cite") or "").strip(), str(c.get("quote") or "")[:QUOTE_CHARS]
        m = search.CITE_RE.match(cite)
        why = ""
        if not m:
            why = "not a citation"
        elif m["id"] not in synced:
            why = f"{m['id']} is not one of the campaign's sources"
        elif not synced[m["id"]][1]["pin"].startswith(m["pin"]):
            why = f"pin {m['pin']} is not the one read"
        elif not _norm(quote):
            why = "no quote"
        else:
            root = Path(synced[m["id"]][1]["pages_root"]).resolve()
            page = (root / m["path"]).resolve()
            if not page.is_relative_to(root) or not page.is_file():
                why = f"{m['path']} is not a page of {m['id']}"
            else:
                lines = page.read_text(encoding="utf-8", errors="replace").splitlines()
                start = max(1, int(m["start"]) - QUOTE_SLACK)
                end = min(len(lines), int(m["end"] or m["start"]) + QUOTE_SLACK)
                if _norm(quote) not in _norm("\n".join(lines[start - 1 : end])):
                    why = "its quote is not in the cited lines"
        if why:
            dropped.append({"cite": cite, "why": why})
        else:
            kept.append({"text": str(c.get("text") or "")[:400], "cite": cite, "quote": quote})
    return kept[:CLAIMS], dropped


def _cut(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    stop = max(cut.rfind(". "), cut.rfind(".\n"))
    return (cut[: stop + 1] if stop > limit // 2 else cut.rstrip()) + " …"


@dataclass(frozen=True)
class Asking:
    """How the reader is asked: its ``model`` and its budget for the call (each the config's, then the default,
    when None); ``reader``, which stands in for ``run_reader`` (its signature); and ``fresh``, which asks the reader
    even when the answer cache holds the question (the golden set's runs)."""

    model: str | None = None
    budget_usd: float | None = None
    reader: object = None
    fresh: bool = False


#: Asked as the config says: its model and budget, the reader's own session, the answer cache read. The default
#: of ``ask``.
AS_CONFIGURED = Asking()


def _answer(question: str, chunks: list[dict], synced: dict, how: Asking, pins: list[str]) -> dict:
    """The reader's reply to ``question`` from ``chunks``, its claims checked; ``how`` holds the model and the
    budget in force."""
    model = how.model
    roots = {sid: m["pages_root"] for sid, (_, m) in synced.items()}
    text = prompt(question, chunks, roots)
    read = (how.reader or run_reader)(text, cache.root(), sorted(set(roots.values())), model, how.budget_usd)
    out = read.get("output") or {}
    claims, dropped = verify(out.get("claims") or [], synced)
    result = {
        "question": question,
        "answer": _cut(str(out.get("answer") or ""), ANSWER_CHARS),
        "claims": claims,
        "dropped": dropped,
        "corrections": corrections(claims, synced),
        "not_found": [str(x)[:200] for x in out.get("not_found") or []][:5],
        "caveats": [str(x)[:200] for x in out.get("caveats") or []][:5],
        "model": model,
        "sources": pins,
        "excerpts": len(chunks),
        "cost_usd": read.get("cost_usd"),
        "turns": read.get("turns"),
        "error": read.get("error") or ("" if out else "the reader gave no answer"),
    }
    if result["answer"] and not claims:
        result.update(answer="", error="no claim's citation checked out: the answer is withheld")
    return result


def ask(
    ctx: search.Context, question: str, how: Asking = AS_CONFIGURED, within: search.Within = search.EVERYWHERE
) -> dict:
    """The reader's checked answer to ``question``, asked as ``how`` says. ``within`` narrows the sources the reader
    is given excerpts from, as it narrows ``find``; the answer is then cached for those sources."""
    ctx.admit("ask", question)
    ctx = search.narrowed(ctx, within.only, within.scope)
    block = ctx.config.get("knowledge") or {}
    model = how.model or block.get("reader_model") or os.environ.get("ARBOR_KNOWLEDGE_READER_MODEL") or READER_MODEL
    budget_usd = float(how.budget_usd or block.get("reader_budget_usd") or READER_BUDGET_USD)
    chunks, synced = retrieve(ctx, question)
    pins = sorted(f"{sid}@{m['pin']}" for sid, (_, m) in synced.items())
    fixed = sorted(f"{sid}+{m.get('stale', '')}" for sid, (_, m) in synced.items())  # a new correction: a new answer
    key = hashlib.sha256("\n".join([_norm(question), model, *pins, *fixed]).encode()).hexdigest()[:20]
    stored = cache.root() / "answers" / f"{key}.json"
    t0 = time.time()
    if stored.is_file() and not how.fresh:
        result = {**json.loads(stored.read_text()), "cached": True}
    elif not chunks:
        result = {
            "question": question,
            "answer": "",
            "claims": [],
            "dropped": [],
            "not_found": [question],
            "caveats": [],
            "model": model,
            "sources": pins,
            "error": "nothing in the sources matches",
            "cost_usd": 0.0,
        }
    else:
        result = _answer(question, chunks, synced, replace(how, model=model, budget_usd=budget_usd), pins)
        if result["answer"] and not result["error"]:
            stored.parent.mkdir(parents=True, exist_ok=True)
            stored.write_text(json.dumps(result, indent=1) + "\n")
    result["seconds"] = round(time.time() - t0, 1)
    _fit(result)
    result["chars"] = len(render_ask(result))
    ctx.log(
        {
            "verb": "ask",
            "query": question,
            "model": model,
            "sources": pins,
            "cached": bool(result.get("cached")),
            "claims": [c["cite"] for c in result["claims"]],
            "dropped": len(result["dropped"]),
            "cost_usd": 0.0 if result.get("cached") else result.get("cost_usd"),
            "seconds": result["seconds"],
            "chars": result["chars"],
            "error": result.get("error", ""),
        }
    )
    return result


def _fit(r: dict) -> None:
    """The reply within ``ASK_CHARS``: caveats go first, then what was not found, then the last claims."""
    for key in ("caveats", "not_found", _CLAIMS):
        while r.get(key) and len(render_ask(r)) > ASK_CHARS and (key != _CLAIMS or len(r[key]) > 1):
            r[key] = r[key][:-1]


def render_ask(r: dict) -> str:
    """``ask``'s reply as an agent reads it."""
    head = f"knowledge ask: {r['question']!r} ({r.get('model')}" + (", cached" if r.get("cached") else "") + ")"
    if r.get("error") and not r.get("answer"):
        return f"{head}\nno answer: {r['error']}"
    lines = [head, r["answer"]]
    for n, c in enumerate(r["claims"], 1):
        lines.append(f'[{n}] {c["cite"]}: "{" ".join(c["quote"].split())}"')
    for x in r.get("corrections") or []:
        lines.append(f"CORRECTION: {x}")
    if r.get("not_found"):
        lines.append("Not in the sources: " + "; ".join(r["not_found"]))
    if r.get("caveats"):
        lines.append("Caveats: " + "; ".join(r["caveats"]))
    if r.get("dropped"):
        lines.append(
            f"({len(r['dropped'])} of the reader's claims dropped: "
            + "; ".join(sorted({d["why"] for d in r["dropped"]}))
            + ")"
        )
    return "\n".join(lines)
