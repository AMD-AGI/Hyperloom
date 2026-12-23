# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The verbs an agent calls, each with a payload cap and a budget per iteration.

- **``find``:** the best chunks across the campaign's sources, from one index over all of them (``cache.combined``):
  BM25, weighted by the source's trust (``TRUST_WEIGHT``). At most ``PER_PAGE`` hits come from one page and
  ``PER_SOURCE`` from one source, until every source has had its share; room left then goes to the best hits
  remaining. Each hit is a citation and a short snippet, and the reply stops at ``FIND_CHARS``.
- **``get``:** the lines one citation names, from the pin the citation names, cut at ``GET_CHARS``.
- **A correction** (the source's ``stale`` file) to a line a hit or a ``get`` covers is shown with it, as
  ``CORRECTION: line N: claim -> what is right``.

**A citation** is ``<source>@<pin12>:<path>#L<start>-<end>``: what a hit gives, what ``get`` takes, and what a ledger
FACT may cite.

**In a campaign** the driver sets ``ARBOR_KNOWLEDGE_SESSION``, ``ARBOR_KNOWLEDGE_ITERATION`` and
``ARBOR_KNOWLEDGE_CONFIG`` for the agent's shell, and the loop says where the call is made from
(``ARBOR_KNOWLEDGE_CHAPTER``, the chapter the turn belongs to, and ``ARBOR_KNOWLEDGE_TURN``, the turn's label):
- every call appends to ``<session>/knowledge/queries.jsonl``: when, the iteration, the chapter and the turn, the
  verb and what was asked, what came back (``find``: the sources searched, the citations, those not synced; ``get``:
  whether it was cut; ``ask``: its own fields), the characters returned and the seconds it took. A call that was
  refused for the budget says ``refused``; one that failed (a citation that names no page, a source that is not the
  campaign's) says ``failed`` and ``error``, and counts toward no budget;
- a call past the budget (``BUDGET``, or the config's ``knowledge.budget``) is refused, saying so. The budget is an
  iteration's, **and a chapter's own within it**: the dossier's chapters run as one iteration, each in a turn of its
  own, and one budget for all of them was spent by the first that searched. The ceiling for the dossier's one
  iteration is therefore the budget times its chapters (four). A call made in no chapter (the driver clears the
  chapter at each iteration's start, and the loop then says it) counts with the iteration's other such calls;
- the first call writes ``<session>/knowledge/pins.json``: the sources and pins the session could read.

By hand, with none of them set, nothing is logged or counted.
"""

from __future__ import annotations

import json
import os
import posixpath
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path

from arbor.knowledge import adapters, cache, index, registry
from arbor.knowledge.adapters import markdown

#: The digits a search's seconds are rounded to.
_SECONDS_DIGITS = 3
_UTF8 = "utf-8"

FIND_HITS, FIND_CHARS, SNIPPET_CHARS, GET_CHARS = 8, 2000, 240, 4000
#: A hit's correction (its source's ``stale`` file) is shown under it, cut at this.
CORRECTION_CHARS = 300
#: At most this many of ``find``'s hits come from one source while other sources have hits to give, so one large
#: source does not fill the reply; and at most ``PER_PAGE`` from one page, so one long page does not fill a source's.
PER_SOURCE, PER_PAGE = 3, 1
#: Room left once every source had its share goes to the best hits remaining (False: the reply stops short).
FILL = True
#: A hit's BM25 from the campaign's one index, weighted by its source's trust, so a more trusted source wins a near tie.
TRUST_WEIGHT = {"measured": 1.2, "vendor": 1.1, "curated": 1.0, "community": 0.9, "technique-only": 0.85}
BUDGET = {"find": 12, "ask": 4, "get": 6}
LOG = "queries.jsonl"
#: Where a call is made from, which the loop sets for the agent's shell before each turn: the lifecycle's chapter
#: the turn belongs to (a run skill's own, ``map.measure``; an iteration's, ``iterate``) and the turn's label.
ENV_CHAPTER, ENV_TURN = "ARBOR_KNOWLEDGE_CHAPTER", "ARBOR_KNOWLEDGE_TURN"
CITE_RE = re.compile(r"^(?P<id>[a-z0-9-]+)@(?P<pin>[0-9a-f]{7,64}):(?P<path>[^#]+)#L(?P<start>\d+)(?:-(?P<end>\d+))?$")
#: A citation inside text (a dossier's markdown): the same, ended by whitespace, a backtick, a quote or a bracket.
CITE_IN_TEXT = re.compile(
    r"(?<![\w.-])(?P<id>[a-z0-9]+(?:-[a-z0-9]+)*)@(?P<pin>[0-9a-f]{7,64})"
    r":(?P<path>[^\s#`'\"()\[\]<>|]+)#L(?P<start>\d+)(?:-(?P<end>\d+))?"
)


def _fill_pin(s, pins: dict) -> None:
    """Put the source's own pin now into ``pins``, once: a git source's commit, a file's sha256, a folder's digest
    of its pages (empty when the folder is not there)."""
    if s.id not in pins:
        if s.kind == "git":
            pins[s.id] = s.commit
        elif s.kind == registry.KIND_FILE:
            pins[s.id] = s.sha256
        else:
            here = cache.pages_root(s)
            pins[s.id] = cache._digest(here, s, adapters.get(s.adapter)) if here.is_dir() else ""


def _lines_missing(root: Path, rel: str, m, sid: str) -> str:
    """Why the lines the citation ``m`` names are not in its page below ``root``; empty when they are."""
    page = (root / rel).resolve()
    if not page.is_relative_to(root.resolve()) or not page.is_file():
        return f"{m['path']} is not a page of {sid}"
    n = len(page.read_text(encoding=_UTF8, errors="replace").splitlines())
    start, end = int(m["start"]), int(m["end"] or m["start"])
    if not 1 <= start <= end <= n:
        return f"lines {start}-{end} are not in {m['path']} ({n} lines)"
    return ""


def resolve(citation: str, sources, pins: dict | None = None) -> tuple[bool, str]:
    """Whether a citation names a pinned version of a registered source that holds its lines, and why not.

    - **The pin** must be the registry's own (a git source's commit, a file's sha256, a folder's digest), or one a sync
      recorded here (``<cache>/<id>@<pin12>/``): an older pin, from before the source moved. A pin nothing knows fails.
    - **The lines** must be in the page, read where that pin's pages are (a git source's fetch, a folder or file in this
      checkout). An older pin of a folder or file has no copy left: its lines are not checked, and the reason says so.

    ``pins`` memoises each source's current pin across calls (a folder's digest reads its pages)."""
    m = CITE_RE.match(citation.strip())
    if not m:
        return False, "not a citation (<source>@<pin>:<path>#L<start>-<end>)"
    s = next((x for x in sources if x.id == m["id"]), None)
    if s is None:
        return False, f"{m['id']} is not a registered source"
    rel = _page_path(m["path"])
    if rel is None:
        return False, f"{m['path']} is not a page of {s.id}"
    if not markdown.wanted(rel, cache._only(s) if s.kind == registry.KIND_FILE else s):
        return False, f"{m['path']} is excluded from {s.id}"  # a path the registry's paths and exclude leave out
    pins = {} if pins is None else pins
    _fill_pin(s, pins)
    pin, synced = m["pin"], cache.root() / f"{s.id}@{m['pin'][:12]}"
    current = bool(pins[s.id]) and pins[s.id].startswith(pin)
    if not current and not (synced / "manifest.json").is_file():
        return False, f"pin {pin} is neither the registry's ({pins[s.id][:12]}) nor one synced here"
    if s.kind == "git":
        root = synced / "src"
        if not root.is_dir():
            return True, "the registry's pin; lines not checked (not synced here)"
    elif current:
        root = cache.pages_root(s)
    else:
        return True, f"an older pin of {s.id} (a {s.kind} source has no copy of it): lines not checked"
    missing = _lines_missing(root, rel, m, s.id)
    if missing:
        return False, missing
    return True, "resolves" if current else "resolves at an older pin"


class Refused(RuntimeError):
    pass


#: How many characters of an error's words a reply, the log or a record keeps.
ERROR_WORDS = 300


def error_words(error) -> str:
    """An error's words as a reply, the session's log or a record may hold them: through the engine's redaction
    first (a reader's session is given the gateway's credential, and an error can quote the request it made),
    then cut to ``ERROR_WORDS``."""
    from arbor import checkpoints

    return str(checkpoints.redact(str(error)))[:ERROR_WORDS]


def _page_path(path: str) -> str | None:
    """A citation's path as the index spells it: forward slashes, no ``.`` or ``..`` segments, no doubled slash;
    None for one that leaves the source's root. ``wiki/../x.md`` and ``./x.md`` name ``x.md``."""
    rel = posixpath.normpath(path.replace("\\", "/").strip("/"))
    return None if rel in (".", "..") or rel.startswith("../") else rel


@dataclass
class Context:
    sources: list  # registry.Source, the campaign's
    config: dict
    session: Path | None
    iteration: int | None
    chapter: str | None = None  # the lifecycle's chapter the calling turn belongs to (``ENV_CHAPTER``)
    turn: str | None = None  # that turn's label (``ENV_TURN``)

    @classmethod
    def from_env(cls, config_path: str | None = None, registry_path=None) -> "Context":
        config = {}
        path = config_path or os.environ.get("ARBOR_KNOWLEDGE_CONFIG")
        if path:
            try:
                config = json.loads(Path(path).read_text(encoding=_UTF8))
            except (OSError, ValueError):
                config = {}
        sources, _ = registry.resolve(config, registry_path or os.environ.get(registry.ENV_REGISTRY))
        session = os.environ.get("ARBOR_KNOWLEDGE_SESSION")
        it = os.environ.get("ARBOR_KNOWLEDGE_ITERATION")
        return cls(
            sources=registry.select(sources, config),
            config=config,
            session=Path(session) if session else None,
            iteration=int(it) if it and it.isdigit() else None,
            chapter=os.environ.get(ENV_CHAPTER) or None,
            turn=os.environ.get(ENV_TURN) or None,
        )

    def budget(self, verb: str) -> int:
        return int(((self.config.get("knowledge") or {}).get("budget") or {}).get(verb, BUDGET[verb]))

    def used(self, verb: str) -> int:
        """The calls of ``verb`` that count toward this call's budget: the iteration's, made from this chapter.
        A refused call and a failed one count toward none. A line with no chapter (an earlier Arbor's, or a call
        made where the loop names none) counts for a call that names none."""
        if self.session is None:
            return 0
        n = 0
        for rec in _records(self.session):
            if (
                rec.get("verb") == verb
                and rec.get("iteration") == self.iteration
                and (rec.get("chapter") or None) == self.chapter
                and not rec.get("refused")
                and not rec.get("failed")
            ):
                n += 1
        return n

    def admit(self, verb: str, what: str) -> None:
        """Refuse a call past the budget, logging the refusal."""
        if self.session is None:
            return
        cap = self.budget(verb)
        if self.used(verb) >= cap:
            self.log({"verb": verb, "query": what, "refused": True})
            whose = (
                f"this chapter's budget ({self.chapter}: {cap})" if self.chapter else f"this iteration's budget ({cap})"
            )
            raise Refused(
                f"knowledge {verb}: {whose} is spent. Work from what the calls so "
                "far returned, or record what is missing as a question for the next iteration."
            )

    def failed(self, verb: str, what: str, error) -> None:
        """A call that failed before it returned anything: logged, so the record holds what was tried and why it
        gave nothing; it counts toward no budget."""
        self.log({"verb": verb, "query": what, "failed": True, "error": error_words(error)})

    def log(self, rec: dict) -> None:
        if self.session is None:
            return
        d = self.session / "knowledge"
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "pins.json").exists():
            pins = {s.id: (cache.current(s) or {}).get("pin") for s in self.sources}
            (d / "pins.json").write_text(json.dumps({"sources": pins, "at": _now()}, indent=2) + "\n")
        where = {k: v for k, v in (("chapter", self.chapter), ("turn", self.turn)) if v}
        with (d / LOG).open("a", encoding=_UTF8) as f:
            f.write(json.dumps({"ts": _now(), "iteration": self.iteration, **where, **rec}, default=str) + "\n")


@dataclass(frozen=True)
class Within:
    """The sources a call is narrowed to: the ones it names (``--source``), and those of its scope (``--scope``,
    which a source without a scope always passes). With neither, every source of the campaign."""

    only: list[str] | None = None
    scope: str | None = None


#: Not narrowed: every source of the campaign. The default of ``find`` and of ``ask``.
EVERYWHERE = Within()


def narrowed(ctx: Context, only: list[str] | None = None, scope: str | None = None) -> Context:
    """``ctx`` with only the sources a call names (``--source``) and those of its scope (``--scope``, which a
    source without a scope always passes); a source that is not the campaign's is refused, as ``find`` refuses
    it."""
    unknown = [x for x in (only or []) if x not in {s.id for s in ctx.sources}]
    if unknown:
        raise ValueError(f"{', '.join(unknown)} is not one of this campaign's sources")
    if not only and not scope:
        return ctx
    return replace(
        ctx,
        sources=[
            s
            for s in ctx.sources
            if not (only and s.id not in only) and not (scope and s.scope and scope not in s.scope)
        ],
    )


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _records(session: Path) -> list[dict]:
    p = Path(session) / "knowledge" / LOG
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding=_UTF8).splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:  # a line that is no record is passed over
            pass
    return out


def cite(source_id: str, pin: str, path: str, start: int, end: int) -> str:
    return f"{source_id}@{pin[:12]}:{path}#L{start}-{end}"


def _flat(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def expand(query: str, synced: list[tuple]) -> list[str]:
    """The other spellings of the query's terms that the sources' adapters know, each from its own pages."""
    return sorted({a for s, m in synced for a in adapters.get(s.adapter).expand(query, Path(m["pages_root"]))})


def _synced(ctx: Context) -> tuple[dict, list[str]]:
    """The campaign's sources that are synced here (id to (source, manifest)), and the ids of those that are not."""
    synced, missing = {}, []
    for s in ctx.sources:
        m = cache.current(s)
        if m is None:
            missing.append(s.id)
        else:
            synced[s.id] = (s, m)
    return synced, missing


def _hits(query: str, k: int, synced: dict, wanted: list[str]) -> list[dict]:
    """The index's hits for ``query`` in the sources ``wanted``, each as a reply's hit, in the index's order."""
    hits = []
    if wanted:
        aliases = expand(query, [synced[sid] for sid in wanted])
        where = cache.combined([m for _, m in synced.values()])
        for h in index.search(where, query, limit=k * 8, aliases=aliases, sources=wanted):
            s = synced[h.source][0]
            hit = {
                "source": s.id,
                "trust": s.trust,
                "rank": s.rank,
                "score": round(-h.score * TRUST_WEIGHT[s.trust], 2),
                "title": h.title,
                "heading": h.heading,
                "cite": cite(s.id, h.pin, h.path, h.start, h.end),
                "snippet": _flat(h.snippet, SNIPPET_CHARS),
            }
            if h.caveat:
                hit["correction"] = _flat(h.caveat, CORRECTION_CHARS)
            hits.append(hit)
    return hits


def find(ctx: Context, query: str, k: int = FIND_HITS, cap: int = FIND_CHARS, within: Within = EVERYWHERE) -> dict:
    """The best chunks for ``query`` across the campaign's sources, or those ``within`` narrows it to, as hits with
    citations; what was not searched."""
    only, scope = within.only, within.scope
    ctx.admit("find", query)
    began = time.monotonic()
    synced, missing = _synced(ctx)
    unknown = [x for x in (only or []) if x not in {s.id for s in ctx.sources}]
    if unknown:
        raise ValueError(f"{', '.join(unknown)} is not one of this campaign's sources")
    wanted = [
        sid
        for sid, (s, _) in synced.items()
        if not (only and sid not in only) and not (scope and s.scope and scope not in s.scope)
    ]
    searched = [f"{sid}@{synced[sid][1]['pin'][:12]}" for sid in wanted]
    hits = _hits(query, k, synced, wanted)
    hits.sort(key=lambda x: (-x["score"], x["rank"]))
    out, size = _pick(hits, k, cap, 40 + len(query) + sum(len(x) + 2 for x in searched))  # after the first line
    result = {"query": query, "hits": out, "searched": searched, "not_synced": missing, "chars": size}
    ctx.log(
        {
            "verb": "find",
            "query": query,
            "sources": searched,
            "hits": [h["cite"] for h in out],
            "chars": size,
            "seconds": round(time.monotonic() - began, _SECONDS_DIGITS),
            **({"not_synced": missing} if missing else {}),
        }
    )
    return result


def _line(h: dict) -> int:
    """About how many characters a hit takes in the reply."""
    return (
        len(h["cite"])
        + len(h["snippet"])
        + len(h["title"])
        + len(h["heading"])
        + 40
        + (len(h["correction"]) + 18 if "correction" in h else 0)
    )


def _pick(hits: list[dict], k: int, cap: int, size: int) -> tuple[list[dict], int]:
    """The reply's hits, best first: at most ``PER_PAGE`` from a page, and ``PER_SOURCE`` from a source while another
    source has a hit left to give; past that, the room left goes to the best hits remaining, from any source."""
    out, per, page, taken = [], {}, {}, set()
    for soft in (False, True) if FILL else (False,):
        for n, h in enumerate(hits):
            if len(out) >= k:
                break
            key = (h["source"], h["cite"].split("#", 1)[0])
            if n in taken or page.get(key, 0) >= PER_PAGE or (not soft and per.get(h["source"], 0) >= PER_SOURCE):
                continue
            if out and size + _line(h) > cap:
                continue  # a long hit does not fit: a shorter one after it may
            per[h["source"]] = per.get(h["source"], 0) + 1
            page[key] = page.get(key, 0) + 1
            taken.add(n)
            out.append(h)
            size += _line(h)
    order = {id(h): n for n, h in enumerate(hits)}
    out.sort(key=lambda h: order[id(h)])
    return [{key: v for key, v in h.items() if key != "rank"} for h in out], size


def _text_within(lines: list[str], start: int, end: int, cap: int) -> tuple[str, int]:
    """The lines ``start`` to ``end`` as text, cut before the line that would pass ``cap`` characters (the first
    line is always given), and the last line given."""
    text, last = "", start - 1
    for n in range(start, end + 1):
        line = lines[n - 1] + "\n"
        if text and len(text) + len(line) > cap:
            break
        text += line
        last = n
    return text, last


def _notes(source, rel: str, start: int, last: int) -> list[str]:
    """The corrections to the lines ``start`` to ``last`` of the source's page ``rel``."""
    try:
        fixes = cache.corrections(source)[0].get(rel, [])
    except cache.SyncError:
        fixes = []
    return [
        _flat(f"line {line}: {claim} -> {right}", CORRECTION_CHARS)
        for line, claim, right in fixes
        if start <= line <= last
    ]


def get(ctx: Context, citation: str, cap: int = GET_CHARS) -> dict:
    """The lines a citation names, from its pin; cut at ``cap``, saying how to read on."""
    m = CITE_RE.match(citation.strip())
    if not m:
        raise ValueError(f"{citation!r} is not a citation (<source>@<pin>:<path>#L<start>-<end>)")
    ctx.admit("get", citation)
    began = time.monotonic()
    source = next((s for s in ctx.sources if s.id == m["id"]), None)
    if source is None:
        raise ValueError(f"{m['id']} is not one of this campaign's sources")
    manifest = cache.current(source)
    if manifest is None:
        raise ValueError(f"{source.id} is not synced")
    if not manifest["pin"].startswith(m["pin"]):
        raise ValueError(f"{citation} is from pin {m['pin']}; the cache holds {manifest['pin'][:12]}")
    rel = _page_path(m["path"])
    root = Path(manifest["pages_root"]).resolve()
    page = (root / rel).resolve() if rel else root
    if not rel or not page.is_relative_to(root) or not page.is_file():
        raise ValueError(f"{m['path']} is not a page of {source.id}")
    if not markdown.wanted(rel, cache._only(source) if source.kind == registry.KIND_FILE else source):
        raise ValueError(f"{m['path']} is excluded from {source.id}")  # fetched with its folder, never indexed
    lines = page.read_text(encoding=_UTF8, errors="replace").splitlines()
    start = max(1, int(m["start"]))
    end = min(len(lines), int(m["end"] or m["start"]))
    text, last = _text_within(lines, start, end, cap)
    more = (
        f"cut at {cap} characters: read on with {cite(source.id, manifest['pin'], rel, last + 1, end)}"
        if last < end
        else ""
    )
    notes = _notes(source, rel, start, last)
    ctx.log(
        {
            "verb": "get",
            "query": citation,
            "chars": len(text),
            "cut": bool(more),
            "seconds": round(time.monotonic() - began, _SECONDS_DIGITS),
        }
    )
    return {
        "cite": cite(source.id, manifest["pin"], rel, start, last),
        "trust": source.trust,
        "text": text,
        "more": more,
        "corrections": notes,
        "chars": len(text) + sum(len(x) + 14 for x in notes),
    }


def render_find(r: dict) -> str:
    """``find``'s reply as an agent reads it."""
    if not r["hits"]:
        lines = [f"knowledge find: nothing for {r['query']!r} in {', '.join(r['searched']) or 'no synced source'}."]
    else:
        lines = [f"knowledge find: {len(r['hits'])} hits for {r['query']!r} ({', '.join(r['searched'])})"]
        for n, h in enumerate(r["hits"], 1):
            heading = h["heading"]
            if heading == h["title"] or heading.startswith(h["title"] + " › "):
                heading = heading[len(h["title"]) + 3 :]  # the page's first heading is usually its title
            where = h["title"] + (f" › {heading}" if heading else "")
            lines += [
                f"{n}. [{h['source']}, {h['trust']}] {_flat(where, 120)}",
                f"   {h['cite']}",
                f"   {h['snippet']}",
            ]
            if h.get("correction"):
                lines.append(f"   CORRECTION: {h['correction']}")
    if r["not_synced"]:
        lines.append(f"(not synced, not searched: {', '.join(r['not_synced'])})")
    return "\n".join(lines)


def render_get(r: dict) -> str:
    head = f"knowledge get: {r['cite']} ({r['trust']})"
    tail = "".join(f"\nCORRECTION: {x}" for x in r.get("corrections") or [])
    return head + "\n" + r["text"].rstrip("\n") + (f"\n({r['more']})" if r["more"] else "") + tail
