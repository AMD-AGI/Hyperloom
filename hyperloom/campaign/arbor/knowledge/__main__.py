# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""python3 -m arbor.knowledge: the registry's packages, their cache, and the verbs agents call.

    sync [--source ID ...] [--url URL] [--force]   fetch each source at its pin and index it
    check                                          the registry, and each source's cache against its pin
    list                                           the campaign's sources: pin, trust, pages, chunks
    find "QUESTION" [--k N] [--source ID ...] [--scope S] [--json]
    get CITATION [--json]
    ask "QUESTION" [--source ID ...] [--scope S] [--model M] [--json]
                                             a reader sub-agent's cited answer, its quotes checked

The campaign is ``--config`` or ``ARBOR_KNOWLEDGE_CONFIG``: its ``knowledge`` block chooses the sources and the budget.
A source the registry marks ``opt_in`` is synced only where ``--source`` or that block names it, and checked, listed
and searched only where that block names it (``check`` also covers one synced here).
Exit status: 0; 1 for a check that found problems, a source that would not sync, or no answer; 2 for a usage error;
3 for a call past the iteration's budget.
"""

from __future__ import annotations

import argparse
import json
import sys

from arbor.knowledge import cache, registry, search

_SYNC = "sync"
_SOURCE_FLAG = "--source"
_APPEND = "append"
_STORE_TRUE = "store_true"
_JSON_FLAG = "--json"


#: What ``_config_file`` gives for a file that does not read (a file may hold any JSON value, ``null`` too).
_UNREAD = object()


def _parser() -> argparse.ArgumentParser:
    """The command's arguments."""
    p = argparse.ArgumentParser(prog="python3 -m arbor.knowledge", description=__doc__.split("\n\n")[0])
    p.add_argument("--config", help="the campaign's config (default: ARBOR_KNOWLEDGE_CONFIG)")
    p.add_argument("--registry", help="the registry (default: arbor/knowledge/sources.json)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser(_SYNC, help="fetch each source at its pin and index it")
    s.add_argument(_SOURCE_FLAG, action=_APPEND, default=[])
    s.add_argument("--url", help="fetch the one --source from here instead (a mirror, a local clone)")
    s.add_argument("--force", action=_STORE_TRUE)
    sub.add_parser("check", help="the registry, and each source's cache against its pin")
    sub.add_parser("list", help="the campaign's sources")
    f = sub.add_parser("find", help="cited snippets for a question")
    f.add_argument("query")
    f.add_argument("--k", type=int, default=search.FIND_HITS)
    f.add_argument(_SOURCE_FLAG, action=_APPEND, default=[])
    f.add_argument("--scope")
    f.add_argument(_JSON_FLAG, action=_STORE_TRUE)
    a = sub.add_parser("ask", help="a reader sub-agent's cited answer, its quotes checked")
    a.add_argument("query")
    a.add_argument(_SOURCE_FLAG, action=_APPEND, default=[])
    a.add_argument("--scope")
    a.add_argument("--model", help="the reader's model (default: the config's knowledge.reader_model)")
    a.add_argument(_JSON_FLAG, action=_STORE_TRUE)
    g = sub.add_parser("get", help="the lines one citation names")
    g.add_argument("citation")
    g.add_argument(_JSON_FLAG, action=_STORE_TRUE)
    return p


def _config_file(path: str):
    """The config file ``path`` as it reads; ``_UNREAD``, said on stderr, when it does not."""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        print(f"--config {path}: {exc}", file=sys.stderr)
        return _UNREAD


def _sync(args: argparse.Namespace, sources: list, problems: list[str], standing: list) -> int:
    """``sync``: the named sources, or the campaign's standing ones, each fetched at its pin and indexed."""
    chosen = [x for x in sources if x.id in args.source] if args.source else standing
    if args.url and len(chosen) != 1:
        print("--url takes exactly one --source", file=sys.stderr)
        return 2
    rc = 1 if problems else 0
    for x in chosen:
        try:
            m = cache.sync(x, url=args.url, force=args.force)
            print(f"{x.id}@{m['pin'][:12]}: {m['pages']} pages, {m['chunks']} chunks ({m['dir']})")
        except (cache.SyncError, OSError) as exc:
            print(f"{x.id}: not synced: {exc}", file=sys.stderr)
            rc = 1
    for why in problems:
        print(f"registry: {why}", file=sys.stderr)
    return rc


def _check(sources: list, problems: list[str], standing: list) -> int:
    """``check``: the registry's problems, and each standing or synced source's cache against its pin."""
    checked = [x for x in sources if x in standing or cache.synced_here(x)]
    skipped = [x.id for x in sources if x not in checked]
    problems += [why for x in checked for why in cache.check(x)]
    for why in problems:
        print(why)
    print(
        f"{len(checked)} sources: {len(problems)} problems"
        + (f"; not checked, opt-in and not named: {', '.join(skipped)}" if skipped else "")
    )
    return 1 if problems else 0


def _registry_command(args: argparse.Namespace, reg) -> int:
    """``sync`` and ``check``, which read the registry and not a campaign's context."""
    # With a config, the registry is the campaign's: its launcher's packages are synced and checked too.
    config = {}
    if args.config:
        config = _config_file(args.config)
        if config is _UNREAD:
            return 2
    config = config or registry.env_config()
    sources, problems = registry.resolve(config, reg)
    standing = registry.by_default(sources, config)
    if args.cmd == _SYNC:
        return _sync(args, sources, problems, standing)
    return _check(sources, problems, standing)


def _list(ctx: search.Context) -> int:
    """``list``: the campaign's sources, each with its pin, trust, pages and chunks."""
    for x in ctx.sources:
        m = cache.current(x) or {}
        print(
            f"{x.id:<22} {x.trust:<15} {(m.get('pin') or 'not synced')[:12]:<12} "
            f"{m.get('pages', 0):>5} pages {m.get('chunks', 0):>6} chunks  {x.licence}"
        )
    return 0


def _lookup(args: argparse.Namespace, ctx: search.Context) -> int:
    """``find``, ``ask`` and ``get``: the verbs an agent calls, each within the iteration's budget."""
    try:
        if args.cmd == "find":
            r = search.find(ctx, args.query, k=args.k, within=search.Within(args.source or None, args.scope))
            print(json.dumps(r, indent=1) if args.json else search.render_find(r))
        elif args.cmd == "ask":
            from arbor.knowledge import ask

            r = ask.ask(ctx, args.query, ask.Asking(model=args.model), search.Within(args.source or None, args.scope))
            print(json.dumps(r, indent=1) if args.json else ask.render_ask(r))
            return 0 if r.get("answer") else 1
        else:
            r = search.get(ctx, args.citation)
            print(json.dumps(r, indent=1) if args.json else search.render_get(r))
    except search.Refused as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except ValueError as exc:
        # In the log too: what was tried and why it gave nothing. Until now only the turn that made the call knew.
        ctx.failed(args.cmd, args.citation if args.cmd == "get" else args.query, exc)
        print(f"knowledge {args.cmd}: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    reg = args.registry or registry.REGISTRY
    if args.cmd in (_SYNC, "check"):
        return _registry_command(args, reg)
    ctx = search.Context.from_env(args.config, reg)
    if args.cmd == "list":
        return _list(ctx)
    return _lookup(args, ctx)


if __name__ == "__main__":
    sys.exit(main())
