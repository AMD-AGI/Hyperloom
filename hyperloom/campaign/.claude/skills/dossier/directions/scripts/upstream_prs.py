#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Find upstream pull requests a campaign could test: for its model, and for the kernels its run spends time in.

  upstream_prs.py search --spec SPEC [--families F,...] [--repos R,...] [--budget-s S] [--since YYYY-MM-DD]
                         [--pages N] [--files N] [--env-reads N] [--limit N] [--json] [--out FILE]

  upstream_prs.py for-map MAP.json [...] --spec SPEC [--since D] [--line REPO:BASE...HEAD] [--budget-s S] [--json]

for-map gives each open direction the upstream work on its op: the PRs to adopt (ours, as they are), extend (ours,
another arch, shape or framework) or port (another vendor's), the PR the direction already holds, and with --line the
commits the image's own line has past the image. A direction's families are its `ops`, else the ones its title names.

  upstream_prs.py scope MAP.json [--out FILE]

scope says whose map a session's directions.json is: `campaign` (the campaign's own), `stretch` (a kernel stretch is
running: the file holds the lane's stages, with the campaign's map parked inside) or `lane` (a lane worker's, one
direction's stages). It prints the campaign's open directions, and --out writes the campaign's map. for-map and watch
read a stretch's file the same way, so they take the session's directions.json as it is.

  upstream_prs.py watch MAP.json [MAP.json ...] [--json]

watch reads each direction's `upstream` key ({repo, pr, commit}) and says what its PR did since that commit: moved
(commits on, or rebased past it), merged, closed, or out of draft.

  upstream_prs.py calibrate OUTCOMES.jsonl [...] [--json]

calibrate reads the outcomes of upstream directions already tested (the survey's `upstream/outcomes.jsonl`) and
gives, by class, the median of the served gain over the worth the survey priced it at: the factor the next survey's
worth is scaled by.

--repos keeps the spec's repo entries named, each by its repo, or repo@vendor for a `vendor:` entry
(vllm-project/vllm@other): a survey's searchers split the sources between them this way.

dossier:directions runs it once the map is ranked, for its high-ceiling directions only: --families names their op
families in rank order, so the top direction is searched first, and --budget-s stops the search there (the report
says how many queries it skipped). Without --families it sweeps the model and every family, which takes minutes.

SPEC is a YAML file the pack ships (knowledge/upstream-search.yaml):

    repos:                       # where to look; a qualifier keeps a broad repo to our platform, families limits it
      - {repo: ROCm/aiter}
      - {repo: vllm-project/vllm, qualifier: "rocm OR aiter OR amd"}
      - {repo: vllm-project/vllm, qualifier: "<their card and arch names>", vendor: other}   # the same framework, the
                                 # other vendor's work: its PRs are techniques to port
      - {repo: ROCm/rccl, families: [collectives]}
      - {repo: ROCm/ATOM, other_framework: true}   # another serving framework: its PRs are ports to make
      - {repo: sgl-project/sglang, other_framework: true}   # both vendors: a PR naming only theirs is a `port`
    model: [model-name, alias]   # a PR naming any of these is for this model (names only it: not a drafter family)
    arch:
      ours: [gfx950, mi355]      # a kernel PR naming only other archs needs porting
      other: [gfx942, mi300, gfx90a]
      other_vendor: [<their names>]   # the same, for another vendor's kernels: a technique to port
    kernels:                     # op family -> search terms (part 7's top kernels, part 9a's factor)
      mla-decode:
        terms: [mla decode, qseqlen, cprr]
        fits: [96 heads, qlen 5]     # the model's shapes for this op: a PR naming one applies without naming it
      model-op: {terms: [op_name], model_op: true}   # only this model has the op
      moe-fp4: [mxfp4 moe, a4w4]     # a bare list: terms, and only a PR naming the model applies
    shapes: [96 heads, qlen 5, tp8]  # our serving shapes: a PR naming them ranks higher
    portability:                 # optional: replaces PORTABILITY below, feature -> what it needs on our side
      in-switch-reduce: {terms: [<their names for it>], amd: "no in-switch reduction", carries: "no"}

A PR counts as about a term when its title names it or its body repeats it (BODY_REPEATS times). A PR about one
of our op families counts the model from a single body mention: a kernel PR names the model it was built for once,
in its benchmark. Only a PR that applies to the model is kept: one naming it, one on an op only it has
(`model_op`), or one on an op family naming one of that family's `fits`, the model's shapes for it. Each PR kept
lands in one class:

  model    names the model, on our arch or none named: test it as it is, if it applies to the image
  kernel   one of our op families on our arch (or no arch named): test it, or check its shapes fit ours
  adapt    the model or one of our op families, written only for another arch of ours, or in another serving
           framework on our platform: port the code, then measure
  port     the same, written only for another vendor: found by a `vendor:` entry, naming other_vendor terms, or
           needing their features (below), and naming neither our arch nor our platform (`arch.platform`, default
           rocm, amd, hip, aiter): port the technique, then measure

Every kept PR also lists what it needs that may not carry (`needs`): the features of PORTABILITY (or the spec's
`portability:`) it names, each with its AMD counterpart and whether it carries: `library` (an AMD library has
it), `rewrite` (the technique carries, the code does not), `numerics` (a format that differs: re-validate) or
`no` (hardware we do not have: only the idea around it can carry). A `port` that needs a `no` ranks lower.

Open PRs are searched always; --since adds PRs merged on or after that date (the image's build date), which the
pinned image does not have. --files N lists the files of each class's first N PRs, so the reader sees which
kernel each one touches. --env-reads N lists the environment variables each group's first N PRs add reads of
(os.getenv, os.environ, vLLM's envs.X, C getenv): a port declares each as a SWITCH or DEFAULT_ON up front, or the
gate refuses the KEEP for an undeclared read, vendored packages included. A package the port vendors is not in the
PR's diff: `upstream_prs.py env-reads DIR` lists the reads under its source tree.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from typing import NamedTuple

import yaml

CLASS_MODEL = "model"
CLASS_KERNEL = "kernel"
CLASS_ADAPT = "adapt"
CLASS_PORT = "port"
JSON_FLAG = "--json"
STORE_TRUE = "store_true"
_THREE = 3  # written once: each constant defined from it is three for a reason of its own
_THIRTY = 30  # the same, for thirty
#: An API call is tried again after a rate limit this many times, each after this wait.
GH_RETRIES = _THREE
RATE_LIMIT_WAIT_S = 30
#: A PR's score: what a kernel PR starts with, and what each fit of the spec adds.
SCORE_KERNEL_CLASS = _THREE
SCORE_PER_FIT = _THREE
#: Entries listed for a direction under each verdict (`for-map --per`), and rows for a group of a report
#: (`search --limit`).
PER_DIRECTION = _THREE
REPORT_ROWS = _THIRTY
#: Paths printed for an env read; the rest are counted.
ENV_PATHS_SHOWN = _THREE

CLASSES = (CLASS_MODEL, CLASS_KERNEL, CLASS_ADAPT, CLASS_PORT)
#: A model PR touching at least this many of the spec's families is listed first in a directed search's report.
WIDE = _THREE
SEARCH_PAUSE_S = 2.1
SEARCH_MAX_OPERATORS = 5
BODY_REPEATS = _THREE

# Words that name our platform without an arch (a spec's `arch.platform` replaces them).
PLATFORM = ["rocm", "amd", "hip", "aiter"]


def _portability(path: str | None = None) -> dict:
    """Another vendor's features a PR may lean on, and their counterpart on our platform: a table kept beside this
    script where the tree carries one, and empty where it does not. A spec's `portability:` replaces it."""
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "portability.json")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as table:
        return json.load(table)


PORTABILITY = _portability()


GH_TIMEOUT_S = 60  # one API call


def _gh(args: list[str]) -> object:
    for attempt in range(4):
        try:
            r = subprocess.run(["gh", "api", *args], capture_output=True, text=True, timeout=GH_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise SystemExit(f"gh api {' '.join(args)}: no answer in {GH_TIMEOUT_S} s")
        if r.returncode == 0:
            return json.loads(r.stdout)
        if "rate limit" in r.stderr.lower() and attempt < GH_RETRIES:
            time.sleep(RATE_LIMIT_WAIT_S)
            continue
        raise SystemExit(f"gh api {' '.join(args)}: {r.stderr.strip()}")
    raise SystemExit("gh api: rate limited")


def search(query: str, pages: int) -> list[dict]:
    """GitHub's best-match order, which ranks a title hit first; a broad repo returns thousands, so the pages cap
    what is read."""
    items = []
    for page in range(1, pages + 1):
        time.sleep(SEARCH_PAUSE_S)
        out = _gh(["-X", "GET", "search/issues", "-f", f"q={query}", "-f", "per_page=100", "-f", f"page={page}"])
        items += out.get("items", [])
        if len(items) >= out.get("total_count", 0):
            break
    return items


def _chunks(terms: list[str], qualifier: str) -> list[str]:
    """OR-groups of terms, each small enough for GitHub search's limit of five boolean operators per query."""
    room = max(1, SEARCH_MAX_OPERATORS + 1 - qualifier.count(" OR "))
    quoted = [f'"{t}"' if " " in t else t for t in terms]
    return [" OR ".join(quoted[i : i + room]) for i in range(0, len(quoted), room)]


def _count(text: str, term: str) -> int:
    return len(re.findall(r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])", text.lower()))


def _hits(title: str, body: str, terms: list[str]) -> list[str]:
    """Terms the PR is about: named in its title, or repeated in its body (a body's passing mention of a model
    it was also tested on is not what the PR is for)."""
    return [t for t in terms if _count(title, t) or _count(body, t) >= BODY_REPEATS]


def _family(value) -> dict:
    """A family's spec: a bare list of search terms, or {terms, fits, model_op}."""
    v = {"terms": value} if isinstance(value, list) else dict(value)
    return {"terms": v["terms"], "fits": v.get("fits") or [], "model_op": bool(v.get("model_op"))}


def needs(title: str, body: str, spec: dict) -> list[str]:
    """The portability features a PR names: one mention is enough, a dependency is often named once."""
    table = spec.get("portability") or PORTABILITY
    return [f for f, v in table.items() if any(_count(title, t) or _count(body, t) for t in v["terms"])]


class _Named(NamedTuple):
    """What a pull request's title and body name of a spec: our archs, our platform's words, another vendor's and
    every other arch, the portability features, each family's spec and the terms of it that are named, the
    families named, the model's terms, the shapes, and the fits of the named families."""

    ours: list
    platform: list
    other_vendor: list
    other: list
    need: list
    specs: dict
    kernels: dict
    families: list
    model: list
    shapes: list
    fits: list


class _Archs(NamedTuple):
    """The archs a PR names: ours, our platform's words, another vendor's, and every other arch."""

    ours: list
    platform: list
    other_vendor: list
    other: list


def _archs_named(title: str, body: str, arch: dict) -> _Archs:
    ours = _hits(title, body, arch.get("ours") or [])
    platform = _hits(title, body, arch.get("platform") or PLATFORM)
    other_vendor = _hits(title, body, arch.get("other_vendor") or [])
    other = _hits(title, body, arch.get("other") or []) + other_vendor
    return _Archs(ours, platform, other_vendor, other)


def _named(title: str, body: str, spec: dict) -> _Named:
    ours, platform, other_vendor, other = _archs_named(title, body, spec.get("arch") or {})
    need = needs(title, body, spec)
    specs = {f: _family(v) for f, v in (spec.get("kernels") or {}).items()}
    kernels = {f: _hits(title, body, v["terms"]) for f, v in specs.items()}
    families = [f for f, h in kernels.items() if h]
    model_terms = spec.get("model") or []
    model = _hits(title, body, model_terms) or ([t for t in model_terms if _count(body, t)] if families else [])
    shapes = [t for t in spec.get("shapes") or [] if _count(title, t) or _count(body, t)]
    fits = sorted({t for f in families for t in specs[f]["fits"] if _count(title, t) or _count(body, t)})
    return _Named(ours, platform, other_vendor, other, need, specs, kernels, families, model, shapes, fits)


def _theirs(title: str, named: _Named, arch: dict, vendor: str | None) -> bool:
    """Whose work it is: the title's vendor words first ([ROCm] is ours without a gfx number, an arch of theirs is
    theirs). Without them, the body: our arch named; else their arch or features (their PR's body can name ours,
    comparing); else a search of their work, unless our platform is named."""
    if any(_count(title, t) for t in (arch.get("ours") or []) + (arch.get("platform") or PLATFORM)):
        return False
    if any(_count(title, t) for t in arch.get("other_vendor") or []):
        return True
    return not named.ours and bool(named.other_vendor or named.need or (vendor and not named.platform))


def _class_of(title: str, named: _Named, theirs: bool, other_framework: bool) -> str | None:
    """The class of a PR that names the model, a model's op or a fit; None for one that is elsewhere (another
    framework, another vendor, another arch alone) and names neither the model nor a kernel term in its title."""
    elsewhere = other_framework or theirs or (bool(named.other) and not named.ours)
    if elsewhere:
        if not (named.model or any(_count(title, t) for f in named.families for t in named.kernels[f])):
            return None
        return CLASS_PORT if theirs else CLASS_ADAPT
    return CLASS_MODEL if named.model else CLASS_KERNEL


def classify(item: dict, spec: dict, other_framework: bool = False, vendor: str | None = None) -> dict | None:
    """The PR's class, or None when it is about nothing the spec names. vendor: the repo entry's `vendor:`, a
    search of another vendor's work in a repo we share."""
    title, body = item.get("title") or "", item.get("body") or ""
    named = _named(title, body, spec)
    families = named.families
    if not (named.model or any(named.specs[f]["model_op"] for f in families) or named.fits):
        return None
    theirs = _theirs(title, named, spec.get("arch") or {}, vendor)
    cls = _class_of(title, named, theirs, other_framework)
    if cls is None:
        return None
    merged = (item.get("pull_request") or {}).get("merged_at")
    return {
        "repo": item["repository_url"].split("/repos/", 1)[1],
        "number": item["number"],
        "title": title,
        "url": item["html_url"],
        "state": "merged" if merged else item["state"],
        "merged_at": merged,
        "updated": item["updated_at"][:10],
        "draft": bool(item.get("draft")),
        "class": cls,
        "families": families,
        "model_terms": named.model,
        "arch_ours": named.ours,
        "arch_other": named.other,
        "kernel_terms": sorted({t for f in families for t in named.kernels.get(f, [])}),
        "fits": named.fits,
        "shapes": named.shapes,
        "needs": named.need,
    }


def score(pr: dict, spec: dict | None = None) -> float:
    s = {"model": 6, "kernel": SCORE_KERNEL_CLASS, "adapt": 1, "port": 1}[pr["class"]]
    s += 2 * len(pr["kernel_terms"]) + len(pr["model_terms"]) + SCORE_PER_FIT * len(pr["fits"]) + len(pr["shapes"])
    s += 1 if pr["arch_ours"] else 0
    table = (spec or {}).get("portability") or PORTABILITY
    if pr["class"] == CLASS_PORT:
        s -= 2 * sum(1 for f in pr.get("needs", []) if table.get(f, {}).get("carries") == "no")
    return s - (2 if pr["draft"] else 0)


def _model_queries(spec: dict, states: list[str]) -> list[tuple[dict, str]]:
    """The model's own queries, repo by repo: only a sweep makes them."""
    out = []
    for r in spec["repos"]:
        base = f"repo:{r['repo']} is:pr"
        out += [(r, f"{base} {s} ({g})") for s in states for g in _chunks(spec.get("model") or [], "")]
    return out


def _family_queries(spec: dict, family: str, value, states: list[str]) -> list[tuple[dict, str]]:
    """One family's queries, across every repo that takes it. ``value``: the family's entry in the spec."""
    out = []
    for r in spec["repos"]:
        if r.get("families") and family not in r["families"]:
            continue
        base, qualifier = f"repo:{r['repo']} is:pr", r.get("qualifier") or ""
        scope = f" ({qualifier})" if qualifier else ""
        out += [(r, f"{base} {s} ({g}){scope}") for s in states for g in _chunks(_family(value)["terms"], qualifier)]
    return out


def _queries(spec: dict, since: str | None, families: list[str] | None) -> list[tuple[dict, str]]:
    """(repo, query) in search order: family by family, each across every repo, so a budget cuts the lowest-ranked
    family first. The model's own queries come only in a sweep: a direction's search wants its op's PRs."""
    kernels = spec.get("kernels") or {}
    unknown = [f for f in families or [] if f not in kernels]
    if unknown:
        raise SystemExit(f"families not in the spec: {', '.join(unknown)} (add them under kernels:)")
    states = ["is:open"] + ([f"is:merged merged:>={since}"] if since else [])
    out = []
    if not families:
        out += _model_queries(spec, states)
    for family in families or list(kernels):
        out += _family_queries(spec, family, kernels[family], states)
    return out


def repo_key(r: dict) -> str:
    return r["repo"] + (f"@{r['vendor']}" if r.get("vendor") else "")


def only_repos(spec: dict, keys: list[str]) -> dict:
    unknown = [k for k in keys if k not in {repo_key(r) for r in spec["repos"]}]
    if unknown:
        raise SystemExit(
            f"repos not in the spec: {', '.join(unknown)} (one of: {', '.join(repo_key(r) for r in spec['repos'])})"
        )
    return dict(spec, repos=[r for r in spec["repos"] if repo_key(r) in keys])


def collect(
    spec: dict, since: str | None, pages: int = 1, families: list[str] | None = None, budget_s: float | None = None
) -> tuple[list[dict], int]:
    """The PRs found, best first, and how many queries the budget skipped."""
    found: dict[tuple[str, int], dict] = {}
    queries = _queries(spec, since, families)
    start = time.monotonic()
    for i, (r, q) in enumerate(queries):
        if budget_s is not None and time.monotonic() - start > budget_s:
            return _ranked(found, families, spec), len(queries) - i
        for item in search(q, pages):
            pr = classify(item, spec, bool(r.get("other_framework")), r.get("vendor"))
            if pr is None or (families and not set(pr["families"]) & set(families)):
                continue
            key = (pr["repo"], pr["number"])
            if key in found:
                found[key]["families"] = sorted(set(found[key]["families"]) | set(pr["families"]))
                # One repo searched twice (ours, then the other vendor's): the PR's own words decide, not the search.
                if found[key]["class"] == CLASS_PORT and pr["class"] != CLASS_PORT:
                    found[key]["class"] = pr["class"]
            else:
                found[key] = pr
    return _ranked(found, families, spec), 0


def _ranked(found: dict, families: list[str] | None, spec: dict | None = None) -> list[dict]:
    prs = sorted(found.values(), key=lambda p: (-score(p, spec), p["repo"], -p["number"]))
    for p in prs:
        p["family"] = next((f for f in families or [] if f in p["families"]), None)
    return prs


def _groups(prs: list[dict], families: list[str] | None) -> list[tuple[str, list[dict]]]:
    """By the first selected family a PR is about, in rank order; a sweep groups by class."""
    heads = {
        "model": "For this model",
        "kernel": "Kernels we run, our arch",
        "adapt": "Adapt: another arch of ours, or another framework",
        "port": "Port: another vendor's technique",
    }
    if families:
        return [(f, [p for p in prs if p["family"] == f]) for f in families]
    return [(heads[c], [p for p in prs if p["class"] == c]) for c in CLASSES]


# Any spelling of os (os., __import__("os"). or a bare `environ` import), not a write (`environ["X"] = ...`).
ENV_READS = [
    re.compile(p)
    for p in (
        r"(?<!\w)getenv\(\s*[\"']([A-Z][A-Z0-9_]+)[\"']",
        r"(?<!\w)environ\.get\(\s*[\"']([A-Z][A-Z0-9_]+)[\"']",
        r"(?<!\w)environ\[\s*[\"']([A-Z][A-Z0-9_]+)[\"']\s*\](?!\s*=[^=])",
        r"(?<![\w.])envs\.([A-Z][A-Z0-9_]+)",
    )
]
#: Pages of 100 files read per PR: GitHub lists at most 3000 files of a pull request.
FILE_PAGES = _THIRTY


SOURCE_SUFFIXES = (".py", ".c", ".cc", ".cpp", ".cu", ".h", ".hpp")


def env_reads(patch: str, added_only: bool = True) -> list[str]:
    """The environment variables a diff's added lines read (every line's, with added_only False)."""
    found = set()
    for line in patch.splitlines():
        if not added_only or (line.startswith("+") and not line.startswith("+++")):
            for pattern in ENV_READS:
                found.update(pattern.findall(line))
    return sorted(found)


def _reads_of(path: str) -> list[str]:
    """The environment variables a source file reads, on any of its lines."""
    with open(path, errors="replace") as f:
        return env_reads(f.read(), added_only=False)


def env_reads_in_tree(root: str) -> dict[str, list[str]]:
    """Variable -> the source files under root that read it: for a package a port vendors, whose reads the PR's
    own diff does not show."""
    import os

    found: dict[str, list[str]] = {}
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", ".git", "build"))
        for n in sorted(names):
            if n.endswith(SOURCE_SUFFIXES):
                path = os.path.join(d, n)
                for var in _reads_of(path):
                    found.setdefault(var, []).append(os.path.relpath(path, root))
    return dict(sorted(found.items()))


def _pr_files(repo: str, number: int) -> list[dict]:
    files = []
    for page in range(1, FILE_PAGES + 1):
        batch = _gh([f"repos/{repo}/pulls/{number}/files", "-f", "per_page=100", "-f", f"page={page}", "-X", "GET"])
        files += batch
        if len(batch) < 100:
            break
    return files


def add_files(prs: list[dict], n: int, families: list[str] | None = None, env_n: int = 0) -> None:
    """The files of each group's first n PRs and the env reads of its first env_n; a file GitHub gives no patch
    for (binary, or too large) adds none."""
    for _, rows in _groups(prs, families):
        for i, pr in enumerate(rows[: max(n, env_n)]):
            files = _pr_files(pr["repo"], pr["number"])
            if i < n:
                pr["files"] = [f["filename"] for f in files]
            if i < env_n:
                pr["env_reads"] = env_reads("\n".join(f.get("patch") or "" for f in files))


class Searched(NamedTuple):
    """How the pull requests of a report were searched: merged since when (None: open ones alone), for which
    families in rank order (None: a sweep), and how many queries the budget skipped."""

    since: str | None
    families: list[str] | None = None
    skipped: int = 0


def _report_row(p: dict, table: dict, env: bool) -> str:
    """One pull request's row of a group's table."""
    matched = ", ".join(p["model_terms"] + p["fits"] + p["kernel_terms"] + p["arch_ours"] + p["arch_other"])
    files = ", ".join(f"`{f.rsplit('/', 1)[-1]}`" for f in p.get("files", [])[:4])
    more = len(p.get("files", [])) - 4
    files += f" +{more}" if more > 0 else ""
    state = p["state"] + (" (draft)" if p["draft"] else "")
    title = p["title"].replace("|", "/")
    need = ", ".join(f"{f} ({table[f]['carries']})" for f in p.get("needs", []) if f in table)
    reads = ", ".join(f"`{v}`" for v in p.get("env_reads", [])) or ("none" if "env_reads" in p else "-")
    return (
        f"| [{p['repo']}#{p['number']}]({p['url']}) {title} | {p['class']} | {state} | {p['updated']} | "
        f"{', '.join(p['families']) or '-'} | {matched or '-'} | {need or '-'} | {files or '-'} |"
        + (f" {reads} |" if env else "")
    )


def _group_head(head: str, total: int, limit: int) -> list[str]:
    """A group's heading: its name, how many pull requests it has and how many of them are shown."""
    lines = [f"## {head} ({total}{f', first {limit}' if total > limit else ''})", ""]
    if head.startswith("For this model, across"):
        lines += [
            (
                "Each names the model and touches several of the spec's op families: a bring-up or a stack of "
                "routes for this model, often the largest lead. Each is listed again under its first family."
            ),
            "",
        ]
    return lines


def _wide(prs: list[dict], spec: dict) -> list[dict]:
    """The pull requests that name the model across WIDE or more families: the widest first, then the best. It
    counts and compares; it words nothing."""
    return sorted(
        (p for p in prs if p["class"] == CLASS_MODEL and len(p["families"]) >= WIDE),
        key=lambda p: (-len(p["families"]), -score(p, spec)),
    )


def _table_head(env: bool) -> list[str]:
    """The two lines that begin a group's table. ``env``: whether any PR has env reads."""
    return [
        "| PR | class | state | updated | families | matched | needs | files |" + (" env reads |" if env else ""),
        "|---|---|---|---|---|---|---|---|" + ("---|" if env else ""),
    ]


def report(prs: list[dict], spec: dict, searched: Searched, limit: int) -> str:
    since, families, skipped = searched
    table = spec.get("portability") or PORTABILITY
    lines = [
        "# Upstream pull requests to test",
        "",
        f"Repos: {', '.join(r['repo'] + (f' ({v})' if (v := r.get('vendor')) else '') for r in spec['repos'])}. Open PRs"
        + (f", and PRs merged since {since} (not in the image)" if since else "")
        + "."
        + (f" Families, in rank order: {', '.join(families)}." if families else ""),
        "",
    ]
    if skipped:
        lines += [
            f"**The budget stopped the search with {skipped} queries left:** the last families listed are "
            "partly or not searched.",
            "",
        ]
    groups = _groups(prs, families)
    wide = _wide(prs, spec)
    if families and wide:
        groups = [(f"For this model, across {WIDE} or more families", wide)] + groups
    for head, rows in groups:
        env = any("env_reads" in p for p in prs)
        lines += _group_head(head, len(rows), limit)
        shown = rows[:limit]
        if not shown:
            lines += ["None found.", ""]
            continue
        lines += _table_head(env)
        # A loop here and no comprehension, and no function between: a row words what GitHub gave, so it is worded
        # one function below the report, as near the command as it was.
        for p in shown:
            lines.append(_report_row(p, table, env))
        lines.append("")
    named = sorted({f for p in prs for f in p.get("needs", []) if f in table})
    if named:
        lines += ["## What the kept PRs need, on our side", "", "| feature | carries | on our side |", "|---|---|---|"]
        lines += [f"| {f} | {table[f]['carries']} | {table[f]['amd']} |" for f in named]
        lines.append("")
    return "\n".join(lines)


def _try(args: list[str]) -> object | None:
    try:
        return _gh(args)
    except SystemExit:
        return None


def _upstream_directions(paths: list[str]):
    """Each map direction with an ``upstream`` key, once: the direction, its PR's repo and number, and the commit
    it tested."""
    seen = set()
    for path in paths:
        with open(path) as f:
            doc = json.load(f)
        inner = campaign_map(doc)  # a stretch's file: the lane's items, then the parked map's
        docs = [doc] if inner is doc or inner is None else [doc, inner]
        for d in [d for part in docs for d in (part.get("directions") if isinstance(part, dict) else part) or []]:
            up = d.get("upstream") if isinstance(d, dict) else None
            if not isinstance(up, dict) or not up.get("repo") or not str(up.get("pr") or "").isdigit():
                continue
            repo, number, tested = up["repo"], int(up["pr"]), str(up.get("commit") or "")
            if (repo, number, tested) in seen:
                continue
            seen.add((repo, number, tested))
            yield d, repo, number, tested


def _moved_since(repo: str, number: int, tested: str) -> str:
    """How far a PR's head is past the commit that was tested. The PR's own commits: a compare would count what a
    merge of main into the branch brought."""
    own = [
        c["sha"]
        for page in _try(["--paginate", "--slurp", f"repos/{repo}/pulls/{number}/commits?per_page=100"]) or []
        for c in page
        if isinstance(c, dict) and c.get("sha")
    ]
    at = next((i for i, sha in enumerate(own) if sha.startswith(tested)), None)
    return "moved since tested: " + (
        f"{len(own) - 1 - at} of its commits on" if at is not None else "rebased or force-pushed past the tested commit"
    )


def _out_of_draft(pr: dict, repo: str, number: int, tested: str) -> str | None:
    """The line for a PR that left draft after the tested commit was made, or None."""
    stamp = (
        (_try([f"repos/{repo}/commits/{tested}"]) or {}).get("commit", {}).get("committer", {}).get("date")
        if tested
        else None
    )
    pages = _try(["--paginate", "--slurp", f"repos/{repo}/issues/{number}/timeline?per_page=100"]) or []
    ready = [
        e["created_at"]
        for page in pages
        for e in page
        if isinstance(e, dict) and e.get("event") == "ready_for_review" and e.get("created_at")
    ]
    if not pr.get("draft") and ready and (not stamp or max(ready) > stamp):
        return f"out of draft {max(ready)[:10]}, after the tested commit was made"
    return None


def _watch_row(d: dict, repo: str, number: int, tested: str) -> dict:
    """One direction's row: its PR now, and what changed since the commit it tested."""
    pr = _gh([f"repos/{repo}/pulls/{number}"])
    head = pr["head"]["sha"]
    row = {
        "id": d.get("id"),
        "status": d.get("status"),
        "repo": repo,
        "pr": number,
        "tested": tested[:12],
        "head": head[:12],
        "state": "merged" if pr.get("merged") else pr["state"] + (" draft" if pr.get("draft") else ""),
        "changes": [],
    }
    if tested and not head.startswith(tested) and not tested.startswith(head):
        row["changes"].append(_moved_since(repo, number, tested))
    if pr.get("merged"):
        row["changes"].append(f"merged {str(pr.get('merged_at'))[:10]} as {str(pr.get('merge_commit_sha'))[:12]}")
    elif pr["state"] == "closed":
        row["changes"].append("closed unmerged")
    left_draft = _out_of_draft(pr, repo, number, tested)
    if left_draft:
        row["changes"].append(left_draft)
    return row


def watch(paths: list[str]) -> list[dict]:
    """Each map direction with an ``upstream`` key, against its PR now: what changed since the commit it tested."""
    return [_watch_row(d, repo, number, tested) for d, repo, number, tested in _upstream_directions(paths)]


def watch_report(rows: list[dict]) -> str:
    moved = [r for r in rows if r["changes"]]
    lines = [
        f"# Upstream PRs the map tested: {len(moved)} of {len(rows)} changed since",
        "",
        "| Direction | Status | PR | State | Tested | Head | Since the test |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: not r["changes"]):
        lines.append(
            f"| {r['id']} | {r['status']} | {r['repo']}#{r['pr']} | {r['state']} | `{r['tested'][:7]}` | "
            f"`{r['head'][:7]}` | {'; '.join(r['changes']) or 'unchanged'} |"
        )
    return "\n".join(lines) + "\n"


#: What a direction does with a PR of each class: take it as it is, finish it for our arch, shapes or framework, or
#: rebuild another vendor's technique.
VERDICT = {"model": "adopt", "kernel": "adopt", "adapt": "extend", "port": "port"}
#: Words of a family's name too common in a direction's title to place it (``mla-decode`` is placed by ``mla``).
NAME_WORDS_SKIPPED = {"decode", "prefill", "fp4", "fp8", "res", "attn", "mixed", "parallel", "sparse"}
OPEN = {"open", "active", "", None}


def campaign_map(doc):
    """The campaign's own map in a map file's document, or None for a lane worker's map (one direction's stages).

    While a kernel stretch runs (``policy.kernel_lane: turns``) the session's directions.json is the lane's map with
    the campaign's parked inside (arbor/stretch/ ``campaign_map``): that parked map is the one to survey."""
    if isinstance(doc, dict) and doc.get("scope") == "lane":
        parked = doc.get("parked")
        inner = parked.get("map") if isinstance(parked, dict) else None
        return inner if isinstance(inner, (dict, list)) else None
    return doc


def scope(doc) -> dict:
    """Whose map ``doc`` is (``campaign``, ``stretch`` or ``lane``), with the campaign's map and its open directions."""
    inner = campaign_map(doc)
    kind = "campaign" if inner is doc else "lane" if inner is None else "stretch"
    dirs = ((inner.get("directions") if isinstance(inner, dict) else inner) or []) if inner is not None else []
    return {
        "scope": kind,
        "rewrite": doc["parked"].get("rewrite") if kind == "stretch" else None,
        "map": inner,
        "open": [d.get("id") for d in dirs if isinstance(d, dict) and d.get("status") in OPEN],
    }


def direction_families(d: dict, spec: dict) -> list[str]:
    """The spec's op families a direction is about: its ``ops``, else the ones its id and title name (a family's
    term, or a distinctive word of its name)."""
    kernels = spec.get("kernels") or {}
    if d.get("ops"):
        return [f for f in d["ops"] if f in kernels]
    raw = f"{d.get('id', '')} {d.get('title', '')}"
    text = f"{raw} {re.sub(r'[-_]', ' ', raw)}"
    return [
        f
        for f, v in kernels.items()
        if any(_count(text, t) for t in _family(v)["terms"])
        or any(_count(text, w) for w in f.split("-") if len(w) > 2 and w not in NAME_WORDS_SKIPPED)
    ]


def line_commits(spec_line: str) -> list[dict]:
    """The commits an image's line has past the image: REPO:BASE...HEAD, by the GitHub compare."""
    repo, span = spec_line.split(":", 1)
    got = _gh([f"repos/{repo}/compare/{span}"])
    return [
        {"repo": repo, "sha": c["sha"], "title": c["commit"]["message"].split("\n", 1)[0]}
        for c in got.get("commits") or []
        if len(c.get("parents") or []) < 2
    ]


def _open_directions(maps: list[str]) -> list[dict]:
    """The open directions of the campaign's map in each file, each once."""
    directions, seen = [], set()
    for path in maps:
        with open(path) as f:
            doc = campaign_map(json.load(f))
        if doc is None:
            continue  # a lane's items are one direction's stages
        for d in (doc.get("directions") if isinstance(doc, dict) else doc) or []:
            if isinstance(d, dict) and d.get("status") in OPEN and d.get("id") not in seen:
                seen.add(d.get("id"))
                directions.append(d)
    return directions


def _direction_row(d: dict, fams: list[str], prs: list[dict], per: int) -> dict:
    """An open direction with the PRs on its families, by what to do with each, at most ``per`` of a kind; the PR
    the direction is already on is left out."""
    up = d.get("upstream") or {}
    on_it = (up.get("repo"), int(up["pr"])) if str(up.get("pr") or "").isdigit() else None
    row = {
        "id": d["id"],
        "title": d.get("title", ""),
        "families": fams,
        "on_it": f"{on_it[0]}#{on_it[1]}" if on_it else None,
        **{v: [] for v in dict.fromkeys(VERDICT.values())},
    }
    for p in prs:
        if set(p["families"]) & set(fams) and (p["repo"], p["number"]) != on_it:
            bucket = row[VERDICT[p["class"]]]
            if len(bucket) < per:
                bucket.append(p)
    return row


def _line_commits_for(fams: list[str], commits: list[dict] | None, specs: dict, per: int) -> list[dict]:
    """The image line's commits whose title names a term of the families, or a distinctive word of their names."""
    return [
        c
        for c in commits or []
        if any(_count(c["title"], t) for f in fams for t in specs[f]["terms"])
        or any(_count(c["title"], w) for f in fams for w in f.split("-") if len(w) > 2 and w not in NAME_WORDS_SKIPPED)
    ][:per]


def for_map(
    spec: dict, maps: list[str], prs: list[dict], commits: list[dict] | None = None, per: int = PER_DIRECTION
) -> dict:
    """Each open direction with the upstream work on its op: the PRs to adopt, extend or port, and the image line's
    newer commits. ``prs``: ``collect``'s, over the directions' families."""
    directions = _open_directions(maps)
    specs = {f: _family(v) for f, v in (spec.get("kernels") or {}).items()}
    rows, unplaced = [], []
    for d in directions:
        fams = direction_families(d, spec)
        if not fams:
            unplaced.append(d)
            continue
        row = _direction_row(d, fams, prs, per)
        row["line"] = _line_commits_for(fams, commits, specs, per)
        rows.append(row)
    return {
        "directions": rows,
        "unplaced": [{"id": d["id"], "title": d.get("title", ""), "upstream": d.get("upstream")} for d in unplaced],
    }


def for_map_report(found: dict) -> str:
    def cell(prs):
        return (
            "<br>".join(
                f"{p['repo'].split('/')[-1]}#{p['number']} ({p['state']}{', draft' if p['draft'] else ''})"
                f" {p['title'][:60]}"
                for p in prs
            )
            or "-"
        )

    lines = [
        "# Upstream for each open direction",
        "",
        (
            "Adopt: our platform's PR, test it as it is. Extend: ours for another arch, shape or framework, finish "
            "it. Port: another vendor's technique, rebuild it and price it by what it gained there. "
            "Image line: commits the image's own line has past the image, a rebase to take them."
        ),
        "",
        "| Direction | Families | Already on it | Adopt | Extend | Port | Image line |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in found["directions"]:
        line = "<br>".join(f"`{c['sha'][:9]}` {c['title'][:70]}" for c in r["line"]) or "-"
        lines.append(
            f"| {r['id']} | {', '.join(r['families'])} | {r['on_it'] or '-'} | {cell(r['adopt'])} | "
            f"{cell(r['extend'])} | {cell(r['port'])} | {line} |"
        )
    if found["unplaced"]:
        lines += [
            "",
            (
                "No family of the spec names these: add one under `kernels:` with the op's terms, or search "
                "the title's terms by hand."
            ),
            "",
        ]
        lines += [
            f"- {d['id']}: {d['title'][:140]}"
            + (f" (holds {d['upstream']['repo']}#{d['upstream']['pr']})" if d.get("upstream") else "")
            for d in found["unplaced"]
        ]
    return "\n".join(lines) + "\n"


#: Outcomes a class needs before its own realization is used, else the all-class one; under it overall, none.
CALIBRATE_MIN = _THREE


def _median(xs: list[float]) -> float | None:
    xs = sorted(xs)
    return None if not xs else xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2


def calibrate(paths: list[str]) -> dict:
    """What tested upstream PRs realized, by class, from outcome rows (JSON lines: repo, pr, route, class, claimed,
    bench, worth, served, iteration, verdict; gains in %). ``realization`` is the served gain over the survey's
    worth, a loss counted as 0; ``holds`` our microbenchmark's saving over the PR's claim."""
    rows = []
    for path in paths:
        with open(path) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    rows = list({(r.get("repo"), r.get("pr"), r.get("route")): r for r in rows}.values())

    def ratios(group: list[dict]) -> dict:
        real = [
            max(0.0, float(r["served"])) / float(r["worth"])
            for r in group
            if r.get("served") is not None and r.get("worth")
        ]
        holds = [
            float(r["bench"]) / float(r["claimed"]) for r in group if r.get("bench") is not None and r.get("claimed")
        ]
        return {"n": len(real), "realization": _median(real), "holds": _median(holds), "n_bench": len(holds)}

    out = {"all": ratios(rows)}
    for cls in CLASSES:
        group = [r for r in rows if r.get("class") == cls]
        if group:
            out[cls] = ratios(group)
    for cls, got in out.items():
        source = cls if got["n"] >= CALIBRATE_MIN else "all" if out["all"]["n"] >= CALIBRATE_MIN else None
        got["factor"] = out[source]["realization"] if source else None
        got["from"] = source
    return out


def calibrate_report(cal: dict) -> str:
    def f(v):
        return "-" if v is None else f"{v:.2f}"

    lines = [
        "# What tested upstream PRs realized",
        "",
        "| Class | Outcomes | Served / worth (median) | Our bench / claim (median) | Factor for worth |",
        "|---|---|---|---|---|",
    ]
    for cls, got in cal.items():
        factor = (
            (
                f"{got['factor']:.2f}"
                + ("" if got["from"] == cls else f" (all classes: under {CALIBRATE_MIN} outcomes of its own)")
            )
            if got["factor"] is not None
            else f"none: under {CALIBRATE_MIN} outcomes"
        )
        lines.append(
            f"| {cls} | {got['n']} | {f(got['realization'])} | {f(got['holds'])} ({got['n_bench']}) | {factor} |"
        )
    return "\n".join(lines) + "\n"


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--spec", required=True)
    s.add_argument("--families", help="comma-separated op families from the spec, in the map's rank order")
    s.add_argument("--repos", help="comma-separated spec repos to search (repo, or repo@vendor), default all")
    s.add_argument("--budget-s", type=float, help="stop issuing queries after this many seconds")
    s.add_argument("--since", help="also PRs merged on or after this date (YYYY-MM-DD): the image's build date")
    s.add_argument("--files", type=int, default=0, help="list the files of each group's first N PRs")
    s.add_argument("--env-reads", type=int, default=0, help="list the env reads each group's first N PRs add")
    s.add_argument("--pages", type=int, default=1, help="result pages of 100 read per query")
    s.add_argument("--limit", type=int, default=REPORT_ROWS, help="rows per group in the report (the JSON has all)")
    s.add_argument(JSON_FLAG, action=STORE_TRUE)
    s.add_argument("--out")
    e = sub.add_parser("env-reads", help="the env reads under a source tree (a package a port vendors)")
    e.add_argument("path")
    w = sub.add_parser("watch", help="the map's upstream directions against their PRs now")
    w.add_argument("maps", nargs="+", help="directions.json files (the session's, and parked maps)")
    w.add_argument(JSON_FLAG, action=STORE_TRUE)
    fm = sub.add_parser("for-map", help="each open direction with the PRs to adopt, extend or port")
    fm.add_argument("maps", nargs="+")
    fm.add_argument("--spec", required=True)
    fm.add_argument("--since", help="also PRs merged on or after this date: the image's build date")
    fm.add_argument("--budget-s", type=float)
    fm.add_argument(
        "--line",
        action="append",
        default=[],
        help="REPO:BASE...HEAD, the image's line past the image (vllm-project/vllm:<image commit>...<line's branch>)",
    )
    fm.add_argument("--per", type=int, default=PER_DIRECTION)
    fm.add_argument(JSON_FLAG, action=STORE_TRUE)
    c = sub.add_parser("calibrate", help="what tested upstream PRs realized, from outcomes.jsonl files")
    c.add_argument("outcomes", nargs="+")
    c.add_argument(JSON_FLAG, action=STORE_TRUE)
    sc = sub.add_parser("scope", help="whose map a directions.json is: the campaign's, a stretch's or a lane's")
    sc.add_argument("map")
    sc.add_argument("--out", help="write the campaign's map here (nothing for a lane's)")
    return ap


def _cmd_scope(a: argparse.Namespace) -> int:
    with open(a.map) as f:
        found = scope(json.load(f))
    print(
        f"scope: {found['scope']}"
        + {
            "campaign": "",
            "lane": " (a lane worker's map: one direction's stages)",
            "stretch": f" (a kernel stretch on {found['rewrite']}; the campaign's map is parked in this file)",
        }[found["scope"]]
    )
    if found["map"] is not None:
        print("open: " + (", ".join(str(i) for i in found["open"]) or "none"))
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out, "w") as f:
                json.dump(found["map"], f, indent=1)
            print(f"map: {a.out}")
    return 0


def _cmd_for_map(a: argparse.Namespace) -> int:
    with open(a.spec) as f:
        spec = yaml.safe_load(f)
    fams = []
    for path in a.maps:
        with open(path) as f:
            doc = campaign_map(json.load(f))
        if doc is None:
            continue
        for d in (doc.get("directions") if isinstance(doc, dict) else doc) or []:
            if isinstance(d, dict) and d.get("status") in OPEN:
                fams += [x for x in direction_families(d, spec) if x not in fams]
    prs, skipped = collect(spec, a.since, 1, fams, a.budget_s) if fams else ([], 0)
    found = for_map(spec, a.maps, prs, [c for line in a.line for c in line_commits(line)], a.per)
    found["skipped_queries"] = skipped
    print(
        json.dumps(found, indent=1, default=str)
        if a.json
        else for_map_report(found)
        + (f"\nThe budget skipped {skipped} queries: the lowest-ranked families are short.\n" if skipped else "")
    )
    return 0


def _cmd_search(a: argparse.Namespace) -> int:
    with open(a.spec) as f:
        spec = yaml.safe_load(f)
    if a.repos:
        spec = only_repos(spec, [r.strip() for r in a.repos.split(",") if r.strip()])
    families = [f.strip() for f in a.families.split(",") if f.strip()] if a.families else None
    prs, skipped = collect(spec, a.since, a.pages, families, a.budget_s)
    add_files(prs, a.files, families, a.env_reads)
    text = (
        json.dumps({"families": families, "skipped_queries": skipped, "prs": prs}, indent=1)
        if a.json
        else report(prs, spec, Searched(a.since, families, skipped), a.limit)
    )
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


def main() -> int:
    a = _parser().parse_args()
    if a.cmd == "scope":
        return _cmd_scope(a)
    if a.cmd == "for-map":
        return _cmd_for_map(a)
    if a.cmd == "calibrate":
        cal = calibrate(a.outcomes)
        print(json.dumps(cal, indent=1) if a.json else calibrate_report(cal))
        return 0
    if a.cmd == "watch":
        rows = watch(a.maps)
        print(json.dumps(rows, indent=1) if a.json else watch_report(rows))
        return 0
    if a.cmd == "env-reads":
        for var, paths in env_reads_in_tree(a.path).items():
            print(
                f"{var}  {', '.join(paths[:ENV_PATHS_SHOWN])}"
                f"{f' +{len(paths) - ENV_PATHS_SHOWN}' if len(paths) > ENV_PATHS_SHOWN else ''}"
            )
        return 0
    return _cmd_search(a)


if __name__ == "__main__":
    sys.exit(main())
