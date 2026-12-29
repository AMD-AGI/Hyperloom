#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What upstream AITER has that the image's AITER lacks: new and changed kernel files, for the op families a campaign
spends time in.

  aiter_new_kernels.py manifest --site-packages DIR [--out FILE]
  aiter_new_kernels.py diff --manifest FILE --spec SPEC [--cache DIR] [--ref REF] [--since YYYY-MM-DD]
                            [--families F,...] [--limit N] [--json] [--out FILE]

An image's AITER is often built from an untagged commit, sometimes with patches (its `aiter_source` commit need not
be a ROCm/aiter release), so the comparison is by file contents, not by commit:
- `manifest` runs in the image (Python only, no git) and records the git blob id of every file its AITER installed
  under the scope below;
- `diff` runs where git reaches GitHub. It keeps a blobless clone of ROCm/aiter in --cache (trees and commits only,
  seconds to fetch) and compares the image's blob ids to upstream's tree at --ref.

Scope: aiter/ (the Python ops, Triton and FlyDSL kernels, tuned tables under aiter/configs), hsa/ (prebuilt assembly
kernels) and csrc/ (HIP and CK sources). The image installs hsa/ and csrc/ under aiter_meta/. Each upstream file is
  new      upstream has it, the image does not
  changed  both have it and the contents differ: upstream moved on, or the image carries a patch
  same     the image has upstream's file
A new kernel arrives as one commit that adds many files, so the report's rows are commits: those since --since
(default 90 days back) that brought a new or changed file. A commit is kept when its subject or its files match a
spec family's terms, or its subject names the model (`model:`); the spec is upstream_prs.py's. Its arch is ours when a
file sits under or names one of `arch.ours`, another's when only `arch.other` match, and none otherwise.
Changed files no commit since --since explains are listed apart: an older change, or the image's own patch.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
from typing import NamedTuple

import yaml

STATUS_NEW = "new"
STATUS_CHANGED = "changed"

REPO_URL = "https://github.com/ROCm/aiter"
# installed directory, relative to site-packages -> its path in the repository
LAYOUT = {"aiter": "aiter", "aiter_meta/hsa": "hsa", "aiter_meta/csrc": "csrc"}
SCOPE = tuple(LAYOUT.values())
SKIP_DIRS = {"__pycache__", "jit_build", "build"}
SKIP_SUFFIXES = (".pyc", ".so", ".o", ".lock")
DEFAULT_SINCE_DAYS = 90


def today() -> datetime.date:
    """Today's date in this host's time zone, from a clock that knows its zone."""
    return datetime.datetime.now(datetime.timezone.utc).astimezone().date()


def blob_id(data: bytes) -> str:
    """The id git gives a file's contents (git hash-object)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def manifest(site: str) -> dict:
    files = {}
    for inst, repo in LAYOUT.items():
        root = os.path.join(site, inst)
        for d, dirs, names in os.walk(root):
            dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
            for n in sorted(names):
                if n.endswith(SKIP_SUFFIXES):
                    continue
                p = os.path.join(d, n)
                if os.path.islink(p) or not os.path.isfile(p):
                    continue
                with open(p, "rb") as f:
                    files[repo + "/" + os.path.relpath(p, root).replace(os.sep, "/")] = blob_id(f.read())
    return {"site_packages": site, "written": today().isoformat(), "files": files}


GIT_TIMEOUT_S = 600  # a blobless clone or fetch of ROCm/aiter, or a local read of it


def _run_git(argv: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=GIT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"{' '.join(argv)}: not done in {GIT_TIMEOUT_S} s")


def _git(cache: str, *args: str) -> str:
    r = _run_git(["git", "-C", cache, *args])
    if r.returncode:
        raise SystemExit(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def ensure_clone(cache: str, ref: str) -> None:
    if not os.path.isdir(cache):
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        r = _run_git(["git", "clone", "--bare", "--filter=blob:none", "-q", REPO_URL, cache])
        if r.returncode:
            raise SystemExit(f"git clone {REPO_URL}: {r.stderr.strip()}")
    _git(cache, "fetch", "-q", "--filter=blob:none", "origin", f"+refs/heads/{ref}:refs/heads/{ref}")


def upstream_tree(cache: str, ref: str) -> dict:
    out = {}
    for line in _git(cache, "ls-tree", "-r", "--full-tree", ref, "--", *SCOPE).splitlines():
        meta, path = line.split("\t", 1)
        _, kind, sha = meta.split()
        if kind == "blob" and not path.endswith(SKIP_SUFFIXES) and not set(path.split("/")) & SKIP_DIRS:
            out[path] = sha
    return out


def commits_since(cache: str, ref: str, since: str) -> list[dict]:
    """Newest first: each commit's id, date, subject and in-scope files with their status (A, M, D)."""
    text = _git(
        cache,
        "log",
        ref,
        f"--since={since}",
        "--no-renames",
        "--name-status",
        "--format=%x00%H%x09%cs%x09%s",
        "--",
        *SCOPE,
    )
    out = []
    for chunk in text.split("\0")[1:]:
        head, *rest = chunk.strip("\n").split("\n")
        sha, date, subject = head.split("\t", 2)
        files = [tuple(x.split("\t", 1)) for x in rest if "\t" in x]
        out.append({"sha": sha, "date": date, "subject": subject, "files": files})
    return out


def compare(upstream: dict, image: dict) -> dict:
    return {
        p: (STATUS_NEW if p not in image else "same" if image[p] == sha else STATUS_CHANGED)
        for p, sha in upstream.items()
    }


def _pattern(term: str) -> re.Pattern:
    """A term in a subject or a path: its words joined by any of space, _, - or /, digits allowed after it
    (qseqlen matches mla_a8w8_qseqlen4)."""
    words = [re.escape(w) for w in re.split(r"[\s_\-/]+", term.lower()) if w]
    return re.compile(r"(?<![a-z0-9])" + r"[\s_\-/]*".join(words) + r"(?![a-z])")


def _families(spec: dict) -> dict:
    out = {}
    for f, v in (spec.get("kernels") or {}).items():
        terms = v if isinstance(v, list) else v["terms"]
        out[f] = [_pattern(t) for t in terms]
    return out


def _arch(paths: list[str], subject: str, spec: dict) -> str:
    """The subject's arch when it names one (a fix for one arch can edit a file under another's folder), else the
    files'."""
    arch = spec.get("arch") or {}
    for text in (subject.lower(), " ".join(paths).lower()):
        if any(_pattern(t).search(text) for t in arch.get("ours") or []):
            return "ours"
        if any(_pattern(t).search(text) for t in arch.get("other") or []):
            return "other"
    return "none"


def rows(commits: list[dict], status: dict, spec: dict, families: list[str] | None = None) -> tuple[list[dict], dict]:
    """The commits that bring something the image lacks, each with the families it matches; and, by top-level
    directory, how many such commits matched no family."""
    fams = _families(spec)
    order = families or list(fams)
    model = [_pattern(t) for t in spec.get("model") or []]
    kept, unmatched = [], {}
    for c in commits:
        lacks = [(s, p) for s, p in c["files"] if s in ("A", "M") and status.get(p) in (STATUS_NEW, STATUS_CHANGED)]
        if not lacks:
            continue
        paths = [p for _, p in lacks]
        text = (c["subject"] + " " + " ".join(paths)).lower()
        hit = [f for f in order if f in fams and any(r.search(text) for r in fams[f])]
        names_model = any(r.search(c["subject"].lower()) for r in model)
        if not hit and not names_model:
            top = paths[0].split("/", 1)[0]
            unmatched[top] = unmatched.get(top, 0) + 1
            continue
        kept.append(_kept_row(c, paths, (hit, names_model), status, spec))
    rank = {"ours": 0, "none": 1, "other": 2}
    kept.sort(key=lambda r: r["date"], reverse=True)
    kept.sort(key=lambda r: (not r["model"], rank[r["arch"]]))
    return kept, unmatched


def _kept_row(c: dict, paths: list[str], matched: tuple[list[str], bool], status: dict, spec: dict) -> dict:
    """The row of a commit that is kept. ``paths``: its files the image lacks; ``matched``: the families it
    matches, and whether its subject names the model."""
    hit, names_model = matched
    pr = re.search(r"\(#(\d+)\)\s*$", c["subject"])
    return {
        "sha": c["sha"][:10],
        "date": c["date"],
        "subject": c["subject"],
        "pr": f"{REPO_URL}/pull/{pr.group(1)}" if pr else None,
        "families": hit,
        "model": names_model,
        "arch": _arch(paths, c["subject"], spec),
        "new": sum(1 for p in paths if status[p] == STATUS_NEW),
        "changed": sum(1 for p in paths if status[p] == STATUS_CHANGED),
        "files": paths,
    }


class Findings(NamedTuple):
    """What a comparison found: the commits kept (:func:`rows`), how many commits matched no family, by top-level
    directory, and the changed files no commit explains (:func:`unexplained`)."""

    kept: list[dict]
    unmatched: dict
    odd: list[str]


def unexplained(commits: list[dict], status: dict, spec: dict) -> list[str]:
    """Changed files no commit in the window touched, that match a family: older upstream changes, or patches the
    image carries."""
    touched = {p for c in commits for _, p in c["files"]}
    fams = [r for rs in _families(spec).values() for r in rs]
    return sorted(
        p
        for p, s in status.items()
        if s == STATUS_CHANGED and p not in touched and any(r.search(p.lower()) for r in fams)
    )


def report(findings: Findings, status: dict, meta: dict, limit: int, families: list[str]) -> str:
    """families: the report's sections, in order (the --families given, else the spec's)."""
    kept, unmatched, odd = findings
    by_scope = {}
    for p, s in status.items():
        row = by_scope.setdefault(p.split("/", 1)[0], {"new": 0, "changed": 0, "same": 0})
        row[s] += 1
    lines = [
        "# AITER upstream against the image",
        "",
        f"Image: {meta['files']} files from {meta['site_packages']} (manifest of {meta['written']}). "
        f"Upstream: ROCm/aiter `{meta['ref']}` at {meta['head']}. Commits since {meta['since']}.",
        "",
        "| scope | new | changed | same |",
        "|---|---|---|---|",
    ]
    lines += [f"| {k}/ | {v['new']} | {v['changed']} | {v['same']} |" for k, v in sorted(by_scope.items())]
    lines.append("")
    heads = [(f, [r for r in kept if r["families"][:1] == [f]]) for f in families]
    heads.append(("model, no family", [r for r in kept if not r["families"]]))
    for head, rs in heads:
        lines += [f"## {head} ({len(rs)} commits{f', first {limit}' if len(rs) > limit else ''})", ""]
        if not rs:
            lines += ["None.", ""]
            continue
        lines += [
            "| commit | date | subject | model | arch | new | changed | files |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in rs[:limit]:
            ref = f"[{r['sha']}]({r['pr']})" if r["pr"] else r["sha"]
            files = ", ".join(f"`{p.rsplit('/', 1)[-1]}`" for p in r["files"][:3])
            files += f" +{len(r['files']) - 3}" if len(r["files"]) > 3 else ""
            subject = r["subject"].replace("|", "/")
            lines.append(
                f"| {ref} | {r['date']} | {subject} | {'yes' if r['model'] else '-'} | {r['arch']} | "
                f"{r['new']} | {r['changed']} | {files} |"
            )
        lines.append("")
    if unmatched:
        lines += [
            "**Commits the image lacks that match no family,** by directory: "
            + ", ".join(f"{k}/ {v}" for k, v in sorted(unmatched.items()))
            + ".",
            "",
        ]
    if odd:
        lines += [
            f"## Differs, no commit since {meta['since']} ({len(odd)} files on our families)",
            "",
            "An older upstream change, or a patch the image carries: read the diff before taking either side.",
            "",
        ]
        lines += [f"- `{p}`" for p in odd[:limit]] + [""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--site-packages", required=True)
    m.add_argument("--out")
    d = sub.add_parser("diff")
    d.add_argument("--manifest", required=True)
    d.add_argument("--spec", required=True)
    d.add_argument("--cache", default=os.path.expanduser("~/.cache/arbor/aiter.git"))
    d.add_argument("--ref", default="main")
    d.add_argument("--since", help=f"commits on or after this date (default {DEFAULT_SINCE_DAYS} days back)")
    d.add_argument("--families", help="comma-separated spec families, in the map's rank order")
    d.add_argument("--limit", type=int, default=20, help="rows per family in the report (the JSON has all)")
    d.add_argument("--json", action="store_true")
    d.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "manifest":
        text = json.dumps(manifest(a.site_packages), indent=0)
    else:
        with open(a.manifest) as f:
            image = json.load(f)
        with open(a.spec) as f:
            spec = yaml.safe_load(f)
        families = [x.strip() for x in a.families.split(",") if x.strip()] if a.families else None
        unknown = [x for x in families or [] if x not in (spec.get("kernels") or {})]
        if unknown:
            raise SystemExit(f"families not in the spec: {', '.join(unknown)} (add them under kernels:)")
        since = a.since or (today() - datetime.timedelta(days=DEFAULT_SINCE_DAYS)).isoformat()
        ensure_clone(a.cache, a.ref)
        status = compare(upstream_tree(a.cache, a.ref), image["files"])
        commits = commits_since(a.cache, a.ref, since)
        kept, unmatched = rows(commits, status, spec, families)
        odd = unexplained(commits, status, spec)
        meta = {
            "files": len(image["files"]),
            "site_packages": image.get("site_packages"),
            "written": image.get("written"),
            "ref": a.ref,
            "since": since,
            "head": _git(a.cache, "log", "-1", "--format=%h (%cs)", a.ref).strip(),
        }
        text = (
            json.dumps({"meta": meta, "commits": kept, "unmatched": unmatched, "unexplained": odd}, indent=1)
            if a.json
            else report(
                Findings(kept, unmatched, odd), status, meta, a.limit, families or list(spec.get("kernels") or {})
            )
        )
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
