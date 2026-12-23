#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a newer image of the campaign's line changed in the served packages, and where that meets the kept tree.

  image_drift.py tags IMAGE [--prefix P] [--json]
  image_drift.py manifest --site-packages DIR [--package vllm] [--out FILE]
  image_drift.py diff OLD.json NEW.json [--kept-diff FILE] [--strip PREFIX] [--limit N] [--json] [--out FILE]

A serving image built from an untagged commit (tags like `<line>-<commit>`) moves by new tags, not by
upstream PRs, so a survey that searches PRs merged since the image's build date never sees it. A newer tag can land
what a campaign kept itself (then the campaign rebases, not ports), bring a new draft or recipe (and turn a KEEP on
the old path inert), or change files a KEEP patches (a conflict to resolve before the patch applies).

- `tags` lists the Docker Hub tags of IMAGE's repository that share its prefix (default: the tag up to its last
  `-`), newest first, and marks those pushed after IMAGE's own tag.
- `manifest` runs in an image (Python only, no git): the git blob id of every source file a package installed. Pipe
  it in, `docker run --rm -i --entrypoint python3 IMAGE - manifest --site-packages SP < image_drift.py`.
- `diff` compares two manifests: files added, removed and changed. With --kept-diff (the campaign's kept patch, a
  `git diff` of the served package), the changed files the patch also touches are listed first: each is a hunk that
  may already be upstream's, or a conflict. --strip removes a path prefix the patch carries and the manifest lacks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.request

HUB = "https://hub.docker.com/v2/repositories/{repo}/tags?page_size=100&name={name}"
SKIP_DIRS = {"__pycache__", "build", "jit_build", ".git"}
SKIP_SUFFIXES = (".pyc", ".so", ".o", ".lock")


def blob_id(data: bytes) -> str:
    """The id git gives a file's contents (git hash-object)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def manifest(site: str, package: str) -> dict:
    root = os.path.join(site, package)
    files = {}
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        for n in sorted(names):
            if n.endswith(SKIP_SUFFIXES):
                continue
            path = os.path.join(d, n)
            with open(path, "rb") as f:
                files[os.path.relpath(path, root)] = blob_id(f.read())
    return {"package": package, "site_packages": site, "files": files}


def split_image(image: str) -> tuple[str, str]:
    """(repository, tag) of `repo:tag[@digest]`."""
    name = image.split("@", 1)[0]
    repo, _, tag = name.rpartition(":")
    if not repo or "/" in tag:
        raise SystemExit(f"{image}: no tag (want repo:tag)")
    return repo, tag


def newer_tags(results: list[dict], tag: str, prefix: str) -> list[dict]:
    """The tags sharing `prefix`, newest first, each marked `newer` when pushed after `tag`."""
    rows = sorted((r for r in results if r["name"].startswith(prefix)), key=lambda r: r["last_updated"], reverse=True)
    ours = next((r["last_updated"] for r in rows if r["name"] == tag), None)
    return [
        {
            "tag": r["name"],
            "pushed": r["last_updated"],
            "digest": r.get("digest"),
            "newer": ours is not None and r["last_updated"] > ours,
            "ours": r["name"] == tag,
        }
        for r in rows
    ]


def hub_tags(repo: str, prefix: str) -> list[dict]:
    url, out = HUB.format(repo=repo, name=prefix), []
    while url:
        with urllib.request.urlopen(url, timeout=30) as r:
            page = json.load(r)
        out += page.get("results") or []
        url = page.get("next")
    return out


def kept_paths(diff_text: str, strip: str = "") -> set[str]:
    """The files a `git diff` touches, without its a/ b/ prefixes and `strip`."""
    paths = set()
    for m in re.finditer(r"^diff --git a/(\S+) b/(\S+)$", diff_text, re.M):
        for p in m.groups():
            paths.add(p[len(strip) :] if strip and p.startswith(strip) else p)
    return paths


def compare(old: dict, new: dict, kept: set[str] | None = None) -> dict:
    a, b = old["files"], new["files"]
    changed = sorted(p for p in a.keys() & b.keys() if a[p] != b[p])
    kept = kept or set()
    return {
        "added": sorted(b.keys() - a.keys()),
        "removed": sorted(a.keys() - b.keys()),
        "changed": changed,
        "meets_kept": [p for p in changed if p in kept],
        "added_in_kept": sorted((b.keys() - a.keys()) & kept),
    }


def report(d: dict, old: str, new: str, limit: int) -> str:
    lines = [
        f"# Image drift: {old} -> {new}",
        "",
        f"{len(d['changed'])} files changed, {len(d['added'])} added, {len(d['removed'])} removed.",
        "",
    ]
    if d["meets_kept"] or d["added_in_kept"]:
        lines += [
            "## Where it meets the kept tree",
            "",
            (
                "Each is a file the campaign's patch touches that the newer image also changed (or adds): read "
                "both diffs. A hunk the image already has is dropped from the patch (the image is upstream for "
                "it); one that conflicts is rebased; one that applies stays ours."
            ),
            "",
        ]
        lines += [f"- `{p}`" for p in d["meets_kept"]] + [f"- `{p}` (added by both)" for p in d["added_in_kept"]]
        lines.append("")
    for head, key in (("Changed", "changed"), ("Added", "added"), ("Removed", "removed")):
        rows = d[key]
        lines += [f"## {head} ({len(rows)}{f', first {limit}' if len(rows) > limit else ''})", ""]
        lines += [f"- `{p}`" for p in rows[:limit]] or ["None."]
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tags")
    t.add_argument("image")
    t.add_argument("--prefix")
    t.add_argument("--json", action="store_true")
    m = sub.add_parser("manifest")
    m.add_argument("--site-packages", required=True)
    m.add_argument("--package", default="vllm")
    m.add_argument("--out")
    d = sub.add_parser("diff")
    d.add_argument("old")
    d.add_argument("new")
    d.add_argument("--kept-diff")
    d.add_argument("--strip", default="")
    d.add_argument("--limit", type=int, default=60)
    d.add_argument("--json", action="store_true")
    d.add_argument("--out")
    a = ap.parse_args()

    if a.cmd == "tags":
        repo, tag = split_image(a.image)
        prefix = a.prefix or tag.rsplit("-", 1)[0] + "-"
        rows = newer_tags(hub_tags(repo, prefix), tag, prefix)
        if a.json:
            print(json.dumps(rows, indent=1))
        else:
            for r in rows:
                mark = " (ours)" if r["ours"] else " NEWER" if r["newer"] else ""
                print(f"{repo}:{r['tag']}  {r['pushed'][:16]}  {(r['digest'] or '')[:19]}{mark}")
        return 0
    if a.cmd == "manifest":
        text = json.dumps(manifest(a.site_packages, a.package))
        if a.out:
            with open(a.out, "w") as f:
                f.write(text + "\n")
        else:
            print(text)
        return 0
    with open(a.old) as f:
        old = json.load(f)
    with open(a.new) as f:
        new = json.load(f)
    kept = None
    if a.kept_diff:
        with open(a.kept_diff, errors="replace") as f:
            kept = kept_paths(f.read(), a.strip)
    result = compare(old, new, kept)
    text = json.dumps(result, indent=1) if a.json else report(result, a.old, a.new, a.limit)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
