# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What upstream already has, before a campaign optimizes a recipe: how far the checkout's framework and image are
behind, and what upstream changed or is changing in the files that define the recipe.

A campaign that optimizes a stale recipe measures its gain over the wrong root: GPT-OSS-120B's search found +30% at 8
nodes over a recipe upstream had already tuned to about 1.8 times its speed. :func:`prior_art` reads, for the
checkout's repository and the recipe's files (the recipe, the model config it names, and the files the recipe
extends):

- the commits on the upstream branch since the checkout's base, and those touching the recipe's files;
- the open pull requests touching them (through ``gh``, when it is available);
- the image the runs use against the newest tag of its repository on Docker Hub.

It reports and decides nothing: the operator starts from upstream's best, or says why not.
"""

from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

#: The files of a recipe's family beside the recipe: its model config (``model: name.yaml`` or
#: ``model: ${ENV:name}.yaml``) and what each extends.
_MODEL = re.compile(r"^\s*model:\s*(?:\$\{[A-Z_]+:([\w.\-]+)\}|([\w.\-]+?))(?:\.yaml)?\s*$", re.MULTILINE)
_EXTENDS = re.compile(r"^\s*-\s*([\w.\-]+\.yaml)\s*$", re.MULTILINE)
_GITHUB = re.compile(r"github\.com[:/]([\w.\-]+/[\w.\-]+?)(?:\.git)?$")
_HUB = "https://hub.docker.com/v2/repositories/{repo}/tags?page_size=10&ordering=last_updated"


@dataclass(frozen=True)
class PriorArt:
    """What upstream has beyond the checkout: its base and upstream heads, the commits since the base (and those
    touching the recipe's files), the open pull requests touching them, and the image against the newest."""

    base: str
    upstream: str
    behind: int
    recipe_files: tuple[str, ...]
    recipe_commits: tuple[str, ...]
    open_prs: tuple[str, ...] = ()
    image: str = ""
    newest_image: str = ""
    notes: tuple[str, ...] = field(default=())

    @property
    def stale(self) -> bool:
        """Whether upstream changed the recipe's files since the base, or ships a newer image."""
        return bool(self.recipe_commits) or bool(self.newest_image and self.newest_image != self.image_tag)

    @property
    def image_tag(self) -> str:
        return self.image.rsplit(":", 1)[-1] if ":" in self.image else ""

    def to_document(self) -> dict[str, Any]:
        return {**asdict(self), "stale": self.stale}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def recipe_files(checkout: Path, recipe: str) -> list[str]:
    """The recipe and the configs that define it: its model's config (``primus/configs/models/<framework>/<model>``)
    and, from each, every file it extends that the checkout holds."""

    models = sorted(checkout.glob("primus/configs/models/*"))
    files, queue = [recipe], [recipe]
    while queue:
        current = queue.pop()
        text = (checkout / current).read_text()
        names = [f"{a or b}.yaml" for a, b in _MODEL.findall(text)] + _EXTENDS.findall(text)
        for name in names:
            for path in [(checkout / current).parent / name, *(directory / name for directory in models)]:
                found = str(path.resolve().relative_to(checkout.resolve())) if path.is_file() else ""
                if found and found not in files:
                    files.append(found)
                    queue.append(found)
    return files


def newest_tag(image: str) -> str:
    """The most recently updated tag of the image's Docker Hub repository, not ``latest``; ``""`` when the hub cannot
    be read (no network, a private registry)."""

    repo = image.split("/", 1)[1] if image.startswith("docker.io/") else image
    repo = repo.rsplit(":", 1)[0]
    try:
        with urllib.request.urlopen(_HUB.format(repo=repo), timeout=20) as response:
            tags = json.loads(response.read())["results"]
    except (OSError, ValueError, KeyError):
        return ""
    # Tags come in forms (v26.10.1, v26.10.1-pytorch2.16-te2.21): the newest of the image's own form.
    current = image.rsplit(":", 1)[-1] if ":" in image else ""
    names = [tag["name"] for tag in tags if tag["name"] != "latest" and ("-" in tag["name"]) == ("-" in current)]
    return names[0] if names else ""


def open_prs(repository: str, files: Sequence[str]) -> list[str]:
    """Open pull requests of ``repository`` (``owner/name``) that touch any of ``files``, through ``gh``; empty when
    ``gh`` is not available or not logged in."""

    try:
        listed = subprocess.run(
            ["gh", "pr", "list", "-R", repository, "--state", "open", "--limit", "200", "--json", "number,title,files"],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    wanted = set(files)
    return [
        f"#{pr['number']} {pr['title']}"
        for pr in json.loads(listed)
        if wanted & {changed["path"] for changed in pr.get("files") or []}
    ]


def prior_art(checkout: Path, recipe: str, image: str, upstream: str = "origin/main") -> PriorArt:
    """What upstream has beyond ``checkout`` (fetched first) for ``recipe`` and ``image``; a checkout whose upstream
    cannot be read gives a record saying so, and nothing else: the report is not a gate."""

    try:
        return _prior_art(checkout, recipe, image, upstream)
    except (OSError, subprocess.CalledProcessError) as unread:
        detail = getattr(unread, "stderr", "") or str(unread)
        return PriorArt("", "", 0, (recipe,), (), image=image, notes=(f"upstream not read: {detail.strip()[-200:]}",))


def _prior_art(checkout: Path, recipe: str, image: str, upstream: str) -> PriorArt:
    notes = []
    try:
        _git(checkout, "fetch", "--quiet", upstream.split("/", 1)[0])
    except subprocess.CalledProcessError as failed:
        notes.append(f"could not fetch {upstream}: {failed.stderr.strip()[-200:]}")
    base = _git(checkout, "rev-parse", "HEAD")
    head = _git(checkout, "rev-parse", upstream)
    files = recipe_files(checkout, recipe)
    behind = int(_git(checkout, "rev-list", "--count", f"HEAD..{upstream}"))
    touching = _git(checkout, "log", "--format=%h %s", f"HEAD..{upstream}", "--", *files).splitlines()
    remote = _GITHUB.search(_git(checkout, "remote", "get-url", upstream.split("/", 1)[0]))
    return PriorArt(
        base=base,
        upstream=head,
        behind=behind,
        recipe_files=tuple(files),
        recipe_commits=tuple(touching),
        open_prs=tuple(open_prs(remote[1], files)) if remote else (),
        image=image,
        newest_image=newest_tag(image),
        notes=tuple(notes),
    )


def render(prior: PriorArt) -> list[str]:
    """``prior`` as lines of the funnel's report."""

    lines = (
        [
            f"Prior art: the checkout is {prior.behind} commits behind upstream ({prior.base[:9]} vs {prior.upstream[:9]})."
        ]
        if prior.base
        else ["Prior art: upstream was not read."]
    )
    if prior.recipe_commits:
        lines.append(f"Upstream changed the recipe's files since the base ({len(prior.recipe_commits)} commits):")
        lines += [f"- {commit}" for commit in prior.recipe_commits[:10]]
    if prior.open_prs:
        lines.append("Open pull requests touch the recipe's files:")
        lines += [f"- {pr}" for pr in prior.open_prs[:10]]
    if prior.newest_image and prior.newest_image != prior.image_tag:
        lines.append(f"The image is {prior.image}; the newest is {prior.newest_image}.")
    if prior.base and not prior.stale:
        lines.append("The recipe and the image are upstream's newest.")
    lines += [f"({note})" for note in prior.notes]
    return lines


__all__ = ["PriorArt", "newest_tag", "open_prs", "prior_art", "recipe_files", "render"]
