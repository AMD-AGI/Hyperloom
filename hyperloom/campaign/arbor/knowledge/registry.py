# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The registry: the knowledge packages Arbor knows, one entry each, in ``sources.json`` beside this file and
in the further files it reads with it.

An entry is one source at one version:

    {"id": "a-wiki", "kind": "git", "url": "https://example.org/a-wiki.git",
     "commit": "<40 hex>", "paths": ["pages"], "adapter": "markdown",
     "policy": "copy", "licence": "MIT", "distribution": "public",
     "targets": ["gfx950", "gfx942"], "scope": ["kernels", "hardware"], "trust": "curated"}

- ``kind``: ``git`` (a repository at ``commit``, the ``paths`` in it), ``dir`` (a folder: ``path``, relative to the
  Arbor checkout or absolute), ``file`` (one file at ``path``, with its ``sha256``);
- ``paths`` and ``exclude``: what is indexed, as prefixes of paths in the source;
- ``adapter``: how its pages are read (``adapters/``);
- ``policy``: ``copy`` (Arbor may carry it) or ``in-place`` (read where it lives, never copied into Arbor);
- ``distribution``: ``public`` or ``internal`` (the vendoring into public Hyperloom drops internal entries);
- ``targets`` and ``scope``: which campaigns it applies to; ``trust``: its place in the precedence (``TRUST``);
- ``stale``: optionally, a file of corrections to it (a path in the Arbor checkout), whose pages' names become caveats.
- ``origin`` (not a key of an entry): where the campaign got the source, Arbor's ``registry`` or its launcher's
  ``config`` (``knowledge.packages``, ``packages``).
- ``behind_search``: ``true`` for a ``dir`` or ``file`` source an agent reaches only through search when its campaign
  loads ``knowledge:search``: ``Read`` on its pages is denied (``cache.denials``; a config's
  ``knowledge.deny_sources`` overrides). The curated KernelForge pages (``knowledge/kernelforge/``) are.
- ``opt_in``: ``true`` for a source a campaign gets only when its config names it (``knowledge.opt_in``, or
  ``knowledge.sources``), and under ``opt_in`` only if it applies to the target: a private repository, or pages most
  campaigns should not carry. A plain ``sync`` skips it unless the config names it (``by_default``); ``check`` also
  covers one synced here. A package the config itself brings (``knowledge.packages``) is named by that: its
  ``opt_in`` asks for no second key.
- A ``git`` source's ``url`` may name an environment variable, ``${NAME}``, filled where the sync runs
  (``cache._address``): the address of a repository that stays out of this tree. A registry entry whose variable is
  not set does not sync and the log says which; a launcher's package whose variable is not set refuses the start
  (``config_errors``), as one whose folder is not there does.

The KernelForge sources (``KERNELFORGE``): the two reference trees of ``knowledge/kernelforge/`` and KernelForge's
own repository, in ``sources.kernelforge.json`` beside this file. A copy of Arbor that does not carry those pages
leaves the file out with them, and its registry is the engine's own notes. ``load`` of the shipped registry adds
them after its own when the file is there.

Optional private sources (``PRIVATE``): entries of this shape for sources that stay on the internal tree, in
``private/`` beside this file (export-ignore in the root ``.gitattributes``). They are of two kinds: a repository
that stays private, with its adapter and golden set, which is ``opt_in``; and a source the public registry does
not register, which a whole tree reads by default like any of this file's. ``load`` of the shipped registry adds
them last when the folder is there; a tree without it has none, and works the same otherwise. A
registry named by its path is read alone.

A launcher brings its own packages in the config, in this entry's shape (``knowledge.packages``): one whose id the
registry has replaces that entry, a new one is added, and ``sources`` and ``exclude`` then narrow the result as they
do the registry's own. ``resolve`` gives a campaign its sources; nothing else reads the registry for one.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

#: A source's kinds.
KIND_GIT = "git"
KIND_DIR = "dir"
KIND_FILE = "file"

HERE = Path(__file__).resolve().parent
REGISTRY = HERE / "sources.json"
#: The KernelForge sources: their pages are in ``knowledge/kernelforge/``, and a copy without them is without this.
KERNELFORGE = HERE / "sources.kernelforge.json"
PRIVATE = HERE / "private" / "sources.json"
KINDS = (KIND_GIT, KIND_DIR, KIND_FILE)
POLICIES = ("copy", "in-place")
DISTRIBUTIONS = ("public", "internal")
#: The precedence, most trusted first: what we measured on our hardware, AMD's own documents, curated sources
#: (KernelForge), the rest, and another vendor's sources, whose techniques transfer and whose numbers do not.
TRUST = ("measured", "vendor", "curated", "community", "technique-only")
#: Where a campaign's source came from: Arbor's registry, or its config's ``knowledge.packages`` (a launcher's).
FROM_REGISTRY, FROM_CONFIG = "registry", "config"
PACKAGES = "packages"
#: The config a campaign's agent-side commands read (the search, the dossier's check), and a registry in Arbor's place.
ENV_CONFIG, ENV_REGISTRY = "ARBOR_KNOWLEDGE_CONFIG", "ARBOR_KNOWLEDGE_REGISTRY"
KEYS = (
    "id",
    "kind",
    "url",
    "commit",
    "path",
    "sha256",
    "paths",
    "exclude",
    "adapter",
    "policy",
    "licence",
    "distribution",
    "targets",
    "scope",
    "trust",
    "stale",
    "behind_search",
    "opt_in",
    "owner",
    "description",
)
ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
#: A variable in a url, the one form the environment fills: ``${NAME}``; the name is its group.
VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Source:
    id: str
    kind: str
    adapter: str
    policy: str
    licence: str
    distribution: str
    trust: str
    url: str = ""
    commit: str = ""
    path: str = ""
    sha256: str = ""
    paths: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()
    scope: tuple[str, ...] = ()
    stale: str = ""
    owner: str = ""
    description: str = ""
    behind_search: bool = False
    opt_in: bool = False
    origin: str = FROM_REGISTRY
    raw: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def rank(self) -> int:
        return TRUST.index(self.trust)

    def applies(self, target: str | None) -> bool:
        """Whether the source applies to a campaign on ``target`` (a GPU arch): one without targets, or one whose
        techniques transfer (``technique-only``), applies to every target."""
        return not target or not self.targets or target in self.targets or self.trust == "technique-only"


def _pin_problems(raw: dict, name: str, kind) -> list[str]:
    """What is wrong with where an entry's source is and what pins it: a git source's url and commit, a folder's or
    a file's path, a file's sha256."""
    why = []
    if kind == KIND_GIT:
        url = str(raw.get("url") or "")
        if not url.strip():
            why.append(f"{name}: a git source names its url")
        elif "$" in VAR_RE.sub("", url):
            why.append(f"{name}: a url names a variable as ${{NAME}}")
        if not SHA1_RE.match(str(raw.get("commit") or "")):
            why.append(f"{name}: a git source is pinned by its full commit (40 hex)")
    if kind in (KIND_DIR, KIND_FILE) and not str(raw.get("path") or "").strip():
        why.append(f"{name}: a {kind} source names its path")
    if kind == KIND_FILE and not SHA256_RE.match(str(raw.get("sha256") or "")):
        why.append(f"{name}: a file source is pinned by its sha256")
    return why


def _field_problems(raw: dict, name: str, kind) -> list[str]:
    """What is wrong with an entry's other fields: its policy, distribution and trust, its licence, its adapter, its
    lists of strings, and its two switches."""
    why = []
    for key, allowed in (("policy", POLICIES), ("distribution", DISTRIBUTIONS), ("trust", TRUST)):
        if raw.get(key) not in allowed:
            why.append(f"{name}: {key} {raw.get(key)!r} is not one of {', '.join(allowed)}")
    if not str(raw.get("licence") or "").strip():
        why.append(f"{name}: no licence")
    from arbor.knowledge import adapters

    if raw.get("adapter") not in adapters.ADAPTERS:
        why.append(f"{name}: adapter {raw.get('adapter')!r} is not one of {', '.join(adapters.ADAPTERS)}")
    for key in ("paths", "exclude", "targets", "scope"):
        v = raw.get(key, [])
        if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() for x in v):
            why.append(f"{name}: {key} is a list of strings")
    if not isinstance(raw.get("behind_search", False), bool):
        why.append(f"{name}: behind_search is true or false")
    elif raw.get("behind_search") and kind not in (KIND_DIR, KIND_FILE):
        why.append(f"{name}: only a dir or file source is behind search (a git source is only in the cache)")
    if not isinstance(raw.get("opt_in", False), bool):
        why.append(f"{name}: opt_in is true or false")
    return why


def entry(raw) -> tuple[Source | None, list[str]]:
    """One registry entry, validated: (the source, []) or (None, every reason it is refused)."""
    if not isinstance(raw, dict):
        return None, ["an entry is a JSON object"]
    sid = str(raw.get("id") or "")
    name = sid or "an entry"
    why = []
    if not ID_RE.match(sid):
        why.append(f"{name}: id {sid!r} is not lower-case words joined by hyphens")
    extra = sorted(set(raw) - set(KEYS))
    if extra:
        why.append(f"{name}: unknown keys {', '.join(extra)}")
    kind = raw.get("kind")
    if kind not in KINDS:
        why.append(f"{name}: kind {kind!r} is not one of {', '.join(KINDS)}")
    why += _pin_problems(raw, name, kind)
    why += _field_problems(raw, name, kind)
    if why:
        return None, why
    return Source(
        id=sid,
        kind=kind,
        adapter=raw["adapter"],
        policy=raw["policy"],
        licence=raw["licence"],
        distribution=raw["distribution"],
        trust=raw["trust"],
        url=raw.get("url", ""),
        commit=raw.get("commit", ""),
        path=raw.get("path", ""),
        sha256=raw.get("sha256", ""),
        paths=tuple(raw.get("paths", [])),
        exclude=tuple(raw.get("exclude", [])),
        targets=tuple(raw.get("targets", [])),
        scope=tuple(raw.get("scope", [])),
        stale=raw.get("stale", ""),
        owner=raw.get("owner", ""),
        description=raw.get("description", ""),
        behind_search=bool(raw.get("behind_search", False)),
        opt_in=bool(raw.get("opt_in", False)),
        raw=dict(raw),
    ), []


def _raws(path) -> tuple[list, list[str]]:
    """A registry file's entries, unchecked, and what is wrong with the file."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [], [f"{path}: {exc}"]
    raws = doc.get("sources") if isinstance(doc, dict) else None
    if not isinstance(raws, list):
        return [], [f'{path}: expected {{"sources": [...]}}']
    return raws, []


def load(path=REGISTRY) -> tuple[list[Source], list[str]]:
    """The registry's sources, and what is wrong with it (a refused entry is left out, saying why). The shipped
    registry also reads the KernelForge sources (``KERNELFORGE``) and then the private ones (``PRIVATE``), each
    when its file is there."""
    raws, why = _raws(path)
    if why:
        return [], why
    if Path(path).resolve() == REGISTRY:
        for further in (KERNELFORGE, PRIVATE):
            if further.is_file():
                more, bad = _raws(further)
                raws = raws + more
                why = why + bad
    out, seen = [], set()
    for raw in raws:
        s, errs = entry(raw)
        why += errs
        if s is None:
            continue
        if s.id in seen:
            why.append(f"{s.id}: listed twice")
            continue
        seen.add(s.id)
        out.append(s)
    return out, why


def _block(config: dict | None) -> dict:
    block = (config or {}).get("knowledge")
    return block if isinstance(block, dict) else {}


def _opted(sources: list[Source], config: dict | None) -> set[str]:
    """The opt-in sources a config asks for: the ids ``knowledge.opt_in`` names, and every package it brings itself."""
    return set(_block(config).get("opt_in") or []) | {s.id for s in sources if s.origin == FROM_CONFIG}


def by_default(sources: list[Source], config: dict | None = None) -> list[Source]:
    """The sources a plain ``sync`` covers, and the least ``check`` covers, whatever the target: every one that is not
    ``opt_in``, and the opt-in ones the config names (``knowledge.opt_in``, ``knowledge.sources``, or a package of its
    own). ``exclude`` is not applied: a sync may fetch a source a campaign leaves out, which costs that campaign
    nothing."""
    named = set(_block(config).get("sources") or []) | _opted(sources, config)
    return [s for s in sources if not s.opt_in or s.id in named]


def select(sources: list[Source], config: dict | None = None, target: str | None = None) -> list[Source]:
    """The sources a campaign gets, from its config's ``knowledge: {target, sources: [...], exclude: [...], opt_in:
    [...]}``: without ``sources``, every one that applies to its target and is not ``opt_in``; with ``sources``,
    exactly those, whatever their targets or marks; either way plus the ``opt_in`` ones that ``opt_in`` names (or that
    the config brought as packages) and that apply to the target, and never one in ``exclude``."""
    block = _block(config)
    named = set(block.get("sources") or [])
    opted = _opted(sources, config)
    excluded = set(block.get("exclude") or [])
    target = target or block.get("target")
    return [
        s
        for s in sources
        if s.id not in excluded
        and (s.id in named or (s.applies(target) and (s.id in opted if s.opt_in else not named)))
    ]


# ── a launcher's packages ─────────────────────────────────────────────────────


def packages(config: dict | None) -> tuple[list[Source], list[str]]:
    """The packages a launcher's config brings (``knowledge.packages``), each validated as a registry entry is, and
    what is wrong with them."""
    block = (config or {}).get("knowledge")
    if block is None:
        return [], []
    if not isinstance(block, dict):
        return [], ["knowledge is an object"]
    raws = block.get(PACKAGES)
    if raws is None:
        return [], []
    if not isinstance(raws, list):
        return [], [f"knowledge.{PACKAGES} is a list of registry entries"]
    out, why, seen = [], [], set()
    for raw in raws:
        s, errs = entry(raw)
        why += [f"knowledge.{PACKAGES}: {e}" for e in errs]
        if s is None:
            continue
        if s.id in seen:
            why.append(f"knowledge.{PACKAGES}: {s.id}: listed twice")
            continue
        seen.add(s.id)
        out.append(replace(s, origin=FROM_CONFIG))
    return out, why


def resolve(config: dict | None = None, path=None) -> tuple[list[Source], list[str]]:
    """The registry a campaign reads, and what is wrong with it: Arbor's (``path``, else ``REGISTRY``) with the
    config's packages. A package whose id the registry has replaces that entry, in its place; a new one comes after.
    ``select`` narrows the result to the campaign's sources."""
    sources, why = load(path or REGISTRY)
    mine, more = packages(config)
    by_id = {s.id: s for s in mine}
    out = [by_id.pop(s.id, s) for s in sources]
    return out + list(by_id.values()), why + more


def config_errors(config: dict | None, arbor_root=None) -> list[str]:
    """What is wrong with a config's packages, for a start to refuse: a malformed entry, a ``dir`` or ``file`` package
    whose path is not there, and a ``git`` package whose url names a variable that is not set here. A campaign must
    not run on less knowledge than its launcher meant."""
    mine, why = packages(config)
    root = Path(arbor_root) if arbor_root else HERE.parent.parent
    for s in mine:
        if s.kind in (KIND_DIR, KIND_FILE):
            where = Path(s.path) if Path(s.path).is_absolute() else root / s.path
            if not where.exists():
                why.append(f"knowledge.{PACKAGES}: {s.id}: {where} is not there")
        elif s.kind == KIND_GIT:
            unset = [m.group(0) for m in VAR_RE.finditer(s.url) if not os.environ.get(m.group(1))]
            if unset:
                why.append(
                    f"knowledge.{PACKAGES}: {s.id}: {', '.join(unset)} in its url "
                    f"{'is' if len(unset) == 1 else 'are'} not set here"
                )
    return why


def env_config() -> dict:
    """The campaign's config as an agent-side command finds it (``ARBOR_KNOWLEDGE_CONFIG``); {} without one."""
    path = os.environ.get(ENV_CONFIG)
    if not path:
        return {}
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}
