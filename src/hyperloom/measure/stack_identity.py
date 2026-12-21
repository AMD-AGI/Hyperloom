# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The identity of the software stack this interpreter runs, for a machine whose image nobody names.

A local multi-branch session whose launcher names no image (:mod:`hyperloom.measure.pins`) stands its stack in for one:
a sha256 over a canonical JSON document of facts probed on this machine, never read from a variable an operator sets.
The facts are the Python version, the version of the ROCm whose root the ``hipconfig`` on ``PATH`` prints, that of the
``hipcc`` on ``PATH``, and for each of torch, Triton, aiter and the session's framework, every installed distribution
that provides its import name: its version and the hash of its ``RECORD``, which lists the hash of every file a
non-editable install wrote. A framework the operator runs from a checkout of their own installs none: its version is
the base it lies over (``tree``), and its fact the hash of the session's snapshot of that checkout
(:mod:`~hyperloom.measure.user_tree`), so two checkouts on one image are two stacks. A model package pins both
the snapshot and the installed SDK that serves it. An editable install (PEP 610
``direct_url.json``) is its source tree: the tree's git ``HEAD``, the hash of ``git diff HEAD`` and that of its
untracked files git does not ignore. The same stack gives the same identity on any machine and at every start; a
change to any of these facts gives another. A fact that cannot be probed refuses the identity: no fact is recorded as
unknown, which would let two different stacks share one.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from hyperloom.common.outside_facts.component_layout import TREE_BASE
from hyperloom.frameworks.framework_registry import serves_model_package
from hyperloom.measure.compile import COMPONENT_LAYOUTS, editable_source_dir
from hyperloom.measure.user_tree import UserTreeError, session_tree
from hyperloom_common.git_safety import git_argv, git_env

__all__ = [
    "STACK_REF_PREFIX",
    "StackIdentity",
    "StackProbeError",
    "stack_identity",
]

#: The version of the document the digest is taken over; a change to what it holds is a new version.
SCHEMA_VERSION = 1
#: How a stack's reference starts: no registry serves it, so no reader takes it for an image it could pull.
STACK_REF_PREFIX = "hyperloom-stack/"
#: The components every stack covers besides the session's framework.
BASE_COMPONENTS = ("torch", "triton", "aiter")
#: Where a ROCm install states its version, below the root ``hipconfig --rocmpath`` prints. ROCm installed as Python
#: wheels puts console-script wrappers for ``hipcc`` and ``hipconfig`` on ``PATH`` outside its tree, so the root is
#: asked for, not inferred from where a tool lies.
ROCM_VERSION_FILE = Path(".info") / "version"
#: How long one probe command may take before the fact counts as unreadable.
PROBE_TIMEOUT_SEC = 60.0


class StackProbeError(RuntimeError):
    """A fact of the stack cannot be probed, so the stack cannot be identified."""


@dataclass(frozen=True)
class StackIdentity:
    """The stack of ``framework`` this machine runs: ``facts`` by name, as :func:`stack_identity` probed them."""

    framework: str
    version: str
    facts: Mapping[str, str]

    @property
    def digest(self) -> str:
        document = {"schema": SCHEMA_VERSION, "facts": dict(self.facts)}
        canonical = json.dumps(document, sort_keys=True, separators=(",", ":"))
        return "sha256:" + _sha256(canonical.encode())

    @property
    def ref(self) -> str:
        return f"{STACK_REF_PREFIX}{self.framework}-{self.version}"


def stack_identity(framework: str) -> StackIdentity:
    """The stack of ``framework`` this interpreter runs; raises :class:`StackProbeError` naming the fact that cannot
    be probed. Blocks: it runs ``hipconfig``, ``hipcc`` and git."""

    providers = importlib.metadata.packages_distributions()
    facts = {"python": platform.python_version(), **_rocm()}
    versions: dict[str, str] = {}
    components = (*BASE_COMPONENTS, framework)
    layout = COMPONENT_LAYOUTS.get(framework)
    if layout is not None and layout.source_base == TREE_BASE:
        try:
            facts[f"{framework}.{TREE_BASE}"] = session_tree(os.environ).sha256
        except UserTreeError as exc:
            raise StackProbeError(str(exc)) from exc
        versions[framework] = TREE_BASE
        if not serves_model_package(framework):
            components = BASE_COMPONENTS
    for component in components:
        for dist in _distributions(component, providers):
            facts.update(_distribution_facts(dist))
            versions.setdefault(component, dist.version)
    return StackIdentity(framework, versions[framework], facts)


def _rocm() -> dict[str, str]:
    """ROCm's version, read below the root ``hipconfig --rocmpath`` prints, and the version lines of ``hipcc --version``,
    of the ``hipconfig`` and ``hipcc`` on ``PATH``."""

    hipcc, hipconfig = shutil.which("hipcc"), shutil.which("hipconfig")
    if hipcc is None or hipconfig is None:
        raise StackProbeError(f"no {'hipcc' if hipcc is None else 'hipconfig'} is on PATH")
    root = os.fsdecode(_run(hipconfig, "--rocmpath")).strip()
    marker = Path(root) / ROCM_VERSION_FILE
    if not root or not marker.is_file():
        raise StackProbeError(
            f"{hipconfig} --rocmpath printed {root!r}, which holds no ROCm version file {ROCM_VERSION_FILE}"
        )
    try:
        rocm = marker.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise StackProbeError(f"the ROCm version cannot be read from {marker}: {exc}") from exc
    stated = os.fsdecode(_run(hipcc, "--version")).splitlines()
    lines = [line.strip() for line in stated if "version" in line.lower()]
    if not rocm or not lines:
        raise StackProbeError(f"{marker} or {hipcc} --version states no version")
    return {"rocm": rocm, "hipcc": "\n".join(lines)}


def _distributions(component: str, providers: Mapping[str, list[str]]) -> tuple[importlib.metadata.Distribution, ...]:
    """Every installed distribution that provides ``component``'s import name, by name; at least one."""

    layout = COMPONENT_LAYOUTS.get(component)
    if layout is None:
        raise StackProbeError(f"{component} has no package layout to find its installed distribution by")
    names = sorted(set(providers.get(layout.import_name, ())))
    if not names:
        raise StackProbeError(f"no installed distribution provides {layout.import_name} ({component})")
    return tuple(importlib.metadata.distribution(name) for name in names)


def _distribution_facts(dist: importlib.metadata.Distribution) -> dict[str, str]:
    """``dist``'s version and the hash of its ``RECORD``, and of an editable install its source tree's."""

    name = dist.metadata["Name"]
    record = dist.read_text("RECORD")
    if record is None:
        raise StackProbeError(f"the installed distribution {name} has no RECORD")
    facts = {f"{name}.version": dist.version, f"{name}.record": _sha256(record.encode())}
    tree = editable_source_dir(dist)
    if tree is not None:
        facts.update({f"{name}.{fact}": value for fact, value in _tree_facts(name, tree).items()})
    return facts


def _tree_facts(name: str, tree: Path) -> dict[str, str]:
    """The ``HEAD`` of the git checkout ``tree`` is in, and the hashes of its diff from it and of its untracked files
    git does not ignore: of a link, as git records one, its target; of a repository nested in the tree, which git lists
    as a directory and does not look into, its path alone."""

    try:
        top = Path(os.fsdecode(_git(tree, "rev-parse", "--show-toplevel").strip()))
    except StackProbeError as exc:
        raise StackProbeError(f"{name} is installed editable from {tree}, which is in no git checkout: {exc}") from exc
    head = _git(top, "rev-parse", "HEAD").decode().strip()
    diff = _git(top, "diff", "HEAD", "--binary", "--no-color", "--no-ext-diff", "--no-textconv")
    untracked = hashlib.sha256()
    listed = _git(top, "ls-files", "--others", "--exclude-standard", "-z")
    for path in sorted(entry for entry in listed.split(b"\0") if entry):
        untracked.update(path + b"\0")
        file = top / os.fsdecode(path)
        try:
            if file.is_symlink():
                untracked.update(hashlib.sha256(os.fsencode(os.readlink(file))).digest())
            elif not file.is_dir():
                untracked.update(hashlib.sha256(file.read_bytes()).digest())
        except OSError as exc:
            raise StackProbeError(f"the untracked file {file} of {name} cannot be read: {exc}") from exc
    return {"head": head, "diff": _sha256(diff), "untracked": untracked.hexdigest()}


def _git(tree: Path, *args: str) -> bytes:
    """``git <args>`` in ``tree`` as the app runs git (:func:`~hyperloom_common.git_safety.git_argv`): no config,
    ignore file or ``GIT_*`` of the operator's changes its answer."""

    return _run(*git_argv("-C", str(tree), *args), env=git_env())


def _run(*command: str, env: Mapping[str, str] | None = None) -> bytes:
    """The standard output of ``command``; raises :class:`StackProbeError` when it does not succeed."""

    try:
        completed = subprocess.run(command, capture_output=True, check=True, timeout=PROBE_TIMEOUT_SEC, env=env)
    except subprocess.CalledProcessError as exc:
        raise StackProbeError(f"{' '.join(command)} failed: {os.fsdecode(exc.stderr).strip()}") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise StackProbeError(f"{' '.join(command)} failed: {exc}") from exc
    return completed.stdout


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
