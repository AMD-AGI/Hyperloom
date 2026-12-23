# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``MB-manifest.json``: what a session records about itself before its first phase.

The session writes the document once, as its first act, and reads it back wherever a later run over the same directory,
or CLOSE's breakdown, needs what that session ran on; the frontier policy it chose is the one field a running session
rewrites, and a resumed or ``final-only`` leg records the Claw session it runs under
(:func:`~hyperloom.blackboard.knowledge.breakdown.leg_claw_session_id`) and the RSI archive it uses.
Readers go through :func:`read_manifest` and writers through :meth:`SessionManifest.write`, so the document has one
shape and one owner.
"""

from __future__ import annotations

import importlib.metadata
import os
from dataclasses import dataclass
from pathlib import Path

from hyperloom_common.io import WriteOptions, atomic_write_json
from hyperloom_common.jsonio import read_json_strict
from hyperloom.blackboard.codec import decode, encode
from hyperloom.common.provenance import detect_code_revision
from hyperloom.session.launch_isolation import LaunchIsolation
from hyperloom.session.settings import RunSettings

#: The distribution this package ships in (pyproject.toml ``[project] name``).
_DISTRIBUTION = "hyperloom-inference_optimizer"


@dataclass(frozen=True)
class CodeVersion:
    """The build a session ran on: the installed package version and the source revision
    :func:`detect_code_revision` reports: the source tree's commit, else the revision baked into the image; empty
    where there is none. A resume compares it with the build that resumes."""

    package: str
    git_sha: str


def code_version() -> CodeVersion:
    """This process's :class:`CodeVersion`. Blocks on git."""

    try:
        package = importlib.metadata.version(_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        package = ""
    return CodeVersion(package, detect_code_revision(os.environ))


@dataclass(frozen=True)
class SessionManifest:
    """The manifest document: the build the session ran on, the rule pack it read, the window it was given, the
    settings it ran under, the metric it optimized, the policy versions it scored with and how its agents were
    isolated.

    ``rule_pack`` is :func:`hyperloom.common.outside_facts.rule_pack.rule_pack_identity`'s version and digest, so a session's
    prompts can be told apart from another's when the pack moves under a single build. ``agent_isolation`` is how the session's peers launched its specialists, agent and dev sandboxes and tests
    (:mod:`~hyperloom.session.launch_isolation`), and why a launch on its host was not isolated; ``None``
    in a manifest an earlier build wrote. ``claw_session_id`` is the Claw session that hosts the session, from
    ``CLAW_SESSION_ID`` at its start, and the one each ``run --resume`` or ``final-only`` leg is given after that
    (:func:`~hyperloom.blackboard.knowledge.breakdown.leg_claw_session_id`), so a collector of running
    sessions can tell whose a directory is before CLOSE writes the breakdown; ``None`` for a run Claw did not host and in
    a manifest an earlier build wrote. ``rsi_archive`` is the directory of the RSI archive the session uses, absolute:
    the one ``HYPERLOOM_RSI_ARCHIVE`` named when it started
    (:func:`~hyperloom.blackboard.rsi.archive.named_archive`), and the one each ``run --resume`` or
    ``final-only`` leg ran with after that, so that a leg whose environment names none takes this one
    (:func:`~hyperloom.session.environment.name_local_storage`); ``None`` in a manifest an
    earlier build wrote, since no command starts a session or a leg with no archive named."""

    code_version: CodeVersion
    rule_pack: dict[str, str]
    session_id: str
    started_at: float
    deadline: float
    settings: RunSettings
    metric: str
    policy_versions: dict[str, str]
    agent_isolation: LaunchIsolation | None = None
    claw_session_id: str | None = None
    rsi_archive: str | None = None

    def write(self, path: Path) -> None:
        """Write the document to ``path``, replacing whatever is there; ``664``, as a later leg over the session, maybe
        another account of the group, reads it back to take the session over."""

        atomic_write_json(path, encode(self), options=WriteOptions(shared=True))


def read_manifest(path: Path) -> SessionManifest:
    """The manifest at ``path``; raises ``OSError`` where there is none, and ``ValueError``, ``TypeError`` or
    ``KeyError`` where what is there is not one."""

    return decode(SessionManifest, read_json_strict(path, require_dict=True))


__all__ = [
    "CodeVersion",
    "SessionManifest",
    "code_version",
    "read_manifest",
]
