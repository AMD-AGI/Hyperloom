# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The multi-branch session directory: the single source of every in-session path.

A session lives at ``<workspace>/<model_basename>/MB-<UTC>-<rand8>/``. Every entry the
scheduler creates carries the ``MB-`` prefix. Each run creates a fresh directory; only the emergency
``final-only`` command and ``run --resume`` attach to one again, and only to a session
that is over and whose FINAL never chose. Two of those would write over each other, so one holds
:data:`FINAL_ONLY_LOCK` in the session directory for as long as it runs.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from hyperloom.common.path_segment import fs_safe_id
from hyperloom_common.shared_storage import SHARED_DIR_MODE, make_shared_dirs, share_new_directory
from hyperloom.session.clock import Clock

SESSION_PREFIX = "MB-"
SESSION_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"
SESSION_SUFFIX_BYTES = 4

MANIFEST_FILE = "MB-manifest.json"
SCHEDULING_DIR = "MB-scheduling"
FLOW_DIR = "MB-flow"
PRELUDE_DIR = "MB-prelude"
BLACKBOARD_DIR = "MB-blackboard"
REFERENCE_DIR = "MB-reference"
REPO_DIR = "MB-repo"
BLOBS_DIR = "MB-blobs"
BRANCHES_DIR = "MB-branches"
AGENT_PLANS_DIR = "MB-agent-plans"
AGENT_MAP_DIR = "MB-agent-map"
REVIEW_DIR = "MB-review"
SOURCE_DIR = "MB-source"
RUNNER_SOURCE_DIR = "MB-runner-source"
TOOLBOX_DIR = "MB-toolbox"
INTEGRATION_DIR = "MB-integration"
FINAL_DIR = "MB-final"
REPORTS_DIR = "MB-reports"
LOGS_DIR = "MB-logs"
PIDS_FILE = "MB-pids.jsonl"
#: Created exclusively by a ``final-only`` or ``run --resume`` run and removed when it ends; holds the pid that took it.
FINAL_ONLY_LOCK = "MB-final-only.lock"

ROSTER_FILE = "MB-roster.json"
DECISIONS_FILE = "MB-decisions.jsonl"
JUDGE_FILE = "MB-judge.jsonl"
ROOT_RECIPE_FILE = "MB-root-recipe.json"
WARM_START_DIR = "MB-warm-start"
MERGES_FILE = "MB-merges.jsonl"
REPORT_FILE = "MB-report.json"
REPORT_MARKDOWN_FILE = "MB-report.md"
SCHEDULER_LOG_FILE = "MB-scheduler.log"
#: The facts of the software stack a session whose launcher named no image runs on, in its toolbox directory.
STACK_IDENTITY_FILE = "stack-identity.json"

SESSION_SUBDIRS: tuple[str, ...] = (
    SCHEDULING_DIR,
    FLOW_DIR,
    PRELUDE_DIR,
    BLACKBOARD_DIR,
    REFERENCE_DIR,
    BLOBS_DIR,
    BRANCHES_DIR,
    TOOLBOX_DIR,
    INTEGRATION_DIR,
    REPORTS_DIR,
    LOGS_DIR,
)


@dataclass(frozen=True)
class SessionLayout:
    """Paths inside one session directory; reading a property creates nothing."""

    root: Path

    @property
    def session_id(self) -> str:
        return self.root.name

    @property
    def manifest(self) -> Path:
        return self.root / MANIFEST_FILE

    @property
    def scheduling(self) -> Path:
        return self.root / SCHEDULING_DIR

    @property
    def flow(self) -> Path:
        """The record of the session as a flow: which phase it is in, and how each one ended
        (:mod:`hyperloom.scheduling.session_flow`)."""
        return self.root / FLOW_DIR

    @property
    def prelude(self) -> Path:
        return self.root / PRELUDE_DIR

    @property
    def blackboard(self) -> Path:
        return self.root / BLACKBOARD_DIR

    @property
    def reference(self) -> Path:
        """The reference material the run was given, one directory per named source, copied in before PRELUDE."""
        return self.root / REFERENCE_DIR

    @property
    def repo(self) -> Path:
        """The experiment repository; PRELUDE creates it with the root commit."""
        return self.root / REPO_DIR

    @property
    def blobs(self) -> Path:
        """The patch and kernel files the session's recipes name, by content."""
        return self.root / BLOBS_DIR

    @property
    def branches(self) -> Path:
        return self.root / BRANCHES_DIR

    @property
    def agent_plans(self) -> Path:
        """The agent sources fetched to split the session's directions, and the shares (:mod:`.agent_plans`)."""
        return self.root / AGENT_PLANS_DIR

    @property
    def agent_map(self) -> Path:
        """The map and dossier a session that stops after its map leaves for review (:func:`.agent_plans.keep_map`)."""
        return self.root / AGENT_MAP_DIR

    @property
    def review(self) -> Path:
        """The person's review of the agent map the session paused for, and what they read (:mod:`.review`)."""
        return self.root / REVIEW_DIR

    @property
    def source(self) -> Path:
        """The source base every branch's worktree branches off; the specialist sessions create it."""
        return self.root / SOURCE_DIR

    @property
    def runner_source(self) -> Path:
        """Where a session measured in a hosting platform's sandboxes kept the clones of the commits its runs executed,
        one directory per commit; a session measured on this machine's cards makes none."""
        return self.root / RUNNER_SOURCE_DIR

    @property
    def toolbox(self) -> Path:
        return self.root / TOOLBOX_DIR

    @property
    def stack_identity(self) -> Path:
        return self.toolbox / STACK_IDENTITY_FILE

    @property
    def integration(self) -> Path:
        return self.root / INTEGRATION_DIR

    @property
    def final(self) -> Path:
        return self.root / FINAL_DIR

    @property
    def reports(self) -> Path:
        """Holds ``MB-report.json`` and the blackboard's ``session_breakdown.json``."""
        return self.root / REPORTS_DIR

    @property
    def logs(self) -> Path:
        return self.root / LOGS_DIR

    @property
    def pids(self) -> Path:
        return self.root / PIDS_FILE

    @property
    def final_only_lock(self) -> Path:
        return self.root / FINAL_ONLY_LOCK

    @property
    def roster(self) -> Path:
        return self.scheduling / ROSTER_FILE

    @property
    def decisions(self) -> Path:
        return self.scheduling / DECISIONS_FILE

    @property
    def judge(self) -> Path:
        return self.scheduling / JUDGE_FILE

    @property
    def root_recipe(self) -> Path:
        return self.prelude / ROOT_RECIPE_FILE

    @property
    def warm_start(self) -> Path:
        """The Recipe KB champions' files PRELUDE downloads for replay, one directory per champion."""
        return self.prelude / WARM_START_DIR

    @property
    def merges(self) -> Path:
        """One line per merge attempt: the candidate, the integration head, the outcome and overridden values."""
        return self.integration / MERGES_FILE

    @property
    def report(self) -> Path:
        return self.reports / REPORT_FILE

    @property
    def report_markdown(self) -> Path:
        return self.reports / REPORT_MARKDOWN_FILE

    @property
    def scheduler_log(self) -> Path:
        return self.logs / SCHEDULER_LOG_FILE

    def branch_dir(self, branch: str) -> Path:
        return self.branches / fs_safe_id(branch)


def session_dir_name(now: float) -> str:
    stamp = datetime.fromtimestamp(now, tz=timezone.utc).strftime(SESSION_TIMESTAMP_FORMAT)
    return f"{SESSION_PREFIX}{stamp}-{secrets.token_hex(SESSION_SUFFIX_BYTES)}"


def create_session(workspace: Path, model_basename: str, clock: Clock) -> SessionLayout:
    """Create a fresh session directory with every subdirectory; an existing one is an error.

    Below shared storage each is ``2775`` (:func:`~hyperloom_common.shared_storage.make_shared_dirs`), whatever the
    umask: a later leg over the session, and the sandboxes it lends, may be other accounts of the group, and they write
    in it. Elsewhere the umask decides.

    The layout holds the directory's real path, as the one a later run takes up does
    (:func:`~hyperloom.scheduling.resumption.persisted_run`): the session's processes are marked with it."""
    root = workspace / fs_safe_id(model_basename) / session_dir_name(clock.now())
    make_shared_dirs(root.parent)
    root.mkdir(SHARED_DIR_MODE)
    root = root.resolve()
    share_new_directory(root)
    for name in SESSION_SUBDIRS:
        (root / name).mkdir(SHARED_DIR_MODE)
        share_new_directory(root / name)
    return SessionLayout(root)


__all__ = [
    "FINAL_ONLY_LOCK",
    "SESSION_PREFIX",
    "SessionLayout",
    "create_session",
    "session_dir_name",
]
