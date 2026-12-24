# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checkpoints: the session's layout as values, the logger, the refusal.

A part of ``arbor.checkpoints``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import re


# The entry's name, as before the module was a package: a part's own would be another logger.
log = logging.getLogger("arbor.checkpoints")

_SESSION_FILE = "session.json"
_SCRATCH_PATCH = "scratch.patch"
_COMPONENT_FILE = "component.json"
_POLICY_EXACT = "exact"
_UTF8 = "utf-8"
_SHA256_PREFIX = "sha256:"
_LATEST = "latest"
_REPLACE = "replace"
_REV_PARSE = "rev-parse"
_GIT = "git"
_HEAD = "HEAD"
_PACK_FILE = "pack.yaml"
_PACK_ATTR = "pack"
_ISO_UTC = "%Y-%m-%dT%H:%M:%SZ"
_RESET = "reset"
_HARD = "--hard"
_DOSSIER_KEEP = "keep"
_TREE_PATCH = "tree.patch"
_FORK = "fork"

SCHEMA = "arbor.checkpoint/2"
FORK_SCHEMA = "arbor.fork/1"
DIR, OBJECTS, LATEST, RESTORES, NAMES = "checkpoints", "objects", "LATEST", "restores.jsonl", "names"
#: <session>/: the session lock; a pause request; the record of a pause; a fork's lineage.
LOCK, PAUSE, PAUSED, FORK = "session.lock", "PAUSE", "paused.json", "fork.json"
#: The exit code of a run that paused (``arbor pause``): not 0, so a launcher can tell a pause from an end.
EXIT_PAUSED = 76
#: The session's files that are rewritten in place: a checkpoint keeps each one's content.
STATE_FILES = (
    _SESSION_FILE,
    "directions.json",
    "stages.json",
    "round_end.json",
    "switches.json",
    "work_order.json",
    "worker_report.json",
    "landed.patch",
    _SCRATCH_PATCH,
    "workspace_config.json",
    "outside.json",
    "landed_packages.json",
    "review.json",
    "objective.json",
    "kept.json",
    "invalids.json",
    "trees.json",
    "subfloor.json",
    "noise.json",
    # What the metrics file holds of the session's rows (arbor/records/row_metrics.py ``MARK``): with the file
    # itself among the logs, a fork gets the two as they were together.
    "metrics.rows.json",
)
#: The session's append-only logs: a checkpoint keeps each one's length, so a fork can cut it back. The account
#: (arbor/records/account.py) is one, and so are the decisions written from it (arbor/records/decisions.py): a fork must not carry
#: what the parent's agents said or chose after the checkpoint.
LOGS = ("ledger.jsonl", "lifecycle.jsonl", "metrics.jsonl", "account.jsonl", "decisions.jsonl")
#: A fork never copies these: markers that end or hold a run, a run's own process records, its clock, its lineage,
#: and its checkpoints (a fork starts its own store).
TRANSIENT = {
    "STOP",
    PAUSE,
    PAUSED,
    "ABORTED.md",
    "ROUND_STOP.md",
    "MAP_STOP.md",
    "heartbeat.json",
    "exit.json",
    "refused.json",
    "component_exit.json",
    "component_refused.json",
    "role_exit.json",
    "invocation.json",
    "invocations",
    "clock.json",
    LOCK,
    FORK,
    DIR,
    "chain",
    "server",
    "retraction_conflict.json",
    "inbox",
    "lifecycle.seq",
    "metrics.rows.lock",
    # The parent's run under a launcher or a host, which is not the fork's: its first start and deadline
    # (arbor/component.py ``STATE_FILE``), the launcher's own directory and its hand-over marker
    # (arbor/launcher), and the roles' copies of what they exchanged (arbor/roles.py ``HISTORY``).
    _COMPONENT_FILE,
    "launcher",
    "handover.json",
    "roles",
}
#: The state files a checkpoint keeps and a fork does not write: the master's order to a worker and the worker's
#: report to it (arbor/roles.py). They are one job's exchange: the order holds the parent job's hand-off time, and a
#: worker refuses an order whose hand-off time has passed, so a fork that carried it could not start. A restore of
#: the session itself still gets them.
FORK_LEAVES_STATE = ("work_order.json", "worker_report.json")
#: The forges' own directories (arbor/forge.py), which no checkpoint records: a fork copies each as the parent has
#: it NOW, cut by file date, and a workspace cut that way is no repository. A fork marks each one it carried with
#: this file, and no forge starts from a marked one (arbor/forge.py ``carried``).
FORGE_DIR, FORGE_WORKSPACE, FORGE_CARRIED = "forge", "workspace", "carried.json"
FORGE_CARRIED_SCHEMA = "arbor.forge.carried/1"
#: The scheduling counters an exploratory fork may reset (``--reset``); each reset is recorded.
RESETTABLE = ("null_streak", "probe_streak", "tier_iters", "barren_streak", "secondary_only_streak", "invalid_streak")
POLICIES = (_POLICY_EXACT, "exploratory")
#: What the bars of a checkpoint are: the session's fields that judge the next change.
BAR_FIELDS = (
    "metric_name",
    "metric_direction",
    "baseline",
    "best_metric",
    "baseline_secondary",
    "best_secondary",
    "guard_ref",
    "request_ref",
    "tier",
    "iteration",
)
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


# ── the session lock ──────────────────────────────────────────────────────────────────────────────────────────────────


class Refused(Exception):
    """The command will not run: exit 2, saying why."""
