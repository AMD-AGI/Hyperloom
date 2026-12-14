# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Whether a cluster can run a campaign, found in minutes on one node before the campaign spends hours on many.

Most of what failed the first multi-node campaigns was the cluster's, not the optimizer's: a shared directory that was
in fact private to each container (one cluster binds no Lustre by default), a container root that was a FUSE file system
every file access went through, a checkout on a network file system 64 ranks read slowly at once. :func:`run_canary`
asks the bench script's ``canary`` mode twice, from two runs (two containers), and then trains the recipe a few
iterations at the search proxy's scale:

- **blocking:** ``HL_ROOT`` not writable, or not shared (the second run does not see the first one's marker); fewer
  GPUs than a node has; a recipe that does not train;
- **warnings:** a FUSE root, little space under ``/tmp``.

``canary.json`` records what each run saw, the training run's step time and how long it took to start, the first
measure of the cluster's run lengths.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from hyperloom_multibranch.training.executor import CANARY, PERF, RunFailed
from hyperloom_multibranch.training.planner import TrainingJob
from hyperloom_multibranch.training.runner import Runner

#: The space under /tmp a run needs: node-local checkout copies, Turbo builds, compile caches.
MIN_TMP_GB = 50
#: The iterations of the canary's training run.
CANARY_ITERS = "4"


def checks(first: dict[str, Any], second: dict[str, Any], gpus: int) -> tuple[list[str], list[str]]:
    """The blocking problems and the warnings of two canary runs' reports."""

    problems, warnings = [], []
    if not second.get("shared_writable"):
        problems.append(f"HL_ROOT is not writable from a run (on {second.get('shared_fs')})")
    elif first.get("marker") not in second.get("markers_seen", []):
        problems.append(
            "HL_ROOT is not shared between runs: the second run does not see the first one's marker (a path private "
            "to each container: mount the shared directory into the runs)"
        )
    if second.get("gpus", 0) < gpus:
        problems.append(f"a run sees {second.get('gpus')} GPUs of the node's {gpus}")
    if "fuse" in str(second.get("root_fs", "")):
        warnings.append(
            "the run's root is a FUSE file system (a writable container layer?): every file access goes through it, "
            "which slowed a 64-rank startup past 20 minutes on one cluster"
        )
    if second.get("tmp_free_gb", MIN_TMP_GB) < MIN_TMP_GB:
        warnings.append(f"/tmp has {second.get('tmp_free_gb')} GB free, under {MIN_TMP_GB}")
    return problems, warnings


def run_canary(runner: Runner, tree: Path, out: Path, gpus: int) -> dict[str, Any]:
    """Two canary runs and a short training run on ``runner``'s node; writes and returns ``canary.json``'s record
    (``ok`` false with the blocking problems)."""

    reports = []
    for n in (1, 2):
        try:
            runner.run(tree, CANARY, TrainingJob(()), out / f"canary{n}")
        except RunFailed as failed:
            record = {"ok": False, "problems": [f"the canary run failed: {failed.reason}"], "warnings": []}
            (out / "canary.json").write_text(json.dumps(record, indent=1) + "\n")
            return record
        reports.append(json.loads((out / f"canary{n}" / CANARY / "canary.json").read_text()))
    problems, warnings = checks(reports[0], reports[1], gpus)
    trained: dict[str, Any] = {}
    if not problems:
        started = time.time()
        try:
            result = runner.run(
                tree, PERF, TrainingJob((), {"HL_ITERS": CANARY_ITERS, "HL_WARMUP": "2"}), out / "train"
            )
            trained = {
                "seconds": time.time() - started,
                "step_ms": result.get("step_ms_median"),
                "first_step_ms": (result.get("per_iter") or {}).get("step_ms", [None])[0],
                "peak_mem_gb": result.get("peak_mem_gb"),
            }
        except RunFailed as failed:
            problems.append(f"the recipe does not train at the search proxy's scale: {failed.reason}")
    record = {"ok": not problems, "problems": problems, "warnings": warnings, "runs": reports, "trained": trained}
    (out / "canary.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


__all__ = ["CANARY_ITERS", "MIN_TMP_GB", "checks", "run_canary"]
