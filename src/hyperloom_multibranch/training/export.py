# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A training session's recipe, taken out of it for a run of its own: the framework overrides, environment and
patches of a commit (by default the one FINAL chose), and the checkout staged with those patches applied.

Its use is the long convergence run a kept recipe gets before it is adopted: ten iterations of loss parity catch a
numeric change, not slow drift over thousands of iterations. The framework's own convergence tool runs from the staged
tree with the overrides, against a run of the root as its baseline (Primus: ``tools/convergence_test``).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from hyperloom.measure.compile import LocalBlobStore
from hyperloom_multibranch.repo.git_repo import GitExperimentRepo
from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.scheduling.manifest import read_manifest
from hyperloom_multibranch.training.backends import training_backend
from hyperloom_multibranch.training.planner import training_job
from hyperloom_multibranch.training.staging import stage_tree


def chosen_commit(layout: SessionLayout) -> str:
    """The commit FINAL chose for the session at ``layout``; raises ``ValueError`` when it chose none."""

    final = json.loads(layout.report.read_text()).get("final") or {}
    chosen = (final.get("chosen") or {}).get("commit")
    if not chosen:
        raise ValueError(f"the session {layout.root} chose no commit in FINAL")
    return chosen


def export_recipe(session_dir: Path, commit: str = "", stage: Path | None = None) -> dict[str, object]:
    """The recipe of ``commit`` (FINAL's choice when ``""``) of the training session in ``session_dir``: its commit,
    framework overrides, environment and patch paths, and, with ``stage``, the session's checkout staged there with the
    patches applied. Raises ``ValueError`` for a session that is not a training one or chose no commit."""

    layout = SessionLayout(session_dir)
    workload = read_manifest(layout.manifest).settings.workload
    training = workload.training
    if training is None:
        raise ValueError(f"{session_dir} is not a training session")
    commit = commit or chosen_commit(layout)
    blobs = LocalBlobStore(layout.blobs)
    recipe = asyncio.run(GitExperimentRepo(layout.repo, blobs).read_recipe(commit))
    job = training_job(recipe, training_backend(workload.framework))
    if stage is not None:
        stage_tree(Path(training.checkout), stage, job.patches, blobs)
    return {
        "commit": commit,
        "args": list(job.args),
        "envs": dict(job.envs),
        "patches": [patch.path for patch in job.patches],
        "staged": "" if stage is None else str(stage),
        "bench_script": training.bench_script,
    }


__all__ = ["chosen_commit", "export_recipe"]
