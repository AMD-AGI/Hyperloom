# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The tree a training test runs from: a copy of the framework checkout with the candidate's patches applied.

The checkout itself is never written: it is the root every recipe's patches apply to. The copy is refreshed from it
before every test (``rsync --delete``, so only what changed is copied, and a patch the previous test applied is undone),
without git metadata: a patch is applied with ``git apply`` as a plain patch tool, the same unified diff the specialists'
worktrees produce, and the Primus tree's nested Megatron-LM repository is just more files.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from hyperloom.measure.compile import BlobStore
from hyperloom_multibranch.training.planner import PatchFile

#: Directories of the checkout a test never reads: git metadata, and what earlier runs wrote.
EXCLUDED = (".git", "/output", "/logs", "/data", "__pycache__", ".pytest_cache")


class PatchDoesNotApply(Exception):
    """A patch of the candidate's stack does not apply to the checkout with the patches before it applied."""


def stage_tree(checkout: Path, staging: Path, patches: Sequence[PatchFile], blobs: BlobStore) -> None:
    """Make ``staging`` the files of ``checkout`` with ``patches`` applied in order; blocks. Raises
    :class:`PatchDoesNotApply` naming the patch and git's reason, ``staging`` then holding the patches before it."""

    staging.mkdir(parents=True, exist_ok=True)
    excludes = [f"--exclude={pattern}" for pattern in EXCLUDED]
    subprocess.run(
        ["rsync", "-a", "--delete", *excludes, f"{checkout}/", f"{staging}/"],
        check=True,
        capture_output=True,
        text=True,
    )
    # git must not take an enclosing directory's repository for the copy's: it would skip paths outside it.
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(staging.parent.resolve())}
    for patch in patches:
        with tempfile.NamedTemporaryFile(suffix=".patch") as diff:
            diff.write(blobs.get(patch.sha256))
            diff.flush()
            applied = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", diff.name],
                cwd=staging,
                env=env,
                capture_output=True,
                text=True,
            )
        if applied.returncode != 0:
            raise PatchDoesNotApply(f"{patch.component} patch {patch.path}: {applied.stderr.strip()}")


__all__ = ["EXCLUDED", "PatchDoesNotApply", "stage_tree"]
