# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Write what an enabled combo hands over, under ``<session>/reports/enablement/handover/``.

``base_launch.json`` is the launch the baseline that showed the combo enabled was measured with, a base launch record
a later session takes as ``--reference-script``. ``patches/<component>/`` holds the kept patches, each relative to its
component's upstream repository and numbered in the order they were applied. The patches stay applied in the session's
environment; the record names them, and the other things the enablement left there, as unexpressed. A launch that
``--reference-script`` would refuse is not written: the patches are exported without a record.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from hyperloom.inference_optimizer.session.session_paths import enablement_dir
from hyperloom_common.io import atomic_write_json
from hyperloom_common.jsonio import read_json_strict
from inference_suite.contracts import RunLayout
from inference_suite.contracts.launch import Launch

from ...state.shared_state import SharedState
from ..artifacts import archived_patch
from hyperloom.bringup.launch import LaunchNotHandedOver, measured_base
from .patches import NamedPatch, sort_patches

log = logging.getLogger(__name__)

BASE_LAUNCH_FILE = "base_launch.json"
PATCHES_DIR = "patches"
_HANDOVER_DIR = "handover"


def handover_dir(session_dir: Path) -> Path:
    """``<session_dir>/reports/enablement/handover/``."""
    return enablement_dir(session_dir) / _HANDOVER_DIR


def _left_in_place(state: SharedState) -> tuple[str, ...]:
    """What the kept rounds left in the environment, as a recipe names what it does not carry."""
    enablement = state.enablement
    kept = {
        "patch": enablement.kept_patches,
        "kept_artifacts": enablement.kept_artifacts,
        "setup_commands": enablement.setup_commands,
    }
    return tuple(kind for kind, items in kept.items() if items)


def _kept_patches(session_dir: Path, state: SharedState) -> tuple[list[NamedPatch], list[str]]:
    """The patches the kept rounds applied, in order, read from each round's archive, and the names of those the
    archive does not hold: a copy over its size ceiling is not archived."""
    found: list[NamedPatch] = []
    missing: list[str] = []
    for kept in state.enablement.kept_rounds:
        for applied in kept["patches"]:
            copy = archived_patch(session_dir, str(kept["task_id"]), applied)
            if copy.is_file():
                found.append(NamedPatch(copy.name, copy.read_text(encoding="utf-8", errors="replace")))
            else:
                missing.append(copy.name)
    return found, missing


def _package_dir(framework_root: str) -> str:
    """The name of the directory the kept patches were applied in when that directory is a package.

    A checkout is often named like the package it holds; its patches name files from the top of the repository, so
    only a directory that is itself importable is read as one.
    """
    root = Path(framework_root)
    return root.name if (root / "__init__.py").is_file() else ""


def write_handover(session_dir: Path, state: SharedState, baseline_run_dir: str) -> None:
    """Write the launch the baseline in ``baseline_run_dir`` was measured with and the kept patches by component, into
    :func:`handover_dir`, emptied first so it holds what this end of the lane hands over and nothing older.

    A launch no base launch record can hold is logged as a WARNING and left unwritten; the patches still are.

    Raises:
        OSError: The baseline's ``launch.json`` or a round's archive cannot be read, or the directory written.
        ValueError: The measured layers do not form a base launch.
    """
    launch = Launch.from_document(read_json_strict(RunLayout(Path(baseline_run_dir)).launch))
    directory = handover_dir(session_dir)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    try:
        base = measured_base(launch, _left_in_place(state))
    except LaunchNotHandedOver as refused:
        log.warning("ENABLEMENT: the repaired launch is not written as a base launch record: %s", refused)
    else:
        atomic_write_json(directory / BASE_LAUNCH_FILE, base.to_document())
    kept, missing = _kept_patches(session_dir, state)
    sorted_patches = sort_patches(kept, _package_dir(state.enablement.framework_root))
    for component, stack in sorted_patches.stacks.items():
        (directory / PATCHES_DIR / component).mkdir(parents=True)
        for index, patch in enumerate(stack, start=1):
            exported = directory / PATCHES_DIR / component / f"{index:04d}-{patch.name}"
            exported.write_text(patch.text, encoding="utf-8")
    left_out = (*missing, *sorted_patches.unsorted)
    if left_out:
        log.warning("ENABLEMENT: kept patches not exported by component: %s", ", ".join(left_out))


__all__ = ["BASE_LAUNCH_FILE", "PATCHES_DIR", "handover_dir", "write_handover"]
