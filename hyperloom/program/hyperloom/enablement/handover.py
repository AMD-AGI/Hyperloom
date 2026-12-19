# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Write what a run hands over, in ``<out>/handover/``.

``verdict.json`` is always there: whether the combo is enabled and why the run ended. An enabled combo also leaves
``base_launch.json``, the launch its passing baseline was measured with as a base launch record a multi-branch
session takes as ``--reference-script``, and ``patches/<component>/NNNN-<name>.patch``, the patches of its accepted
recipe, each relative to its component's upstream repository and numbered in the order they apply. The patches are
laid over the installed packages when the run ends, and the record names them, with the setup commands, the whole
files and the installs the run left there, as unexpressed. A combo that left any of them also leaves what rebuilds
its environment (:mod:`~hyperloom.enablement.rebuild`).
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from hyperloom.enablement.bringup.launch import HANDOVER_DIR, PATCHES_DIR
from hyperloom.launch.frozen_base import BASE_LAUNCH_FILE
from hyperloom.measure.compile import BlobStore
from hyperloom_common.io import atomic_write_json
from hyperloom.enablement.driver import Ending
from hyperloom.enablement.rebuild import write_rebuild

VERDICT_FILE = "verdict.json"


def handover_dir(out: Path) -> Path:
    """``<out>/handover/``."""
    return out / HANDOVER_DIR


def write_handover(out: Path, ending: Ending, blobs: BlobStore, stack: Mapping[str, str]) -> Path:
    """Write ``ending`` into :func:`handover_dir`, emptied first so it holds this run and nothing older, and return
    the directory; ``blobs`` holds the patches the ending's recipe names, and ``stack`` the facts of the stack the
    environment it left runs, empty when a launcher named its image.

    Raises:
        OSError: The directory cannot be written.
    """
    directory = handover_dir(out)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    if ending.base is not None:
        atomic_write_json(directory / BASE_LAUNCH_FILE, ending.base.to_document())
        if ending.left.steps or ending.left.files:
            write_rebuild(directory, ending.left, ending.base.framework, stack)
    for component in ending.recipe.components if ending.recipe is not None else ():
        for index, patch in enumerate(component.patches, start=1):
            exported = directory / PATCHES_DIR / component.component / f"{index:04d}-{PurePosixPath(patch.path).name}"
            exported.parent.mkdir(parents=True, exist_ok=True)
            exported.write_bytes(blobs.get(patch.sha256))
    atomic_write_json(directory / VERDICT_FILE, ending.verdict.to_document())
    return directory


__all__ = ["VERDICT_FILE", "handover_dir", "write_handover"]
