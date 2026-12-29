# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Publish the inference_suite staging this host's runners run, into ``<runner cache>/inference-suite/``.

A session publishes it before its toolbox is built, never at import time and never in a runner: the staging of the
``inference_suite`` this interpreter imports (:func:`publish_own_inference_suite`), run as ``python -m
inference_suite publish``. It downloads the pinned CPython build and the client lock's wheels, verifies both by
sha256, fetches InferenceX at its pin, and publishes the staging by rename under its staging key
(:func:`inference_suite.staging_key`). A staging already published is verified and used as it is.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import inference_suite
from hyperloom.measure.runner.tools import INFERENCE_SUITE_DIR
from hyperloom_common.checkout import import_roots

__all__ = ["SuitePublishError", "publish_own_inference_suite"]

_TAIL = 2000


class SuitePublishError(Exception):
    """The commit's inference_suite staging could not be published; the message says why."""


def publish_own_inference_suite(cache_root: Path) -> Path:
    """Publish the staging of the inference_suite this interpreter imports below ``cache_root``; returns the published
    directory.

    Raises:
        SuitePublishError: The publish command failed (its ``staging_missing`` line is in the message).
    """
    return _publish(import_roots(Path(inference_suite.__file__).resolve().parent), cache_root)


def _publish(packages: Sequence[Path], cache_root: Path) -> Path:
    argv = [sys.executable, "-m", "inference_suite", "publish", "--stagings", str(cache_root / INFERENCE_SUITE_DIR)]
    # The publish runs the installed package's source, which must not gain bytecode files from it.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, packages)), "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        done = subprocess.run(argv, capture_output=True, text=True, check=False, env=env)
    except OSError as exc:
        raise SuitePublishError(f"publishing the inference_suite staging failed: {exc}") from exc
    if done.returncode != 0:
        raise SuitePublishError(
            f"publishing the inference_suite staging exited {done.returncode}: {done.stderr.strip()[-_TAIL:]}"
        )
    return Path(done.stdout.strip())
