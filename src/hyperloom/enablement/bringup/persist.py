# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Write one bring-up attempt's observation to its session's bring-up records."""

from __future__ import annotations

from pathlib import Path

from hyperloom.enablement.bringup.boot_observation import BootObservation
from hyperloom.enablement.bringup.ladder import observation_summary
from hyperloom.enablement.bringup.trees import path_slug


def _observation_path(records: Path, output_dir: Path, attempt: int) -> Path:
    """Return ``<records>/<slot>-<digest>-<attempt>.json``."""
    slug = path_slug(str(output_dir), fallback="round")
    return records / f"{slug}-{attempt:03d}.json"


def write_boot_observation(
    observation: BootObservation,
    *,
    records: Path,
    output_dir: Path,
    attempt: int,
) -> str:
    """Persist one attempt's boot observation, returning the artifact path.

    Args:
        observation: The ``BootObservation`` to record.
        records: The directory the session keeps its bring-up records in.
        output_dir: The per-round workspace slot the attempt ran in.
        attempt: The attempt's index within that slot.

    Returns:
        str: The path the observation was written to.

    Raises:
        OSError: When the artifact cannot be written.
    """
    from hyperloom.common.session_files import shared_options
    from hyperloom_common.io import JsonFormat, atomic_write_json

    target = _observation_path(records, output_dir, attempt)
    summary = observation_summary(observation)
    atomic_write_json(target, summary, fmt=JsonFormat(trailing_newline=True), options=shared_options(summary))
    return str(target)


__all__ = ["write_boot_observation"]
