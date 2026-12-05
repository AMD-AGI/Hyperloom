# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Write an enablement's handover directory, ``<session>/reports/enablement/handover/``.

An enabled combo hands over the launch its baseline was measured with, its kept patches sorted by component, what
changed its environment in place and the verdict; one that was not enabled hands over its verdict alone. The source
patches stay applied in the session's environment, and every component says so.

The lane writes the handover when it ends. A session whose lane left none, because it never opened or was cut short,
gets one from :func:`write_session_handover` once the session has stopped.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom.common.active_image_env import IMAGE_DIGEST_VAR, IMAGE_REF_VAR
from hyperloom.common.outside_facts import component_layouts
from hyperloom.contracts.enablement_handover import (
    BASE_LAUNCH_FILE,
    Handover,
    HandoverComponent,
    HandoverEnvironment,
    HandoverIdentity,
    ORIGIN_NONE,
    Rebuild,
    Verdict,
    file_sha256,
    write_handover,
)
from hyperloom.contracts.recipe import PATCH_ROOT, PatchRef
from hyperloom.inference_optimizer import __version__
from hyperloom.inference_optimizer.breakdown.recorder import enablement_event
from hyperloom.inference_optimizer.breakdown.stop_reasons import outcome_status
from hyperloom.inference_optimizer.session.session_paths import enablement_dir
from hyperloom_common.io import atomic_write_json
from hyperloom_common.jsonio import read_json_strict
from inference_suite.contracts import BaseLaunch, RunLayout
from inference_suite.contracts.launch import Launch

from ...bringup.trees import read_trees
from ...state._shared_state.enablement_round import EnablementRound
from ...state.base_launch import BaseLaunchMismatch, frozen_base
from ..artifacts import archived_patch
from ..recipe import keep_probe
from .environment import write_environment
from .launch import measured_base
from .patches import NamedPatch, SortedPatches, sort_patches

_HANDOVER_DIR = "handover"
_UNEXPRESSED_PATCH = "patch"


class HandoverNotWritten(ValueError):
    """The session holds no fact a handover needs; the message names it."""


@dataclass(frozen=True)
class LaneEnd:
    """How the enablement lane ended: what opened it, and the reason the session stopped when it was not enabled."""

    origin: str
    stop_reason: str = ""


@dataclass(frozen=True)
class MeasuredBaseline:
    """The baseline round that showed the combo enabled: its run directory, its throughput and its accuracy score."""

    run_dir: str
    throughput: float
    accuracy: float | None = None

    @classmethod
    def from_result(cls, result: Mapping[str, Any]) -> MeasuredBaseline:
        """The baseline a promoted baseline ``result`` reports."""
        accuracy = result.get("accuracy")
        return cls(
            run_dir=str(result.get("workspace") or result.get("single_workspace") or ""),
            throughput=float(result["output_throughput"]),
            accuracy=float(accuracy) if isinstance(accuracy, (int, float)) else None,
        )


def handover_dir(session_dir: Path) -> Path:
    """``<session_dir>/reports/enablement/handover/``."""
    return enablement_dir(Path(session_dir)) / _HANDOVER_DIR


def _fresh_dir(session_dir: Path) -> Path:
    """The handover directory, emptied first: a lane that ends again leaves no file of its earlier handover, and one
    whose handover cannot be written leaves a directory without ``handover.json``."""
    directory = handover_dir(session_dir)
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    return directory


def _identity(state: Any, base: BaseLaunch) -> HandoverIdentity:
    return HandoverIdentity(
        session_id=str(state.session_id),
        writer_version=__version__,
        model=base.query.model_id,
        framework=base.framework,
        board=base.query.board,
        workload=base.query.workload.value,
        tp=base.topology.tp,
        ep=base.topology.ep,
        image_ref=os.environ.get(IMAGE_REF_VAR, "").strip(),
        image_digest=os.environ.get(IMAGE_DIGEST_VAR, "").strip(),
    )


def _kept_patches(session_dir: Path, enablement: EnablementRound) -> tuple[list[NamedPatch], list[str]]:
    """The patches the kept rounds applied, in order, read from each round's archive, and the names of those the
    archive does not hold."""
    found: list[NamedPatch] = []
    missing: list[str] = []
    for kept in enablement.kept_rounds:
        # A round the phase synthesised has no task id, no archive and no deliverables.
        for applied in kept["patches"] if kept["task_id"] else ():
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


@dataclass(frozen=True)
class _SourceFacts:
    """What the session knows of the source each component's patches apply to, by the component's import name: the
    commit its tree was pinned at when the session started, and the version of its installed distribution."""

    commits: Mapping[str, str]
    versions: Mapping[str, str]


def _source_facts(session_dir: Path, closure: Mapping[str, Any]) -> _SourceFacts:
    try:
        trees = read_trees(session_dir)
    except KeyError as exc:
        raise HandoverNotWritten(f"the session's pinned trees lack the field {exc}") from exc
    distributions = closure.get("distributions") or {}
    return _SourceFacts(
        commits={Path(tree.root).name: tree.head_commit for tree in trees},
        versions={name.lower().replace("-", "_"): version for name, version in distributions.items()},
    )


def _write_components(
    directory: Path, sorted_patches: SortedPatches, facts: _SourceFacts
) -> tuple[HandoverComponent, ...]:
    components = []
    for component, stack in sorted_patches.stacks.items():
        refs = []
        for index, patch in enumerate(stack, start=1):
            path = f"{PATCH_ROOT}/{component}/{index:04d}-{patch.name}"
            (directory / path).parent.mkdir(parents=True, exist_ok=True)
            (directory / path).write_text(patch.text, encoding="utf-8")
            refs.append(PatchRef(path, file_sha256(directory / path)))
        package = component_layouts()[component].import_name
        components.append(
            HandoverComponent(
                component,
                tuple(refs),
                applied_in_place=True,
                base_commit=facts.commits.get(package, ""),
                dist_version=facts.versions.get(package, ""),
            )
        )
    return tuple(components)


def _rebuild(environment: HandoverEnvironment, unexpressed: Sequence[str]) -> tuple[Rebuild, str]:
    if unexpressed:
        return Rebuild.NO, f"the environment holds what the handover does not carry: {', '.join(unexpressed)}"
    if environment.setup is not None or environment.files:
        return (
            Rebuild.UNVERIFIED,
            "setup commands ran or files were installed in place; no clean host has replayed them",
        )
    return Rebuild.FROM_HANDOVER, "the image, the patches and the launch are everything the environment holds"


def _closure(enablement: EnablementRound, framework: str) -> Mapping[str, Any]:
    """The closure read at the KEEP, else one read now: a combo that booted without a KEEP has none on record."""
    if enablement.environment_closure:
        return enablement.environment_closure
    config = enablement.accepted_config_path or enablement.probe_config_path
    return keep_probe.probe_closure_without_keep(framework, config)


def write_enabled_handover(session_dir: Path, state: Any, baseline: MeasuredBaseline, end: LaneEnd) -> Path:
    """Write the handover of the combo ``baseline`` showed enabled; returns its directory.

    Raises:
        HandoverNotWritten: The baseline round left no ``launch.json``, or the session's pinned trees cannot be read.
        OSError: The archives cannot be read or the directory written.
        ValueError: The measured launch cannot be frozen as a base, or a part breaks the handover contract.
    """
    enablement: EnablementRound = state.enablement
    directory = _fresh_dir(session_dir)
    launch_file = RunLayout(Path(baseline.run_dir)).launch
    if not baseline.run_dir or not launch_file.is_file():
        raise HandoverNotWritten(f"the baseline round {baseline.run_dir!r} left no launch.json to hand over")
    handed_launch = measured_base(Launch.from_document(read_json_strict(launch_file)))
    closure = _closure(enablement, handed_launch.base.framework)
    atomic_write_json(directory / BASE_LAUNCH_FILE, handed_launch.base.to_document())
    kept, missing = _kept_patches(session_dir, enablement)
    sorted_patches = sort_patches(kept, _package_dir(enablement.framework_root))
    handed_environment = write_environment(directory, session_dir, enablement, closure)
    unexpressed = sorted(
        {
            *handed_launch.unexpressed,
            *handed_environment.unexpressed,
            *(f"{_UNEXPRESSED_PATCH}:{'_'.join(name.split())}" for name in (*missing, *sorted_patches.unsorted)),
        }
    )
    rebuild, reason = _rebuild(handed_environment.environment, unexpressed)
    handover = Handover(
        identity=_identity(state, handed_launch.base),
        verdict=Verdict(
            enabled=True,
            origin=end.origin,
            rebuild=rebuild,
            rebuild_reason=reason,
            baseline_throughput=baseline.throughput,
            accuracy=baseline.accuracy,
            accuracy_floor=enablement.accuracy_floor or None,
        ),
        launch=handed_launch.base.digest(),
        components=_write_components(directory, sorted_patches, _source_facts(session_dir, closure)),
        environment=handed_environment.environment,
        unexpressed=tuple(unexpressed),
    )
    write_handover(directory, handover)
    return directory


def write_stopped_handover(session_dir: Path, state: Any, end: LaneEnd) -> Path:
    """Write the handover of a combo the enablement did not enable, its verdict alone; returns its directory.

    Raises:
        HandoverNotWritten: The session holds no base launch to take its identity from, or not the one it froze.
        OSError: The directory cannot be written.
    """
    directory = _fresh_dir(session_dir)
    try:
        frozen = frozen_base(Path(session_dir))
    except BaseLaunchMismatch as exc:
        raise HandoverNotWritten(str(exc)) from exc
    if frozen is None:
        raise HandoverNotWritten("the session froze no base launch, so its handover has no identity")
    handover = Handover(
        identity=_identity(state, frozen.launch),
        verdict=Verdict(
            enabled=False,
            origin=end.origin,
            rebuild=Rebuild.NO,
            rebuild_reason="the combo was not enabled",
            stop_reason=end.stop_reason,
        ),
    )
    write_handover(directory, handover)
    return directory


def write_session_handover(session_dir: Path, state: Any) -> Path:
    """Write the handover of a stopped session whose lane left none; returns its directory.

    A session that closed on a baseline no lane had to repair hands that baseline over as it was measured. Any other
    hands over the reason it stopped, and what triggered its lane when a baseline failure did.

    Raises:
        HandoverNotWritten: The lane ended and could not write its handover, or the session lacks a fact one needs.
        OSError: The directory cannot be written.
        ValueError: A part breaks the handover contract.
    """
    enablement: EnablementRound = state.enablement
    if enablement.handover_error:
        raise HandoverNotWritten(f"the lane ended and wrote no handover: {enablement.handover_error}")
    throughput = float(state.baseline_tput or 0.0)
    if enablement.origin or outcome_status(str(state.stop_reason or ""), throughput) != "completed":
        origin = (enablement.origin or enablement_event.ORIGIN_BOOT) if enablement.triggered else ORIGIN_NONE
        return write_stopped_handover(session_dir, state, LaneEnd(origin, str(state.stop_reason or "")))
    baseline = MeasuredBaseline(
        run_dir=str(state.last_baseline.get("workspace") or ""),
        throughput=throughput,
        accuracy=float(state.baseline_accuracy) if state.baseline_accuracy else None,
    )
    # A lane that repaired this baseline closed on it and left its own handover, so nothing was repaired here.
    return write_enabled_handover(session_dir, state, baseline, LaneEnd(origin=ORIGIN_NONE))


__all__ = [
    "HandoverNotWritten",
    "LaneEnd",
    "MeasuredBaseline",
    "handover_dir",
    "write_enabled_handover",
    "write_session_handover",
    "write_stopped_handover",
]
