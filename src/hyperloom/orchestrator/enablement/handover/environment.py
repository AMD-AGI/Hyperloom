# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The environment part of a handover: the setup commands that ran in place, the whole files that were installed and
the distributions the repaired server saw.

Each piece is copied into the handover directory from what the session kept; what cannot be carried (a command that
is no plain installation or holds a credential, an installed file whose copy was never archived, a runtime or a native
build the enablement provisioned, an interpreter that could not be read) is returned as unexpressed entries.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom.contracts.enablement_handover import (
    FILES_ROOT,
    SETUP_SCRIPT_FILE,
    FileRef,
    HandoverEnvironment,
    InstalledFile,
    Inventory,
    SetupScript,
    file_sha256,
)

from ...state._shared_state.enablement_round import EnablementRound
from ..artifacts import archived_artifact, archived_preimage
from ..recipe.credentials import classify_credential_class
from ..recipe.setup_allowlist import is_allowlisted_setup_command
from ..recipe.setup_ledger import command_digest

_SCRIPT_HEAD = "#!/bin/sh\nset -e\n"


@dataclass(frozen=True)
class HandedEnvironment:
    """The environment part as written, and what of the environment it does not carry."""

    environment: HandoverEnvironment
    unexpressed: tuple[str, ...]


def _ref(directory: Path, path: str) -> FileRef:
    return FileRef(path, file_sha256(directory / path))


def _setup_script(directory: Path, commands: Sequence[str]) -> tuple[SetupScript | None, list[str]]:
    """Write the commands a replay may run and that hold no credential as ``setup.sh``; the rest are unexpressed by
    the sha256 the setup ledger names them by."""
    carried = [cmd for cmd in commands if is_allowlisted_setup_command(cmd) and classify_credential_class(cmd) is None]
    left_out = [f"setup_commands:{command_digest(cmd)}" for cmd in commands if cmd not in carried]
    if not carried:
        return None, left_out
    (directory / SETUP_SCRIPT_FILE).write_text(_SCRIPT_HEAD + "".join(f"{cmd}\n" for cmd in carried), encoding="utf-8")
    script = SetupScript(_ref(directory, SETUP_SCRIPT_FILE), tuple(command_digest(cmd) for cmd in carried))
    return script, left_out


def _archived_installs(session_dir: Path, kept_rounds: Sequence[Mapping[str, Any]]) -> dict[str, Path]:
    """Where the archive keeps the file last installed at each target; a later round supersedes an earlier one."""
    archived: dict[str, Path] = {}
    for kept in kept_rounds:
        # A round the phase synthesised has no task id, no archive and no deliverables.
        for idx, artifact in enumerate(kept["artifacts"] if kept["task_id"] else ()):
            target = str(artifact["target"])
            archived[target] = archived_artifact(session_dir, str(kept["task_id"]), idx, target)
    return archived


def _installed_files(
    directory: Path, session_dir: Path, kept_rounds: Sequence[Mapping[str, Any]]
) -> tuple[tuple[InstalledFile, ...], list[str]]:
    """Copy each installed file, and the file it replaced when one was archived, into ``files/``; a target whose copy
    the archive never took (it was over the archive's size limit) is unexpressed."""
    installed: list[InstalledFile] = []
    left_out: list[str] = []
    for index, (target, copy) in enumerate(_archived_installs(session_dir, kept_rounds).items()):
        if not copy.is_file():
            left_out.append(f"kept_artifacts:{'_'.join(target.split())}")
            continue
        name = f"{FILES_ROOT}/{index:03d}_{Path(target).name}"
        (directory / FILES_ROOT).mkdir(exist_ok=True)
        shutil.copyfile(copy, directory / name)
        original = None
        if archived_preimage(copy).is_file():
            shutil.copyfile(archived_preimage(copy), archived_preimage(directory / name))
            original = _ref(directory, archived_preimage(Path(name)).as_posix())
        installed.append(InstalledFile(target, _ref(directory, name), original))
    return tuple(installed), left_out


def _changed(now: Mapping[str, str], before: Mapping[str, str]) -> dict[str, str]:
    return {name: before.get(name, "") for name in {*now, *before} if now.get(name) != before.get(name)}


def _inventory(enablement: EnablementRound, closure: Mapping[str, Any]) -> tuple[Inventory | None, list[str]]:
    """The inventory ``closure`` gives. No readable interpreter leaves the whole closure unexpressed; setup commands
    with no reading from before them leave what they changed unexpressed."""
    distributions = dict(closure.get("distributions") or {})
    if not distributions:
        return None, ["environment_closure"]
    before = dict(enablement.environment_closure_baseline.get("distributions") or {})
    inventory = Inventory(
        interpreter=str(closure["interpreter"]),
        interpreter_tag=str(closure["interpreter_tag"]),
        distributions=distributions,
        changed=_changed(distributions, before) if before else {},
    )
    return inventory, ["environment_closure:changed"] if enablement.setup_commands and not before else []


def _provisioned(enablement: EnablementRound) -> list[str]:
    """A runtime the enablement provisioned beside the image's, or a native build it made, is not handed over."""
    built = any(isinstance(row, dict) and row.get("ok") for row in enablement.build_manifest)
    return ["active_runtime"] if enablement.active_runtime or built else []


def write_environment(
    directory: Path, session_dir: Path, enablement: EnablementRound, closure: Mapping[str, Any]
) -> HandedEnvironment:
    """Write the environment part of the handover in ``directory``.

    Args:
        directory: The handover directory, which exists.
        session_dir: The session whose round archives hold the installed files.
        enablement: The session's enablement state.
        closure: The interpreter and distributions of the repaired server, ``{}`` when they could not be read.
    """
    setup, no_setup = _setup_script(directory, enablement.setup_commands)
    files, no_files = _installed_files(directory, session_dir, enablement.kept_rounds)
    inventory, no_inventory = _inventory(enablement, closure)
    return HandedEnvironment(
        HandoverEnvironment(setup=setup, files=files, inventory=inventory),
        (*no_setup, *no_files, *no_inventory, *_provisioned(enablement)),
    )


__all__ = ["HandedEnvironment", "write_environment"]
