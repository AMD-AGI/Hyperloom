# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Attempt-local state for one specialist integration, never shared by tasks."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...enablement.recipe.credentials import detect_credential_channels

if TYPE_CHECKING:
    from hyperloom.common.deadline import Deadline

    from ...delivery.change import ChangeWindow
    from ...delivery.ledger import WrittenFile
    from ...enablement.runtime.stack_actions import EnablementStackAction, ProvisionResult
    from ...state.shared_state import SharedState
    from hyperloom.rounds.candidate_builds import TreeBuild


@dataclass(slots=True)
class IntegrateAttempt:
    """Own the resolved inputs and acquired resources of one executor invocation."""

    task_id: str
    phase_deadline: Deadline | None = None
    #: Run inside the caller's task, so no registry row of its own ever records how this attempt ended.
    covered_step: bool = False
    specialist_task_id: str = ""
    specialist_workspace: Path | None = None
    shared_state: SharedState | None = None
    done_payload: dict[str, Any] | None = field(default_factory=dict)
    provision_result: ProvisionResult | None = None
    stack_action: EnablementStackAction | None = None
    base_sha_by_root: dict[str, str] = field(default_factory=dict)
    output_root: Path | None = None
    framework_root: Path | None = None
    applied: list[Path] = field(default_factory=list)
    #: One ``{patch, strategy, steps}`` row per applied patch that had to be merged onto the kept stack.
    merged_patches: list[dict[str, Any]] = field(default_factory=list)
    applied_artifacts: list[dict[str, Any]] = field(default_factory=list)
    extra_envs_applied: dict[str, str] = field(default_factory=dict)
    extra_server_args_applied: str = ""
    #: The round's non-default ``remove_args`` / ``unset_envs`` / ``args_mode``, applied over the base at the bench.
    launch_controls: dict[str, Any] = field(default_factory=dict)
    dropped_env_overrides: list[str] = field(default_factory=list)
    setup_commands_applied: list[str] = field(default_factory=list)
    switch_manifest: list[dict[str, Any]] = field(default_factory=list)
    pending: dict[str, Any] = field(default_factory=dict)
    #: The change window every write of this attempt to a live tree goes through, once the attempt has opened it.
    window: ChangeWindow | None = None
    #: The build of the framework server from the applied tree, in a session that builds it from source.
    native_build: TreeBuild | None = None

    @property
    def changes_framework(self) -> bool:
        """Whether this attempt put changed framework code where its server imports from: a patch
        or an artifact landed in the tree, or a setup command installed into the runtime."""
        return bool(self.applied or self.applied_artifacts or self.setup_commands_applied)

    def written(self, root: Path | None) -> tuple[WrittenFile, ...]:
        """The files this attempt's patches and artifacts wrote in ``root``, each with what it held before."""
        if self.window is None or root is None:
            return ()
        return self.window.written(root)

    @property
    def attempt_venv_root(self) -> str:
        """The acquired runtime, or no runtime when this attempt did not provision."""
        if self.provision_result is None:
            return ""
        return self.provision_result.runtime.venv_root

    @property
    def runtime_source_root(self) -> str:
        """The tree the acquired runtime imports, or no tree when this attempt did not provision."""
        if self.provision_result is None:
            return ""
        return self.provision_result.runtime.source_root

    def benchmark_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Bind the measured launch to this attempt's acquired runtime and applied source, and its server to the build
        of the applied tree, first on its ``PATH``."""
        result = {
            **params,
            "source_patches": [
                {"framework_root": str(self.framework_root), "patch_file": str(path)} for path in self.applied
            ],
        }
        if self.provision_result is not None and self.provision_result.ok:
            result["runtime_override"] = self.provision_result.runtime.to_runtime_override()
        built = self.native_build.bin if self.native_build is not None else None
        if built is not None:
            # A framework whose server is built from source acquires no runtime, so no ``path_prefix`` is set before.
            result["runtime_override"] = {**(result.get("runtime_override") or {}), "path_prefix": str(built)}
        return result

    def accepted_runtime_records(self) -> dict[str, Any]:
        """The runtime this attempt booted on, as an accepted round records it for rearm; empty when it provisioned none."""
        result = self.provision_result
        if self.stack_action is None or result is None or not result.ok:
            return {}
        return {
            "enablement_kept_stack_action": {
                **self.stack_action.to_state(),
                "resolved_ref": result.resolved_ref,
                "resolved_packages": {str(k): dict(v) for k, v in result.resolved_packages.items()},
                "credential_channels": detect_credential_channels(os.environ),
            },
            "enablement_active_runtime": result.runtime.to_state(),
            "installed_versions": dict(result.installed_versions),
        }
