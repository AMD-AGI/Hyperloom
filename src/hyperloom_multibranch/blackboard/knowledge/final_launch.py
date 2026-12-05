# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The launch script CLOSE leaves of the commit FINAL chose: ``MB-final/launch.sh``.

The script states the chosen commit's launch at the session's primary concurrency: the frozen base's own launch
there, with what the commit's recipe changes of it. That is the launch a test of the commit runs, less what a shell
launch file cannot carry into another session or a round sets for itself: the base's golden layer, the engine seed a
measurement pins, the flags and variables a test's harness and compiled environment add, and the runner's own. The
recipe's patches, kernel artifacts and unexpressed changes are named at its head, since a script starts a server and
rebuilds nothing. It runs as it stands and is an operator's launch file (``--reference-script``) for a session of
the same model, framework and TP; a launch such a session does not freeze as written (a flag its file does not read
back, a variable its freeze refuses) is still written, and the report says why.

:func:`final_launch_script` reads nothing but its arguments, so a report rebuilt from a session's files renders the
same script. :func:`write_launch_script` is CLOSE's step: it removes the script an earlier CLOSE left before it
writes, so a session without a final choice, or one whose script cannot be written, keeps none.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from hyperloom_common.io import WriteOptions, atomic_write_text
from hyperloom.contracts.recipe import Recipe
from hyperloom.inference_optimizer.grid_server_args import base_args_not_restated, compose_server_args
from hyperloom_multibranch.blackboard.knowledge.recipe_writeback import SKIPPED
from hyperloom_multibranch.contracts.close_report import ExportsStatus
from inference_suite import LaunchScript, LaunchScriptError, render_launch_script
from inference_suite.argv import split_args_preserving_json
from inference_suite.contracts import BaseLaunch, BaseLaunchError, Redacted

NO_FINAL_CHOICE = "no final choice"
NO_BASE = "the session froze no base launch"
_GROUP_READABLE = WriteOptions(make_parents=True, group_read=True)


@dataclass(frozen=True)
class ChosenLaunch:
    """What a launch script is of: the session, the commit FINAL chose in it, that commit's recipe and the session's
    primary concurrency."""

    session_id: str
    commit: str
    recipe: Recipe
    conc: int


@dataclass(frozen=True)
class LaunchScriptExport:
    """What CLOSE did about the launch script: ``finished`` with its ``path``, ``skipped`` or ``failed`` with the
    ``reason``. ``reference_caveat`` is why a written script is no ``--reference-script`` as it stands, ``""`` when it
    is one."""

    status: str
    reason: str = ""
    path: Path | None = None
    reference_caveat: str = ""

    def to_document(self) -> dict[str, object]:
        return {
            "status": self.status,
            "reason": self.reason,
            "path": None if self.path is None else str(self.path),
            "reference_caveat": self.reference_caveat,
        }

    def line(self) -> str:
        """The CLOSE report's line."""
        if self.path is None:
            return f"Launch script: {self.status} {self.reason}".rstrip()
        caveat = f" (not a --reference-script as written: {self.reference_caveat})" if self.reference_caveat else ""
        return f"Launch script: {self.path}{caveat}"


def final_launch_script(base: BaseLaunch, chosen: ChosenLaunch) -> LaunchScript:
    """The launch script of ``chosen`` on the session's frozen ``base``.

    Raises:
        LaunchScriptError: The launch cannot be stated as a script of the base's framework.
    """
    from hyperloom.inference_optimizer.cli.base_launch import refused_base_env
    from hyperloom.orchestrator.state.base_launch import launch_change, server_base_at

    launch = chosen.recipe.launch
    seed = server_base_at(replace(base, golden_al=None), chosen.conc)
    change = launch_change(base, launch.server_args, launch.envs, launch.remove_args)
    composed = compose_server_args(
        inherited_args=base_args_not_restated(seed.args, change.args),
        variant_extra_args=change.args,
        remove_args=launch.remove_args,
    )
    args = split_args_preserving_json(composed)
    if args is None:
        raise LaunchScriptError(f"the launch arguments do not split into words: {composed}")
    credentials = {name: value for name, value in base.env.items() if isinstance(value, Redacted)}
    env = {**credentials, **seed.env, **change.env}
    return render_launch_script(base, args, env, _notes(base, chosen), refused_base_env(env))


def _notes(base: BaseLaunch, chosen: ChosenLaunch) -> list[str]:
    recipe = chosen.recipe
    notes = [
        f"The launch of commit {chosen.commit}, which FINAL chose in multi-branch session {chosen.session_id}, at "
        f"concurrency {chosen.conc}.",
        f"Base launch {base.digest()}; recipe {recipe.digest()}; image {recipe.base_image_digest}.",
        "Run it in the session's environment.",
        "It sets nothing a round sets itself (address, port, served model name, GPU mask), so the server listens on "
        "its framework's default port, and nothing a measurement adds (its engine seed, the flags and variables of "
        "its harness).",
    ]
    if base.golden_al is not None:
        notes.append(
            "The session measured under its golden acceptance layer, which a launch script does not carry: "
            f"{' '.join(base.golden_al.args)} {' '.join(sorted(base.golden_al.env))}. A session started from this "
            "script measures without it."
        )
    beyond = [
        *(
            f"patch {component.component}: {patch.path}"
            for component in recipe.components
            for patch in component.patches
        ),
        *(f"kernel {kernel.kind.value} {kernel.target}: {kernel.ref}" for kernel in recipe.kernels),
        *(f"unexpressed: {entry}" for entry in recipe.unexpressed),
    ]
    if beyond:
        notes.append("This script alone does not rebuild the measured environment. The commit's recipe also holds:")
        notes.extend(f"- {entry}" for entry in beyond)
    return notes


def write_launch_script(path: Path, toolbox: Path, chosen: ChosenLaunch | None) -> LaunchScriptExport:
    """Write the launch script of ``chosen`` on the base frozen in ``toolbox`` to ``path``, or remove an earlier one
    when there is no choice or it cannot be written. Blocks."""
    from hyperloom.orchestrator.state.base_launch import BaseLaunchMismatch, frozen_base

    try:
        path.unlink(missing_ok=True)
        if chosen is None:
            return LaunchScriptExport(SKIPPED, NO_FINAL_CHOICE)
        frozen = frozen_base(toolbox)
        if frozen is None:
            return LaunchScriptExport(ExportsStatus.FAILED.value, NO_BASE)
        script = final_launch_script(frozen.launch, chosen)
        atomic_write_text(path, script.text, options=_GROUP_READABLE)
    except (BaseLaunchMismatch, BaseLaunchError, LaunchScriptError, OSError) as exc:
        return LaunchScriptExport(ExportsStatus.FAILED.value, f"{type(exc).__name__}: {exc}")
    return LaunchScriptExport(ExportsStatus.FINISHED.value, path=path, reference_caveat=script.unread)


__all__ = ["NO_FINAL_CHOICE", "ChosenLaunch", "LaunchScriptExport", "final_launch_script", "write_launch_script"]
