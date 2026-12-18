# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GEAK's end-to-end interface, through which an autonomous branch runs a GEAK checkout.

GEAK's ``interface/run_e2e.py <handoff.json> <result.json>`` (its ``interface/run_e2e.md``) reads a handoff and writes
its result when its run ends, in the result schema its ``SCHEMA_VERSION`` declares. A result of the workflow's own
return (``result_source`` ``workflow_return``) has in ``accepted_config`` what its servers run the accepted state
with: ``flags``, and ``env_map``, its environment split and checked, both grown from the handoff's ``accepted_flags``
and ``accepted_env``, unless a ``baseline_env_spec`` or ``launch_recipe`` lays its own launch under them or a
``max_model_len`` or ``mem_fraction`` is folded into them. MB sets the two to the launch the agent is served and leaves
the other four out, so that config is whole; a variable GEAK could not split (``env_unparsed``) runs as served. A
result GEAK salvaged from its run directory holds what its recovery could find, often only what tuning added: only the
kernel tables its environment loads are read from it, as additions.
MB also fixes the rest of what the result is read by, whatever the onboarding model answers: where the handoff, the
result and GEAK's run directory (``exp_root``) are, the command, its budget, each new ``accepted_config`` of the result
as a keep, and the result as the keep's config. The model writes what takes reading the spec: the handoff's other
fields and the install.

A checkout with GEAK's runner that declares another result schema is onboarded as any agent, with a WARNING.
"""

from __future__ import annotations

import json
import logging
import math
import re
import shlex
import stat
from dataclasses import dataclass, replace
from pathlib import Path

from hyperloom.specialist.agent_manifest import CHECKOUT, AgentManifest, ConfigSource, KeepSignal
from hyperloom.specialist.agent_spec import AgentSpec
from hyperloom.specialist.component_agent import MB_DIR

log = logging.getLogger(__name__)

RUNNER = "interface/run_e2e.py"
#: The result schema whose ``accepted_config`` MB reads.
RESULT_SCHEMA = 2
HANDOFF_FILE = f"{MB_DIR}/geak-handoff.json"
RESULT_FILE = f"{MB_DIR}/geak-result.json"
PAUSE_FILE = f"{RESULT_FILE}.paused.json"
_CHECKPOINT = " --checkpoint-search"
_RESUME = " --resume-search"
_SEARCH_VERSION = 1
_ENCODING = "utf-8"
#: Where GEAK's runs go, below the checkout, where the agent's own files are read from; GEAK wants it named ``geak``.
RUN_DIR = f"{MB_DIR}/geak"
#: Where a keep's launch is read: the result's ``accepted_config``, whole over the seed MB gives, of the workflow's own
#: return; of a salvaged result, only its kernel tables.
RESULT_CONFIG = ConfigSource(
    RESULT_FILE,
    "accepted_config.flags",
    "accepted_config.env_map",
    CHECKOUT,
    where={"result_source": "workflow_return"},
    unparsed="accepted_config.env_unparsed",
)
#: The handoff fields that lay a launch of their own under ``accepted_flags`` and ``accepted_env``, or fold their value
#: into the flags.
_OWN_LAUNCH = ("baseline_env_spec", "launch_recipe", "max_model_len", "mem_fraction")
_DECLARED = re.compile(r"^SCHEMA_VERSION = (\d+)$", re.MULTILINE)
#: The longest budget GEAK is given: its Node timers fire at once past 2^31-1 ms, about 24.8 days.
MAX_BUDGET_SECONDS = 20 * 24 * 3600


def runs_geak_interface(checkout: Path) -> bool:
    """Whether ``checkout`` is GEAK's, with a runner that writes the result schema MB reads; a WARNING says what it
    declares when it has the runner and another schema."""

    runner = checkout / RUNNER
    if not runner.is_file():
        return False
    declared = _DECLARED.search(runner.read_text(encoding=_ENCODING, errors="replace"))
    if declared is not None and int(declared[1]) == RESULT_SCHEMA:
        return True
    said = f"result schema {declared[1]}" if declared else "no SCHEMA_VERSION"
    log.warning(
        "%s declares %s, not the result schema %d MB reads GEAK's keeps by: the onboarding model writes its manifest",
        runner,
        said,
        RESULT_SCHEMA,
    )
    return False


def geak_prompt(spec: AgentSpec, checkout: Path) -> str:
    """What the onboarding model is told of the GEAK ``checkout`` for ``spec``."""

    return GEAK_PROMPT.format(
        runner=RUNNER, handoff=HANDOFF_FILE, runs=checkout / RUN_DIR, launch=_launch(spec, checkout)
    )


def with_geak_interface(manifest: AgentManifest, spec: AgentSpec, checkout: Path) -> AgentManifest:
    """``manifest``, the onboarding model's for the GEAK ``checkout``, run through GEAK's interface for ``spec``."""

    served = shlex.join(f"{name}={value}" for name, value in spec.served_envs.items())
    given = {name: value for name, value in manifest.config.items() if name not in _OWN_LAUNCH}
    seeded = {"accepted_flags": spec.served_args, "accepted_env": served, "exp_root": str(checkout / RUN_DIR)}
    return replace(
        manifest,
        config_file=HANDOFF_FILE,
        config={**given, **seeded},
        launch=_launch(spec, checkout),
        resume="",
        keep=KeepSignal(RESULT_FILE, "accepted_config"),
        config_source=RESULT_CONFIG,
        summary_field="result_source",
        snapshots=None,
    )


def _launch(spec: AgentSpec, checkout: Path) -> str:
    """GEAK's command, its budget the time left to ``spec``'s deadline each time it starts, a restart after a crash
    included, at most :data:`MAX_BUDGET_SECONDS` and at least a second: GEAK reads a budget below 1 as none and runs
    its own default."""

    left = f"(left = {int(spec.deadline)} - $(date +%s))"
    budget = f"$(( {left} > {MAX_BUDGET_SECONDS} ? {MAX_BUDGET_SECONDS} : left > 1 ? left : 1 ))"
    command = f"{shlex.join(['python3', RUNNER, HANDOFF_FILE, RESULT_FILE])} --timeout-s {budget}"
    if spec.shared:
        lines = (checkout / RUNNER).read_text(encoding=_ENCODING, errors="replace").splitlines()
        if f"SEARCH_CHECKPOINT_VERSION = {_SEARCH_VERSION}" in lines:
            return command + _CHECKPOINT
    return command


def checkpointed(manifest: AgentManifest) -> bool:
    """Only the shared GEAK command has a handback protocol, separate from crash recovery."""
    return manifest.config_source == RESULT_CONFIG and manifest.launch.endswith(_CHECKPOINT)


def resume_search(manifest: AgentManifest) -> str:
    """Keep the original command's absolute timeout calculation."""
    return manifest.launch.removesuffix(_CHECKPOINT) + _RESUME


@dataclass(frozen=True)
class GeakPause:
    """A scheduler pause, not a keep. GEAK verifies the checkpoint and handoff before consuming the marker."""

    deadline: float
    eval_dir: Path
    digest: str

    @classmethod
    def read(cls, checkout: Path) -> GeakPause | None:
        marker = checkout / PAUSE_FILE
        try:
            if (checkout / RESULT_FILE).exists() or not stat.S_ISREG(marker.lstat().st_mode):
                return None
            data = json.loads(marker.read_text(encoding=_ENCODING))
            if not isinstance(data, dict) or data.get("status") != "paused":
                return None
            if type(data["version"]) is not int or data["version"] != _SEARCH_VERSION:
                return None
            digest, deadline = data["checkpoint_sha256"], data["deadline"]
            if not re.fullmatch("[0-9a-f]{64}", digest):
                return None
            if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= 0:
                return None
            run = Path(data["eval_dir"])
            if not run.is_absolute() or not run.is_dir() or (checkout / RUN_DIR).resolve() not in run.resolve().parents:
                return None
            return cls(deadline, run, digest)
        except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError):
            return None


GEAK_PROMPT = """
This checkout is GEAK, which MB runs through its end-to-end interface, {runner} (interface/run_e2e.md documents it).
Your "config" is the handoff.json it reads, for the spec above. MB writes it to "{handoff}", sets its "accepted_flags"
and "accepted_env" to "served_args" and "served_envs" and its "exp_root" to {runs}, leaves out any "baseline_env_spec",
"launch_recipe", "max_model_len" and "mem_fraction", runs `{launch}` from the checkout, and reads each keep from the
result file, whatever your answer says of "config_file", "launch", "resume", "keep", "config_source", "summary_field"
and "snapshots". Make "install" ready everything that command needs.
"""


__all__ = [
    "GEAK_PROMPT",
    "GeakPause",
    "HANDOFF_FILE",
    "MAX_BUDGET_SECONDS",
    "PAUSE_FILE",
    "RESULT_CONFIG",
    "RESULT_FILE",
    "RESULT_SCHEMA",
    "RUN_DIR",
    "RUNNER",
    "checkpointed",
    "geak_prompt",
    "resume_search",
    "runs_geak_interface",
    "with_geak_interface",
]
