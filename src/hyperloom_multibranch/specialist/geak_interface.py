# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GEAK's end-to-end interface, through which an autonomous branch runs a GEAK checkout.

GEAK's ``interface/run_e2e.py <handoff.json> <result.json>`` (its ``interface/run_e2e.md``) reads a handoff and writes
its result when its run ends, in the result schema its ``SCHEMA_VERSION`` declares. The result's ``accepted_config``
is what its servers run the accepted state with: ``flags``, and ``env_map``, its environment split and checked, both
grown from the handoff's ``accepted_flags`` and ``accepted_env``. MB sets those two to the launch the agent is served,
so that config is whole, and fixes the rest of what the result is read by, whatever the onboarding model answers:
where the handoff and the result are, the command, every write of the result as a keep, and the result as the keep's
config. The model writes what takes reading the spec: the handoff's other fields and the install.

A checkout with GEAK's runner that declares another result schema is onboarded as any agent, with a WARNING.
"""

from __future__ import annotations

import logging
import math
import re
import shlex
from dataclasses import replace
from pathlib import Path

from hyperloom_multibranch.specialist.agent_manifest import CHECKOUT, AgentManifest, ConfigSource, KeepSignal
from hyperloom_multibranch.specialist.agent_spec import AgentSpec
from hyperloom_multibranch.specialist.component_agent import MB_DIR

log = logging.getLogger(__name__)

RUNNER = "interface/run_e2e.py"
#: The result schema whose ``accepted_config`` MB reads.
RESULT_SCHEMA = 2
HANDOFF_FILE = f"{MB_DIR}/geak-handoff.json"
RESULT_FILE = f"{MB_DIR}/geak-result.json"
#: Where a keep's launch is read: the result's ``accepted_config``, whole over the seed MB gives.
RESULT_CONFIG = ConfigSource(RESULT_FILE, "accepted_config.flags", "accepted_config.env_map", CHECKOUT)
_DECLARED = re.compile(r"^SCHEMA_VERSION = (\d+)$", re.MULTILINE)


def runs_geak_interface(checkout: Path) -> bool:
    """Whether ``checkout`` is GEAK's, with a runner that writes the result schema MB reads; a WARNING says what it
    declares when it has the runner and another schema."""

    runner = checkout / RUNNER
    if not runner.is_file():
        return False
    declared = _DECLARED.search(runner.read_text(encoding="utf-8", errors="replace"))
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


def geak_prompt(spec: AgentSpec) -> str:
    """What the onboarding model is told of a GEAK checkout for ``spec``."""

    return GEAK_PROMPT.format(runner=RUNNER, handoff=HANDOFF_FILE, launch=_launch(spec))


def with_geak_interface(manifest: AgentManifest, spec: AgentSpec) -> AgentManifest:
    """``manifest``, the onboarding model's for a GEAK checkout, run through GEAK's interface for ``spec``."""

    served = shlex.join(f"{name}={value}" for name, value in spec.served_envs.items())
    return replace(
        manifest,
        config_file=HANDOFF_FILE,
        config={**manifest.config, "accepted_flags": spec.served_args, "accepted_env": served},
        launch=_launch(spec),
        resume="",
        keep=KeepSignal(RESULT_FILE),
        config_source=RESULT_CONFIG,
        summary_field="",
    )


def _launch(spec: AgentSpec) -> str:
    budget = ["--timeout-s", str(math.ceil(spec.seconds))] if spec.seconds else []
    return shlex.join(["python3", RUNNER, HANDOFF_FILE, RESULT_FILE, *budget])


GEAK_PROMPT = """
This checkout is GEAK, which MB runs through its end-to-end interface, {runner} (interface/run_e2e.md documents it).
Your "config" is the handoff.json it reads, for the spec above. MB writes it to "{handoff}", sets its "accepted_flags"
and "accepted_env" to "served_args" and "served_envs", runs `{launch}` from the checkout, and reads each keep from the
result file, whatever your answer says of "config_file", "launch", "resume", "keep", "config_source" and
"summary_field". Make "install" ready everything that command needs.
"""


__all__ = [
    "GEAK_PROMPT",
    "HANDOFF_FILE",
    "RESULT_CONFIG",
    "RESULT_FILE",
    "RESULT_SCHEMA",
    "RUNNER",
    "geak_prompt",
    "runs_geak_interface",
    "with_geak_interface",
]
