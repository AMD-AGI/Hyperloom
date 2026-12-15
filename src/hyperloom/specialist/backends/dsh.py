# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Configure the DeepSeek Harness specialist bridge and its one-shot onboarding mode."""

from __future__ import annotations

import contextlib
import shutil
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom_common.llm.deepseek_session import MAX_TOKENS_ENV, DeepSeekSessionUnavailableError, messages_env
from hyperloom_common.llm.llm_config import AGENT_BACKEND_DEEPSEEK, resolve_forge_llm_model
from hyperloom.specialist.backends.base import BackendUnavailable, BridgeBackend, SingleCall

if TYPE_CHECKING:
    from hyperloom.specialist.backends.base import Wiring

#: The module a session runs as its CLI: ``python -m`` this.
MODULE = "hyperloom.specialist.backends.dsh_cli"
HOME_ENV = "DSH_HOME"
CACHE_TTL_ENV = "CLAUDE_CODE_PROMPT_CACHE_TTL"


class DeepSeekHarness(BridgeBackend):
    name = AGENT_BACKEND_DEEPSEEK
    module = MODULE
    #: The cap on the output tokens of the harness's model calls: its runtime starts below the bridge.
    operator_env = (MAX_TOKENS_ENV,)
    prompt_cache_ttl_env = (CACHE_TTL_ENV,)

    def single_call(self, env: Mapping[str, str]) -> SingleCall:
        """The harness's model on the gateway its runtime calls, over the protocol the runtime speaks to it, so a
        session on the harness needs the harness's configuration alone. Raises :class:`BackendUnavailable` when
        ``env`` configures no gateway."""
        try:
            return SingleCall(resolve_forge_llm_model(self.name, env=env), messages_env(env))
        except DeepSeekSessionUnavailableError as exc:
            raise BackendUnavailable(f"the DeepSeek Harness the specialists run cannot reach a model: {exc}") from exc

    def wire(self, wiring: Wiring) -> None:
        """Name the task's private harness home, where the runtime keeps the conversation a later launch resumes, and
        hand the bridge the MCP config, which it turns into rows of the runtime's own configuration."""
        from hyperloom.specialist.backends.dsh_launch import dsh_home

        wiring.env[HOME_ENV] = str(dsh_home(wiring.spec.workspace))
        wiring.name_mcp_config()

    def version(self, probe: Callable[[], str]) -> str:
        """The installed SDK's: the launch's program is the Python that runs the bridge, and the runtime it boots is
        the SDK's."""
        from hyperloom.specialist.backends.dsh_launch import dsh_sdk_version

        return dsh_sdk_version()

    @contextlib.contextmanager
    def onboard_home(self, log: Path) -> Iterator[Mapping[str, str]]:
        """The run's home is beside ``log``, so the conversation the runtime keeps there does not persist."""
        home = log.with_suffix(".dsh")
        try:
            yield {HOME_ENV: str(home)}
        finally:
            shutil.rmtree(home, ignore_errors=True)
