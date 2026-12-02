# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The agent CLIs a specialist can run, one module each: how its program is found, what it reads from its environment
and the command line of a session and of an onboarding run. Everything else reaches a backend through
:data:`BACKENDS`, by its name."""

from __future__ import annotations

from collections.abc import Mapping

from hyperloom_multibranch.specialist.backends.base import AgentBackend, BackendUnavailable
from hyperloom_multibranch.specialist.backends.claude import Claude
from hyperloom_multibranch.specialist.backends.codex import Codex
from hyperloom_multibranch.specialist.backends.dsh import DeepSeekHarness

BACKENDS: Mapping[str, AgentBackend] = {backend.name: backend for backend in (Claude(), Codex(), DeepSeekHarness())}

__all__ = ["BACKENDS", "AgentBackend", "BackendUnavailable"]
