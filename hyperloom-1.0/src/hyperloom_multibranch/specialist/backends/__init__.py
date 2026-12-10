# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The backends a session can run on, one module each: how its agent CLI is found, wired and launched, what it reads
from its environment, the command line of a session and of an onboarding run, and where the session's single questions
are sent. Everything else reaches a backend through :data:`BACKENDS`, by its name."""

from __future__ import annotations

from collections.abc import Mapping

from hyperloom_multibranch.specialist.backends.base import AgentBackend, BackendUnavailable, SingleCall
from hyperloom_multibranch.specialist.backends.claude import Claude
from hyperloom_multibranch.specialist.backends.codex import Codex
from hyperloom_multibranch.specialist.backends.dsh import DeepSeekHarness

BACKENDS: Mapping[str, AgentBackend] = {backend.name: backend for backend in (Claude(), Codex(), DeepSeekHarness())}

__all__ = ["BACKENDS", "AgentBackend", "BackendUnavailable", "SingleCall"]
