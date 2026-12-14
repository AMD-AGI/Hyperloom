# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the environment says about the agents' credential, by name.

A campaign's agents run on the Claude backend and sign in with what the environment holds: 2.0 keeps no credential
and reads none from a file. ``hyperloom setup`` and ``hyperloom check`` ask here whether a campaign could sign in,
and are told what is set that 2.0 does not use, so that a user who brings a Hyperloom 1.x environment learns it
before a campaign and not from one that fails.

Only names are ever returned. A value is looked at to tell whether it is set, and for one thing more: whether
``ANTHROPIC_BASE_URL`` names Anthropic's own endpoint.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from hyperloom_common.llm import llm_config

#: The models of 1.x's other backends: set, they are named as not used.
OTHER_MODELS = ("CODEX_MODEL", "DSH_MODEL")
#: The words of every refusal of another backend, here as at a campaign's start.
CLAUDE_ONLY = "2.0's agents run on the Claude backend only"


@dataclass(frozen=True)
class Survey:
    """What was found, by name."""

    #: The Anthropic-side credentials that are set, in the order they take precedence.
    names: tuple[str, ...] = ()
    #: Whether a campaign's agents have something to sign in with.
    credentialed: bool = False
    #: Why not, in a clause, when the reason is more than "none is set"; "" otherwise.
    why_not: str = ""
    #: The backend the environment asks for, when it is one 2.0 refuses; "" otherwise.
    other_backend: str = ""
    #: What is set that 2.0 does not use, or has not been tried with: one line each.
    notes: tuple[str, ...] = ()

    @property
    def ready(self) -> bool:
        return self.credentialed and not self.other_backend


def survey(environ: Mapping[str, str]) -> Survey:
    """Look at ``environ`` for the agents' credential, and change nothing."""

    def has(name: str) -> bool:
        return bool((environ.get(name) or "").strip())

    names = tuple(name for name in llm_config.ANTHROPIC_CREDENTIAL_ENV_ORDER if has(name))
    credentialed = llm_config.anthropic_agent_credentialed(environ)
    backend = (environ.get(llm_config.AGENT_BACKEND_ENV) or "").strip().lower()
    other_backend = backend if backend and backend != llm_config.AGENT_BACKEND_CLAUDE else ""
    openai = llm_config.has_openai_side(environ)

    why_not = ""
    if not credentialed and has("ANTHROPIC_BASE_URL"):
        why_not = "ANTHROPIC_BASE_URL is set with no key for it"
    elif not credentialed and openai:
        why_not = f"only the OpenAI side is set, and {CLAUDE_ONLY}"

    notes: list[str] = []
    if credentialed:
        token = has(llm_config.CLAUDE_OAUTH_TOKEN_ENV)
        key = any(has(name) for name in llm_config.ANTHROPIC_SYNTHESIZABLE_KEY_ENVS)
        own_endpoint = llm_config.resolve_anthropic_base_url(environ) == llm_config.DEFAULT_ANTHROPIC_BASE_URL
        if token and key:
            notes.append(
                f"{llm_config.CLAUDE_OAUTH_TOKEN_ENV} is set beside a key: the key takes precedence, as in 1.x; "
                "unset the one that is not meant"
            )
        elif token and not own_endpoint:
            notes.append(
                f"{llm_config.CLAUDE_OAUTH_TOKEN_ENV} signs in at Anthropic's own endpoint only, and "
                "ANTHROPIC_BASE_URL names another"
            )
        if not names:
            notes.append("no key is named: a managed gateway is switched on, which 2.0 has not been tried with")
        if openai:
            notes.append("the OpenAI side is set (OPENAI_BASE_URL, OPENAI_API_KEY): 2.0 does not use it")
    notes += [f"{name} is set: 2.0 does not use it" for name in OTHER_MODELS if has(name)]
    return Survey(
        names=names, credentialed=credentialed, why_not=why_not, other_backend=other_backend, notes=tuple(notes)
    )


__all__ = ["CLAUDE_ONLY", "OTHER_MODELS", "Survey", "survey"]
