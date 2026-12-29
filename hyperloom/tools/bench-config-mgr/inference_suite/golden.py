# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The launch keys a golden acceptance length owns, so no layer above the base may set them.

A golden acceptance length is only valid for the draft it was recorded for (InferenceX keys its
curve by model, method and draft length), so what is drafted and how acceptance is simulated
belong to the golden layer; how fast the draft runs stays open.

:func:`real_acceptance` is the golden layer with only the simulation taken out (sglang's ``SGLANG_SIMULATE_ACC_*``
environment, vLLM's synthetic rejection sampling in ``--speculative-config``, ATOM's forced acceptance flags,
llama-server's synthetic acceptance options and their environment): the same draft, accepting what the target model
really accepts, so the server answers with the model's own text.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from inference_suite.argv import (
    SPECULATIVE_CONFIG_FLAG,
    SPECULATIVE_CONFIG_KEY_PREFIX,
    canonical_flag_name,
    is_flag,
    json_object,
    normalize_argv,
    speculative_config,
)

#: SGLang's ``--speculative-algorithm`` and the abbreviation its argparse accepts for it; the settings below key
#: either under the full name.
_SGLANG_ALGORITHM = "speculative-algorithm"
SGLANG_ALGORITHM_FLAGS = frozenset({_SGLANG_ALGORITHM, "speculative-algo"})
GOLDEN_OWNED_FLAGS = frozenset(
    {
        "speculative-num-steps",
        "speculative-num-draft-tokens",
        "speculative-eagle-topk",
        _SGLANG_ALGORITHM,
        "speculative-draft-model-path",
        "speculative-dspark-block-size",
        "num-speculative-tokens",
        "method",
        "draft-model",
        "spec-type",
        "spec-draft-model",
        "model-draft",
        "md",
        "spec-draft-n-max",
    }
)
#: ATOM's forced acceptance, ``--spec-decode-acceptance-length`` or ``--spec-decode-acceptance-rate``, and
#: llama-server's, ``--spec-synth-len`` or ``--spec-synth-rates``, which accepts drafted tokens unverified.
SIMULATED_FLAG_PREFIXES = ("spec-decode-acceptance", "spec-synth")
GOLDEN_OWNED_FLAG_PREFIXES = (*SIMULATED_FLAG_PREFIXES, "speculative-acceptance")
# InferenceX does not simulate acceptance once vLLM's adaptive verification is on, so turning it on
# silently drops the golden acceptance length.
#: vLLM's ``--speculative-config`` key naming the rejection sampler, the sampler that forces acceptance, and the key
#: holding the length it forces.
REJECTION_SAMPLER_KEY = "rejection_sample_method"
SYNTHETIC_SAMPLER = "synthetic"
SYNTHETIC_LENGTH_KEY = "synthetic_acceptance_length"
GOLDEN_OWNED_SPEC_CONFIG_KEYS = frozenset(
    {
        "method",
        "model",
        "num_speculative_tokens",
        REJECTION_SAMPLER_KEY,
        SYNTHETIC_LENGTH_KEY,
        "draft_sample_method",
        "enable_adaptive_verification",
    }
)
#: The variables llama-server reads its synthetic acceptance options from; any of them simulates.
SIMULATED_ENV_PREFIXES = ("LLAMA_ARG_SPEC_SYNTH_",)
GOLDEN_OWNED_ENV_PREFIXES = ("SGLANG_SIMULATE_ACC_", *SIMULATED_ENV_PREFIXES)
#: vLLM's ``--speculative-config`` keys that simulate acceptance: the synthetic sampler and the length it forces.
#: ``rejection_sample_method`` simulates only when it names the synthetic sampler.
SIMULATED_SPEC_CONFIG_KEYS = (REJECTION_SAMPLER_KEY, SYNTHETIC_LENGTH_KEY)


#: The settings that turn a draft on, keyed as :func:`golden_owned_settings` keys them: SGLang's algorithm, ATOM's
#: method, the method or draft model in vLLM's speculative config, llama.cpp's draft type or draft model. The
#: others only tune a draft, and an engine ignores them while none is set.
DRAFT_SWITCHES = frozenset(
    {
        f"--{_SGLANG_ALGORITHM}",
        "--method",
        f"--{SPECULATIVE_CONFIG_FLAG}.method",
        f"--{SPECULATIVE_CONFIG_FLAG}.model",
        "--spec-type",
        "--md",
        "--model-draft",
        "--spec-draft-model",
    }
)


def is_golden_owned_flag(name: str) -> bool:
    """Whether the flag ``name`` (canonical, as :func:`~inference_suite.argv.flag_occurrences` spells it) is golden's."""
    return name in GOLDEN_OWNED_FLAGS or name.startswith(GOLDEN_OWNED_FLAG_PREFIXES)


def golden_owned_settings(occurrences: list[tuple[str, str]], envs: Mapping[str, object]) -> dict[str, object]:
    """The golden-owned settings a launch carries, keyed by ``--flag``, ``--speculative-config.<key>`` or env name.

    A repeated flag keeps its last value, as the server parses it, and SGLang's ``--speculative-algo`` is keyed as
    ``--speculative-algorithm``, the flag it abbreviates. vLLM also takes a ``--speculative-config.<key>``
    per key, merged over the JSON object by :func:`~inference_suite.argv.speculative_config`, so both spellings land
    in the same key.
    """
    settings: dict[str, object] = {str(k): v for k, v in envs.items() if str(k).startswith(GOLDEN_OWNED_ENV_PREFIXES)}
    named = [(_SGLANG_ALGORITHM if name in SGLANG_ALGORITHM_FLAGS else name, value) for name, value in occurrences]
    settings.update({f"--{name}": value for name, value in dict(named).items() if is_golden_owned_flag(name)})
    config = speculative_config(occurrences)
    settings.update(
        {f"--{SPECULATIVE_CONFIG_FLAG}.{key}": config[key] for key in GOLDEN_OWNED_SPEC_CONFIG_KEYS & config.keys()}
    )
    return settings


def _simulates(key: str, value: object) -> bool:
    """Whether the speculative-config ``key`` set to ``value`` simulates acceptance."""
    if key == REJECTION_SAMPLER_KEY:
        return value == SYNTHETIC_SAMPLER
    return key in SIMULATED_SPEC_CONFIG_KEYS


def _groups(args: Sequence[str]) -> list[tuple[str, list[str]]]:
    groups: list[tuple[str, list[str]]] = []
    for token in args:
        if is_flag(token) or not groups:
            groups.append((token, []))
        else:
            groups[-1][1].append(token)
    return groups


def _without_simulation(flag: str, values: list[str]) -> list[str] | None:
    """The values of the golden flag group ``flag`` with its simulation taken out; ``None`` drops the whole group."""
    name = canonical_flag_name(flag)
    if name.startswith(SIMULATED_FLAG_PREFIXES):
        return None
    if name.startswith(SPECULATIVE_CONFIG_KEY_PREFIX):
        key = name.removeprefix(SPECULATIVE_CONFIG_KEY_PREFIX).replace("-", "_")
        return None if _simulates(key, values[0] if values else "") else values
    if name != SPECULATIVE_CONFIG_FLAG or len(values) != 1 or not (config := json_object(values[0])):
        return values
    return [json.dumps({key: value for key, value in config.items() if not _simulates(key, value)})]


def real_acceptance(args: Sequence[str], env: Mapping[str, str]) -> tuple[tuple[str, ...], dict[str, str]]:
    """The golden layer ``args`` and ``env`` less its acceptance simulation, every other key kept: no
    ``SGLANG_SIMULATE_ACC_*`` variable, in vLLM's ``--speculative-config`` (the JSON object, or its per-key flags)
    no synthetic ``rejection_sample_method`` and no ``synthetic_acceptance_length``, no ATOM
    ``--spec-decode-acceptance-*`` flag, and no llama-server ``--spec-synth-*`` flag or ``LLAMA_ARG_SPEC_SYNTH_*``
    variable. The draft, its length and its method stay as the golden layer names them."""
    kept: list[str] = []
    for flag, values in _groups(args):
        if not is_flag(flag):
            kept.append(flag)
            continue
        left = _without_simulation(flag, values)
        if left is not None:
            kept.extend((flag, *left))
    owned_env = {name: value for name, value in env.items() if not name.startswith(GOLDEN_OWNED_ENV_PREFIXES)}
    return normalize_argv(kept), owned_env


__all__ = [
    "DRAFT_SWITCHES",
    "GOLDEN_OWNED_ENV_PREFIXES",
    "GOLDEN_OWNED_FLAGS",
    "GOLDEN_OWNED_FLAG_PREFIXES",
    "GOLDEN_OWNED_SPEC_CONFIG_KEYS",
    "REJECTION_SAMPLER_KEY",
    "SGLANG_ALGORITHM_FLAGS",
    "SIMULATED_ENV_PREFIXES",
    "SIMULATED_SPEC_CONFIG_KEYS",
    "SYNTHETIC_LENGTH_KEY",
    "SYNTHETIC_SAMPLER",
    "golden_owned_settings",
    "is_golden_owned_flag",
    "real_acceptance",
]
