# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How many weight loads an SGLang server logs before it holds its weights, where its launch says so.

SGLang logs ``Load weight begin`` and ``Load weight end`` on every rank once per model runner it builds: the target's,
then each draft runner's, after every rank's target load. Which draft runners a launch builds follows from its
``--speculative-algorithm`` (as of SGLang v0.5.23):

- none, ``NONE``, ``NGRAM`` and ``UNO`` build no draft runner (NGRAM drafts from the context, UNO through a LoRA on the
  target): one load;
- ``EAGLE``, its alias ``NEXTN``, ``EAGLE3``, ``STANDALONE`` and ``DSPARK`` build one: two loads (DSPARK's worker
  builds its one draft runner whatever its ``--speculative-dspark-block-size`` or other speculative flags say);
- multi-layer EAGLE (``--enable-multi-layer-eagle`` with ``EAGLE``, ``NEXTN`` or ``EAGLE3``) builds one per draft step:
  ``1 + --speculative-num-steps`` loads.

Where the launch does not settle the count, :func:`weight_loads` gives ``None`` and the caller waits for ready instead:
an algorithm not listed above (``DFLASH``, a registered plugin); multi-layer EAGLE without an explicit step
count or with adaptive steps; ``EAGLE`` or ``NEXTN`` on a model SGLang switches to multi-layer EAGLE by its architecture,
or with a draft SGLang runs as ``FROZEN_KV_MTP``, or whose architectures cannot be read; and a launch that takes its
flags from a config file. Every spelling argparse accepts counts: underscores for dashes and any unambiguous prefix.
DSPARK with pipeline parallelism builds its draft runner on the last stage only, so the other stages' ranks log one
load and the count every rank has ended stays below two: the caller reads until ready, as it does for ``None``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from inference_suite.argv import argv_flag_occurrences

#: Each flag the count depends on, with the shortest prefix of it counted as that flag. Any prefix argparse could take
#: for it is at least that long; a shorter one that argparse refuses as ambiguous only stops the server from starting.
_ALGORITHM = ("speculative-algorithm", "speculative-a")
_MULTI_LAYER = ("enable-multi-layer-eagle", "enable-m")
_NUM_STEPS = ("speculative-num-steps", "speculative-n")
_ADAPTIVE = ("speculative-adaptive", "speculative-a")
_DRAFT_MODEL = ("speculative-draft-model-path", "speculative-d")
_CONFIG_FILE = ("config", "con")

_NO_DRAFT = frozenset({"NONE", "NGRAM", "UNO"})
#: ``EAGLE`` and its alias ``NEXTN``: the spellings SGLang resolves per model, to multi-layer EAGLE or to
#: ``FROZEN_KV_MTP``.
_RESOLVED_PER_MODEL = frozenset({"EAGLE", "NEXTN"})
_MULTI_LAYER_CAPABLE = _RESOLVED_PER_MODEL | {"EAGLE3"}
#: ``DSPARK`` builds one draft runner whatever its block size (as of SGLang v0.5.23).
_ONE_DRAFT = _MULTI_LAYER_CAPABLE | {"STANDALONE", "DSPARK"}
#: Target architectures SGLang turns multi-layer EAGLE on for when the algorithm is EAGLE (it matches by substring).
_MULTI_LAYER_ARCHITECTURES = (
    "MiMoV2ForCausalLM",
    "MiMoV2FlashForCausalLM",
    "Step3p5ForCausalLM",
    "Step3p7ForConditionalGeneration",
    "GigaChat35ForCausalLM",
)
#: Draft architectures that turn EAGLE or NEXTN into ``FROZEN_KV_MTP``.
_FROZEN_KV_DRAFT_ARCHITECTURES = ("Gemma4AssistantForCausalLM", "Gemma4UnifiedAssistantForCausalLM")


def _spells(name: str, flag: tuple[str, str]) -> bool:
    full, shortest = flag
    return full.startswith(name) and len(name) >= len(shortest)


def _last(occurrences: list[tuple[str, str]], flag: tuple[str, str]) -> str | None:
    """The value of the flag's last occurrence, the one argparse keeps; ``None`` when it is not given."""
    return next((value for name, value in reversed(occurrences) if _spells(name, flag)), None)


def _architectures(model_dir: str) -> tuple[str, ...] | None:
    """The architectures ``model_dir``'s ``config.json`` names; ``None`` when it cannot be read."""
    try:
        config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    names = config.get("architectures") if isinstance(config, dict) else None
    return tuple(str(name) for name in names) if isinstance(names, list) else None


def _names_any(architectures: tuple[str, ...] | None, listed: tuple[str, ...]) -> bool:
    """Whether any architecture contains a listed name; an unknown list counts as naming one."""
    return architectures is None or any(name in arch for arch in architectures for name in listed)


def _multi_layer_loads(occurrences: list[tuple[str, str]]) -> int | None:
    steps = _last(occurrences, _NUM_STEPS)
    if _last(occurrences, _ADAPTIVE) is not None or steps is None or not steps.isdigit() or int(steps) < 1:
        return None
    return 1 + int(steps)


def _resolved_per_model(occurrences: list[tuple[str, str]], model_path: str) -> bool:
    """Whether SGLang may give this EAGLE or NEXTN launch other draft runners than one, by the target's or the draft's
    architecture (or because either cannot be read)."""
    if _names_any(_architectures(model_path), _MULTI_LAYER_ARCHITECTURES):
        return True
    draft = _last(occurrences, _DRAFT_MODEL)
    return bool(draft) and _names_any(_architectures(str(draft)), _FROZEN_KV_DRAFT_ARCHITECTURES)


def weight_loads(argv: Sequence[str], model_path: str) -> int | None:
    """How many weight loads every rank of the server ``argv`` starts on ``model_path`` logs before it holds its
    weights, its draft's included; ``None`` when the launch does not settle it (see the module docstring)."""
    occurrences = argv_flag_occurrences(argv)
    if _last(occurrences, _CONFIG_FILE) is not None:
        return None
    algorithm = (_last(occurrences, _ALGORITHM) or "NONE").upper()
    if algorithm in _NO_DRAFT:
        return 1
    if algorithm not in _ONE_DRAFT:
        return None
    if algorithm in _MULTI_LAYER_CAPABLE and _last(occurrences, _MULTI_LAYER) is not None:
        return _multi_layer_loads(occurrences)
    if algorithm in _RESOLVED_PER_MODEL and _resolved_per_model(occurrences, model_path):
        return None
    return 2
