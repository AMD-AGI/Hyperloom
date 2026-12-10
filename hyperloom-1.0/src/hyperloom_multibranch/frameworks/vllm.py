# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""vLLM as a session's framework: its installed package is read-only in a sandbox.

How vLLM reads a launch's words before argparse does is here too: :func:`words_as_read` and the JSON value it makes of
a dotted flag (:func:`dotted_value`, :func:`merge_dotted`)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator

from hyperloom_multibranch.frameworks.base import FrameworkTraits
from inference_suite.frameworks import Framework

#: The option vLLM reads a word ``-O<rest>`` as, ``<rest>`` its value.
_OPTIMIZATION_LEVEL = "--optimization-level"


class VLLM(FrameworkTraits):
    name = Framework.VLLM
    read_only_components = ("vllm",)
    prefix_cache_counters = ("prefix_cache_queries", "prefix_cache_hits")
    image_component = "vllm"
    distribution = Framework.VLLM.value
    weight_precision_flags = {
        "--quantization": ("--quantization", "-q"),
        "--quantization-config": ("--quantization-config",),
        "--dtype": ("--dtype",),
        "the checkpoint": ("--model",),
        "the checkpoint's revision": ("--revision",),
        "--config": ("--config",),
        "--hf-config-path": ("--hf-config-path",),
        "--load-format": ("--load-format",),
        "--model-loader-extra-config": ("--model-loader-extra-config",),
    }
    config_override_flags = ("--hf-overrides",)


def words_as_read(words: Iterable[str]) -> Iterator[str]:
    """``words`` with each ``-O<rest>`` other than ``-O`` itself as ``--optimization-level <rest>`` (``-O=<rest>``
    too), as vLLM reads them before anything else."""
    for word in words:
        if word.startswith("-O") and word != "-O":
            yield _OPTIMIZATION_LEVEL
            yield word[3:] if word[2] == "=" else word[2:]
        else:
            yield word


def dotted_value(words: tuple[str, ...]) -> dict[str, object]:
    """The JSON value vLLM makes of ``--flag.a.b value``, ``words`` being ``(".a.b", "value")``:
    ``{"a": {"b": value}}``, with ``value`` read as JSON, else as its text, and a last key ending in ``+`` taking its
    comma-separated items as a list. A dotted path that ends at a key or passes through one sets it."""
    *path, last = words[0][1:].split(".")
    text = " ".join(words[1:])
    value: object
    if last.endswith("+"):
        last, value = last.removesuffix("+"), text.split(",")
    else:
        try:
            value = json.loads(text)
        except ValueError:
            value = text
    nested: dict[str, object] = {last: value}
    for key in reversed(path):
        nested = {key: nested}
    return nested


def merge_dotted(into: dict[str, object], value: dict[str, object]) -> None:
    """Merge ``value`` into ``into`` as vLLM merges dotted occurrences: an object key by key, a list appended to a list,
    anything else replacing what was there."""
    for key, item in value.items():
        current = into.get(key)
        if isinstance(item, dict) and isinstance(current, dict):
            merge_dotted(current, item)
        elif isinstance(item, list) and isinstance(current, list):
            into[key] = [*current, *item]
        else:
            into[key] = item


__all__ = ["VLLM", "dotted_value", "merge_dotted", "words_as_read"]
