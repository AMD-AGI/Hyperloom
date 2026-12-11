# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The base launch: the flags and the environment the server is started with, before the campaign changes anything.

Two ways give it today:

- ``--reference-script`` naming a frozen ``base_launch.json`` (``hyperloom-base-launch/1``), as a Hyperloom session
  writes one;
- ``--server-args`` and ``--extra-env``, which are added after the frozen launch's, or are the launch when there is
  none.

The engine places some of the launch itself: where the server listens, the model and its served name, and for vLLM
the tensor-parallel size. Those flags are taken out of a frozen launch here, with the flags and variables the
launch's own ``runner_owned`` names and the GPU masks. Resolving a launch from a recipe, or from a shell script, is
not in 2.0 yet; a run that gives neither of the two ways is refused with words that say so.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused
from hyperloom.frontdoor.flags import Campaign

SCHEMA = "hyperloom-base-launch/1"

#: Each framework's server command before its arguments, as the engine starts it.
ENTRYPOINTS: dict[str, tuple[str, ...]] = {
    "vllm": ("vllm", "serve"),
    "sglang": ("python3", "-m", "sglang.launch_server"),
}
#: Flags the engine sets from its config for every framework.
OWN_FLAGS = frozenset({"--host", "--port", "--model-path", "--model", "--served-model-name"})
#: The tensor-parallel size, in every spelling.
TP_FLAGS = frozenset({"--tensor-parallel-size", "-tp", "--tp", "--tp-size"})
#: The flag each framework's server reads the tensor-parallel size from.
TP_FLAG = {"vllm": "--tensor-parallel-size", "sglang": "--tp"}
GPU_MASKS = frozenset({"ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"})
MAX_MODEL_LEN = "--max-model-len"

_TWO_WAYS = (
    "give the launch one of two ways: --reference-script <a frozen base_launch.json>, "
    "or --server-args '<the server's flags>'"
)
_PLAIN = re.compile(r"[A-Za-z0-9_@%+=:,./-]+")


@dataclass(frozen=True)
class Launch:
    """What the server is started with, and the tensor-parallel size it runs at."""

    flags: str
    env: dict[str, str]
    tp: int
    #: The frozen base launch's path, when one was given.
    record: Path | None = None


def split_words(text: str) -> list[str]:
    """Server flags as words, split as the engine splits them: on whitespace outside quotes, with one pair of outer
    quotes taken off a word, or off the value of ``--a='b'``."""
    try:
        words = shlex.split(text, posix=False)
    except ValueError:
        words = text.split()
    out = []
    for word in words:
        name, eq, value = word.partition("=") if word.startswith("-") else ("", "", word)
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        out.append(f"{name}={value}" if eq else (value if not name else word))
    return out


def join_words(words: Sequence[str]) -> str:
    """``words`` as one string that both a shell and ``split_words`` read back as the same words."""
    out = []
    for word in words:
        if _PLAIN.fullmatch(word):
            out.append(word)
        elif "'" not in word:
            out.append(f"'{word}'")
        elif not set(word) & set('"$`\\'):
            out.append(f'"{word}"')
        else:
            raise Refused(f"the launch has an argument that cannot be written as one word: {word!r}")
    return " ".join(out)


def _is_number(word: str) -> bool:
    try:
        float(word)
    except ValueError:
        return False
    return True


def groups(words: Sequence[str]) -> list[tuple[str, list[str]]]:
    """``words`` as (flag, the words that are the flag with its values), in order. ``--a=b`` is the flag ``--a``;
    words before any flag are positionals, under the flag ""."""
    out: list[tuple[str, list[str]]] = []
    for word in words:
        if word.startswith("-") and len(word) > 1 and not _is_number(word):
            out.append((word.partition("=")[0], [word]))
        elif out:
            out[-1][1].append(word)
        else:
            out.append(("", [word]))
    return out


def _value(group: tuple[str, list[str]]) -> str:
    """The value of a flag's group: after ``=``, else the word after the flag."""
    name, words = group
    _, eq, value = words[0].partition("=")
    return value if eq else (words[1] if len(words) > 1 else "")


def read_record(path: Path) -> dict[str, Any]:
    """The frozen base launch in ``path``. Refuses a file that is missing, or that is anything else."""
    if not path.is_file():
        raise Refused(f"--reference-script {path} is not a file")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        record = None
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise Refused(
            f"--reference-script {path} is not a frozen base launch ({SCHEMA})",
            f"Hyperloom 2.0 does not resolve a launch from a script yet: {_TWO_WAYS}",
        )
    return record


def _strings(value: object, what: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise Refused(f"the base launch's {what} is not a list of strings")
    return list(value)


def _entrypoint(record: Mapping[str, Any], framework: str) -> None:
    given = _strings(record.get("entrypoint"), "entrypoint")
    if not given:
        return
    same = ["python3" if word == "python" else word for word in given]
    if tuple(same) != ENTRYPOINTS[framework]:
        raise Refused(
            f"the base launch starts the server with `{' '.join(given)}`; 2.0 starts {framework} with "
            f"`{' '.join(ENTRYPOINTS[framework])}` only"
        )


def _record_words(record: Mapping[str, Any], framework: str) -> tuple[list[str], str | None]:
    """The frozen launch's words without what the engine places, and the tensor-parallel size it names."""
    golden = record.get("golden_al") if isinstance(record.get("golden_al"), dict) else {}
    owned = record.get("runner_owned") if isinstance(record.get("runner_owned"), dict) else {}
    words = _strings(record.get("args"), "args") + _strings(golden.get("args"), "golden args")
    skip = OWN_FLAGS | frozenset(_strings(owned.get("args"), "runner-owned args"))
    kept: list[str] = []
    tp = None
    for index, group in enumerate(groups(words)):
        name = group[0]
        if name in TP_FLAGS:
            tp = _value(group)
            if framework == "vllm":  # the engine writes vLLM's itself
                continue
        if name in skip or (name == "" and index == 0 and framework == "vllm"):  # vLLM's model, as a positional
            continue
        kept += group[1]
    return kept, tp


def _record_env(record: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, str]:
    golden = record.get("golden_al") if isinstance(record.get("golden_al"), dict) else {}
    owned = record.get("runner_owned") if isinstance(record.get("runner_owned"), dict) else {}
    env: dict[str, Any] = {}
    for layer in (record.get("env"), golden.get("env")):
        if isinstance(layer, dict):
            env.update(layer)
    skip = GPU_MASKS | frozenset(_strings(owned.get("env"), "runner-owned env"))
    out: dict[str, str] = {}
    for name, value in env.items():
        if name in skip:
            continue
        if isinstance(value, dict) and set(value) == {"sha256"}:
            # A value the record keeps as its hash: this process's own value, when it is the same one.
            mine = environ.get(name)
            if mine is None or hashlib.sha256(mine.encode()).hexdigest() != value["sha256"]:
                raise Refused(
                    f"the base launch keeps {name}'s value as a hash; set {name} to that value in the environment"
                )
            out[name] = mine
        else:
            out[name] = str(value)
    return out


def _tensor_parallel(campaign: Campaign, named: str | None) -> int:
    if named is not None and not (named.isdigit() and int(named) >= 1):
        raise Refused(f"the launch's tensor-parallel size is {named!r}, which is not a whole number of 1 or more")
    launch_tp = int(named) if named is not None else None
    if campaign.tp is not None and launch_tp is not None and campaign.tp != launch_tp:
        raise Refused(f"--tp {campaign.tp} differs from the launch's tensor-parallel size, {launch_tp}")
    return campaign.tp or launch_tp or 1


def resolve(campaign: Campaign, environ: Mapping[str, str] | None = None) -> Launch:
    """The launch of ``campaign``. Refuses a run that gives no launch, in words that say which two ways work."""
    environ = os.environ if environ is None else environ
    framework = campaign.framework
    record = None
    path = None
    if campaign.reference_script:
        path = Path(campaign.reference_script).expanduser()
        record = read_record(path)
    elif not campaign.server_args:
        raise Refused(f"Hyperloom 2.0 does not resolve a base launch by itself yet: {_TWO_WAYS}")

    words: list[str] = []
    env: dict[str, str] = {}
    named_tp = None
    if record is not None:
        theirs = record.get("framework")
        if isinstance(theirs, str) and theirs.lower() != framework:
            raise Refused(f"the base launch is for {theirs}, and this run's framework is {framework}")
        _entrypoint(record, framework)
        words, named_tp = _record_words(record, framework)
        env = _record_env(record, environ)

    added = groups(split_words(campaign.server_args))
    for group in added:
        if group[0] in TP_FLAGS:
            named_tp = _value(group)
    tp = _tensor_parallel(campaign, named_tp)

    parts = [join_words(words), campaign.server_args]
    names = {name for name, _ in groups(words)} | {name for name, _ in added}
    if framework == "sglang" and not names & TP_FLAGS:
        parts.append(f"{TP_FLAG['sglang']} {tp}")  # the engine leaves SGLang's size to the flags
    if campaign.max_model_len is not None:
        if framework != "vllm":
            raise Refused(f"--max-model-len is vLLM's flag; give {framework}'s own context length in --server-args")
        given = [_value(group) for group in groups(words) + added if group[0] == MAX_MODEL_LEN]
        if given and given[-1] != str(campaign.max_model_len):
            raise Refused(f"--max-model-len {campaign.max_model_len} differs from the launch's, {given[-1]}")
        if not given:
            parts.append(f"{MAX_MODEL_LEN} {campaign.max_model_len}")

    env.update(campaign.extra_env)
    for mask in GPU_MASKS & set(env):
        raise Refused(f"--extra-env sets {mask}; the cards a run sees are the ones its process sees")
    flags = " ".join(part for part in parts if part)
    if not flags:
        raise Refused("the launch leaves no server flag, and the engine needs one: add one with --server-args")
    return Launch(flags=flags, env=env, tp=tp, record=path)


__all__ = ["ENTRYPOINTS", "Launch", "SCHEMA", "groups", "join_words", "read_record", "resolve", "split_words"]
