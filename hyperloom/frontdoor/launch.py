# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The base launch: the flags and the environment the server is started with, before the campaign changes anything.

It is a ``base_launch.json`` (``hyperloom-base-launch/1``), as in Hyperloom 1.x, from one of three places:

- ``--reference-script`` naming a frozen ``base_launch.json``, as a Hyperloom session writes one: taken as it is;
- ``--reference-script`` naming the operator's own launch file (a shell script, say): ``inference_suite`` reads it
  and writes the base launch;
- nothing: ``inference_suite`` resolves the base launch from the recipe sources for the model, the framework and
  the card, and from its default table when no recipe serves them.

``--server-args`` and ``--extra-env`` are added after the base launch's.

The engine places some of the launch itself: where the server listens, the model and its served name, and for vLLM
the tensor-parallel size. Those flags are taken out of the base launch here, with the flags and variables the
launch's own ``runner_owned`` names and the GPU masks.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused, agentx
from hyperloom.frontdoor.card import Card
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
#: The flag each framework's server reads the tensor-parallel size from. SGLang 1.0 declares `--tp-size` and
#: `--tensor-parallel-size` and no `--tp`, which 0.5 took; `--tp-size` is in both.
TP_FLAG = {"vllm": "--tensor-parallel-size", "sglang": "--tp-size"}
GPU_MASKS = frozenset({"ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"})
MAX_MODEL_LEN = "--max-model-len"

_HUB_SNAPSHOT = re.compile(r"models--([^/]+?)--([^/]+)/snapshots/[^/]+/?$")
_PLAIN = re.compile(r"[A-Za-z0-9_@%+=:,./-]+")


@dataclass(frozen=True)
class Launch:
    """What the server is started with, and the tensor-parallel size it runs at."""

    flags: str
    env: dict[str, str]
    tp: int
    #: The base launch, which the session keeps as its ``base_launch.json``.
    document: dict[str, Any]
    #: Where the base launch came from: the record's own ``source.kind``, or ``frozen`` for a file given as it is.
    kind: str = ""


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


def frozen(path: Path) -> dict[str, Any] | None:
    """The frozen base launch in ``path``, or ``None`` when the file is something else: the operator's own launch
    file, which ``inference_suite`` reads. Refuses a file that is missing."""
    if not path.is_file():
        raise Refused(f"--reference-script {path} is not a file")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    return record if isinstance(record, dict) and record.get("schema") == SCHEMA else None


def model_id(model: str) -> str:
    """The name recipe sources are asked for the model by: its hub id when the path or the name says one, else the
    last part of its path."""
    text = model.strip().rstrip("/")
    snapshot = _HUB_SNAPSHOT.search(text + "/")
    if snapshot:
        return f"{snapshot.group(1)}/{snapshot.group(2)}"
    if text.count("/") == 1 and not text.startswith((".", "~")) and not Path(text).exists():
        return text
    return text.rsplit("/", 1)[-1]


def query(campaign: Campaign, recorded: Mapping[str, Any], card: Card) -> dict[str, Any]:
    """The question ``inference_suite`` resolves a base launch for (its ``LaunchQuery``): the campaign's workload at
    its point, on its card. A fixed workload names its sequence shape; an AgentX replay names none. The sizes are the
    operator's only when the command line gave them."""
    fixed = campaign.workload != agentx.AGENTX
    return {
        "model_id": campaign.model_id or model_id(campaign.model),
        "framework": campaign.framework,
        "board": campaign.gpu_type,
        "workload": campaign.workload,
        "concurrencies": [campaign.conc],
        "tp": campaign.tp,
        "ep": recorded.get("ep"),
        "isl": campaign.isl if fixed else None,
        "osl": campaign.osl if fixed else None,
        "gfx": card.gfx,
        "memory_mib": card.memory_mib,
    }


def run_suite(argv: Sequence[str], environ: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    """Run ``python -m inference_suite`` with ``argv``, from this tree or from where it is installed."""
    here = str(Path(__file__).resolve().parents[2])
    env = dict(environ)
    env["PYTHONPATH"] = os.pathsep.join(part for part in (here, environ.get("PYTHONPATH", "")) if part)
    return subprocess.run(
        [sys.executable, "-m", "inference_suite", *argv], env=env, capture_output=True, text=True, check=False
    )


def resolved(
    campaign: Campaign,
    recorded: Mapping[str, Any],
    card: Card,
    environ: Mapping[str, str],
    *,
    user_file: Path | None = None,
) -> dict[str, Any]:
    """The base launch ``inference_suite`` resolves for ``campaign``: from the operator's ``user_file`` when there
    is one, else from the recipe sources, else from its default table. Refuses when it resolves none."""
    if not campaign.gpu_type:
        raise Refused(
            "the base launch is resolved for a kind of GPU, and no card could be read here: pass --gpu-type",
        )
    gpus = int(recorded.get("gpus_per_node") or card.count or campaign.tp or 1)
    with tempfile.TemporaryDirectory(prefix="hyperloom-launch-") as scratch:
        asked, out = Path(scratch) / "query.json", Path(scratch) / "base_launch.json"
        asked.write_text(json.dumps(query(campaign, recorded, card)), encoding="utf-8")
        argv = ["resolve", "--query", str(asked), "--gpus", str(gpus), "--out", str(out)]
        if user_file is not None:
            argv += ["--user-file", str(user_file)]
        if recorded.get("inferencex_commit"):
            argv += ["--inferencex-commit", str(recorded["inferencex_commit"])]
        done = run_suite(argv, environ)
        record = None
        if done.returncode == 0 and out.is_file():
            try:
                record = json.loads(out.read_text(encoding="utf-8"))
            except ValueError:
                record = None
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        said = [line for line in (done.stderr or done.stdout or "").strip().splitlines() if line.strip()][-8:]
        raise Refused(
            "no base launch could be resolved for this run"
            + (f" from {user_file}" if user_file is not None else "")
            + ":",
            *(said or [f"inference_suite resolve exited {done.returncode} and said nothing"]),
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


def record_words(record: Mapping[str, Any], framework: str) -> tuple[list[str], str | None]:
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


def record_env(record: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, str]:
    """The frozen launch's environment: its own values, with a value it keeps as a hash taken from ``environ``."""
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


def resolve(
    campaign: Campaign,
    environ: Mapping[str, str] | None = None,
    *,
    recorded: Mapping[str, Any] | None = None,
    card: Card | None = None,
) -> Launch:
    """The launch of ``campaign``: its base launch, with ``--server-args`` and ``--extra-env`` after it."""
    environ = os.environ if environ is None else environ
    framework = campaign.framework
    record = None
    path = None
    kind = "frozen"
    if campaign.reference_script:
        path = Path(campaign.reference_script).expanduser()
        record = frozen(path)
    if record is None:
        record = resolved(campaign, recorded or {}, card or Card(), environ, user_file=path)
        source = record.get("source")
        kind = str(source.get("kind") or "resolved") if isinstance(source, dict) else "resolved"

    asked = record.get("query") if isinstance(record.get("query"), dict) else {}
    if asked.get("workload") and asked["workload"] != campaign.workload:
        raise Refused(
            f"the base launch is for a {asked['workload']} workload, and this run's is {campaign.workload}: "
            "a round is measured on a base launch of its own workload"
        )
    theirs = record.get("framework")
    if isinstance(theirs, str) and theirs.lower() != framework:
        raise Refused(f"the base launch is for {theirs}, and this run's framework is {framework}")
    _entrypoint(record, framework)
    words, named_tp = record_words(record, framework)
    env = record_env(record, environ)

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
    return Launch(flags=flags, env=env, tp=tp, document=record, kind=kind)


#: The names these two had before other modules read a frozen launch with them.
_record_words, _record_env = record_words, record_env

__all__ = [
    "ENTRYPOINTS",
    "Launch",
    "SCHEMA",
    "frozen",
    "groups",
    "join_words",
    "model_id",
    "query",
    "record_env",
    "record_words",
    "resolve",
    "resolved",
    "run_suite",
    "split_words",
]
