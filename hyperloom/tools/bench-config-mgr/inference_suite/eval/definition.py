# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An eval's definition, fixed on the host before the eval process starts, and the request that process runs.

Two scores compare only under one definition digest. The eval runs in the context the server serves to one request:
the framework's context flag in the launch's final argv, the last one winning, else the model's native context,
sized as the framework's ``request_slots`` rule (:meth:`~inference_suite.frameworks.RequestSlotsFlag.per_request_context`)
computes it when registered. Every generation may take what that context leaves after :data:`PROMPT_ROOM_TOKENS`, as
InferenceX's ``run_lm_eval`` budgets it, and never more than ``max_tokens_cap``; a launch whose context is unknown or
too short for any completion budget is refused (``eval_context_too_short``).
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from hyperloom_common.checkout import PACKAGES, import_roots
from hyperloom_common.jsonio import canonical_json, read_json
from inference_suite.contracts.base_launch import document_digest
from inference_suite.contracts.config import SuiteConfig
from inference_suite.contracts.launch import EvalInvocation, Launch
from inference_suite.contracts.layout import RunLayout
from inference_suite.contracts.report import EvalDefinition, FailedStep
from inference_suite.eval.run import EvalRequest
from inference_suite.frameworks import Framework, framework_facts
from inference_suite.runtime.server import server_url

#: Tokens left for the prompt, as InferenceX's ``run_lm_eval`` leaves them.
PROMPT_ROOM_TOKENS = 4096
#: ``config.json`` keys holding a model's native context, in the order InferenceX reads them.
_NATIVE_CONTEXT_KEYS = ("max_position_embeddings", "max_sequence_length", "seq_length", "n_positions")
#: Where a model ships its chat template, newest convention first.
_CHAT_TEMPLATE_FILES = ("chat_template.jinja", "chat_template.json")
_MODEL_CLASS_FILE = Path(__file__).with_name("model.py")
#: The directory holding the ``inference_suite`` package this module was imported from, then every other directory
#: its checkout keeps the app's packages in: the suite imports more than itself.
_SOURCE_ROOTS = import_roots(Path(__file__).resolve().parents[1])
#: The eval process's program. Its first argument names the source roots, joined as an import path is: the suite's own
#: first, in the tree the eval definition hashed the model class from, then the others the suite imports from. ``-I``
#: drops PYTHONPATH, so nothing else can point it there. Only the app's packages are looked for in the roots: a root can
#: be the site-packages of the Python that serves, whose other packages are built for that Python.
_EVAL_ENTRY = f"""\
import os, sys
from importlib.machinery import PathFinder

class AppFinder:
    roots = sys.argv.pop(1).split(os.pathsep)

    @classmethod
    def find_spec(cls, name, path=None, target=None):
        return PathFinder.find_spec(name, cls.roots) if name in {PACKAGES!r} else None

sys.meta_path.insert(0, AppFinder)
from inference_suite.eval.run import main
main()
"""
_UTF8 = "utf-8"


@dataclass(frozen=True)
class StagedEval:
    """What staging fixed for the eval: the task file it scores and the lm-eval version staged."""

    task_yaml: Path
    lm_eval_version: str


@dataclass(frozen=True)
class EvalRefusal:
    """Why the eval cannot run on this launch."""

    step: FailedStep
    detail: str


@dataclass(frozen=True)
class EvalPlan:
    """The definition an eval's score belongs to, and the request the eval process runs."""

    definition: EvalDefinition
    request: EvalRequest

    @property
    def digest(self) -> str:
        return definition_digest(self.definition)

    def invocation(self, python: str, request_file: Path) -> EvalInvocation:
        """The eval process run by ``python`` on the request written to ``request_file``: it imports the suite from
        the directory this process imports it from, and what the suite imports from where this process finds it."""
        folders = os.pathsep.join(map(str, _SOURCE_ROOTS))
        return EvalInvocation((python, "-I", "-c", _EVAL_ENTRY, folders, str(request_file)), self.digest)

    def write(self, layout: RunLayout, request_file: Path) -> None:
        """Write the definition into the run_dir's eval directory and the request to ``request_file``."""
        layout.eval_dir.mkdir(parents=True, exist_ok=True)
        layout.eval_definition.write_text(canonical_json(self.definition.to_document()) + "\n", encoding=_UTF8)
        request_file.parent.mkdir(parents=True, exist_ok=True)
        request_file.write_text(canonical_json(self.request.to_document()) + "\n", encoding=_UTF8)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def definition_digest(definition: EvalDefinition) -> str:
    """The identity of ``definition``: scores with different digests do not compare."""
    return document_digest(definition.to_document())


def _native_context(model_dir: Path | None) -> int | None:
    if model_dir is None:
        return None
    config = read_json(model_dir / "config.json", {}, require_dict=True)
    text_config = config.get("text_config")
    for section in (config, text_config if isinstance(text_config, dict) else {}):
        for key in _NATIVE_CONTEXT_KEYS:
            value = section.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    return None


def served_context(launch: Launch, model_dir: Path | None) -> int | None:
    """The context ``launch`` serves to one request: its last context flag, else the model's native one, sized as the
    framework's ``request_slots`` rule (:meth:`~inference_suite.frameworks.RequestSlotsFlag.per_request_context`)
    computes it when registered; ``None`` when unknown. May be ``0`` when the total context is smaller than the slot
    count."""
    facts = framework_facts(Framework(launch.base.framework))
    if facts.server_flags is None:
        return None
    value = facts.server_flags.context_length.value(launch.argv)
    if value is not None:
        total = int(value) if value.isdigit() and int(value) > 0 else None
    else:
        total = _native_context(model_dir)
    if total is None:
        return None
    if facts.request_slots is None:
        return total
    return facts.request_slots.per_request_context(total, launch.argv)


def chat_template_sha256(model_dir: Path | None) -> str | None:
    """The sha256 of the chat template ``model_dir`` ships, or ``None`` when it ships none."""
    if model_dir is None:
        return None
    for name in _CHAT_TEMPLATE_FILES:
        path = model_dir / name
        if path.is_file():
            return _sha256(path.read_bytes())
    template = read_json(model_dir / "tokenizer_config.json", {}, require_dict=True).get("chat_template")
    return None if template is None else _sha256(canonical_json(template).encode())


def plan_eval(config: SuiteConfig, launch: Launch, staged: StagedEval, layout: RunLayout) -> EvalPlan | EvalRefusal:
    """The eval ``config`` asks of the server ``launch`` runs, or why that server cannot serve it."""
    server, settings = config.server, config.eval
    model_path = Path(server.model_path)
    model_dir = model_path if model_path.is_dir() else None
    context = served_context(launch, model_dir)
    if context is None:
        detail = "the launch serves an unknown context, so no completion budget fits it"
        return EvalRefusal(FailedStep.EVAL_CONTEXT_TOO_SHORT, detail)
    max_tokens = min(settings.max_tokens_cap, _completion_room(context))
    if max_tokens < 1:
        detail = f"the launch serves {context} tokens per request, too short for any completion budget"
        return EvalRefusal(FailedStep.EVAL_CONTEXT_TOO_SHORT, detail)
    definition = EvalDefinition(
        task_yaml_sha256=_sha256(staged.task_yaml.read_bytes()),
        lm_eval_version=staged.lm_eval_version,
        model_class_sha256=_sha256(_MODEL_CLASS_FILE.read_bytes()),
        chat_template_sha256=chat_template_sha256(model_dir),
        concurrency=settings.concurrency,
        max_length=context,
        max_tokens_cap=max_tokens,
        limit=settings.limit,
        num_fewshot=settings.num_fewshot,
        golden_applied=launch.forced_acceptance,
        probe=settings.probe,
    )
    request = EvalRequest(
        task_yaml=str(staged.task_yaml),
        base_url=f"{server_url(server)}/v1/chat/completions",
        served_model_name=server.served_model_name,
        output_dir=str(layout.eval_dir),
        probe_file=str(layout.eval_probe),
        concurrency=settings.concurrency,
        max_length=context,
        max_tokens=max_tokens,
        num_fewshot=settings.num_fewshot,
        probe_enabled=settings.probe.enabled,
        probe_min_samples=settings.probe.min_samples,
        probe_length_ratio=settings.probe.length_ratio,
        limit=settings.limit,
        model_dir=None if model_dir is None else str(model_dir),
    )
    return EvalPlan(definition, request)


def _completion_room(context: int) -> int:
    """InferenceX's ``run_lm_eval`` output budget for a served ``context``."""
    return context - PROMPT_ROOM_TOKENS if context > PROMPT_ROOM_TOKENS else context // 2


__all__ = [
    "PROMPT_ROOM_TOKENS",
    "EvalPlan",
    "EvalRefusal",
    "StagedEval",
    "chat_template_sha256",
    "definition_digest",
    "plan_eval",
    "served_context",
]
