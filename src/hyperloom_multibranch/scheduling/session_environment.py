# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the environment must give a multi-branch session before anything of it is created.

Each check raises ValueError when the environment contradicts the command line (a usage error) and
:class:`EnvironmentIncomplete` when it lacks something a session needs, naming the variables to set.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Mapping
from pathlib import Path

from hyperloom.common.benchmark_config import BENCHMARK_CONFIG_ENV, benchmark_config_path
from hyperloom_common.env import EnvValueError, knowledge_local_root
from hyperloom_common.kb_store_local import LocalKBStore
from hyperloom_common.llm.llm_config import resolve_agent_backend
from hyperloom_common.shared_storage import make_shared_dirs, setgid_warnings, writable_problems
from hyperloom.common.perf_metric import agentx_enabled
from hyperloom.measure.long_context.staging import CACHE_ENV as RUNNER_CACHE_ENV
from hyperloom.orchestrator.knowledge.remote_recipe.client import RemoteRecipeClient, RemoteRecipeConfigurationError
from hyperloom_multibranch.contracts.llm_prices import price_of
from hyperloom_multibranch.contracts.toolbox import WorkloadKind
from hyperloom_multibranch.blackboard.rsi.archive import ARCHIVE_ENV
from hyperloom_multibranch.scheduling.local_peers import AGENTX_ENV, specialist_model
from hyperloom_multibranch.scheduling.settings import RunSettings, Workload
from hyperloom_multibranch.specialist.backends import BACKENDS, BackendUnavailable, SingleCall

log = logging.getLogger(__name__)


class EnvironmentIncomplete(RuntimeError):
    """The environment lacks what a session needs; the message names the variables to set."""


def require_workload_switch(workload: Workload, env: Mapping[str, str]) -> None:
    """Raise ValueError when ``env`` sets ``HYPERLOOM_AGENTX`` to anything but what ``workload``'s kind says, or names
    a benchmark YAML in ``HYPERLOOM_BENCHMARK_CONFIG``; the session sets both for an AgentX workload itself, so an
    operator who set them means a workload ``--workload`` and its flags do not name."""

    if benchmark_config_path(env) is not None:
        raise ValueError(f"{BENCHMARK_CONFIG_ENV} names a workload YAML; --workload and its flags define the workload")
    if AGENTX_ENV not in env:
        return
    try:
        agentx = agentx_enabled(env)
    except EnvValueError as exc:
        raise ValueError(str(exc)) from exc
    if agentx != (workload.kind is WorkloadKind.AGENTX):
        raise ValueError(f"{AGENTX_ENV}={env[AGENTX_ENV]!r} contradicts --workload {workload.kind.value}")


def single_call(env: Mapping[str, str]) -> SingleCall:
    """Where a session of ``env`` sends the questions that take one reply each (the judge's, the patch resolver's, the
    fix critic's and the playbook author's): the model and the endpoint of the backend its specialists run on, so
    one backend serves every role of a session. Raises ValueError when ``env`` names no backend, and
    :class:`EnvironmentIncomplete` when the backend cannot reach its model."""

    try:
        return BACKENDS[resolve_agent_backend(env)].single_call(env)
    except BackendUnavailable as exc:
        raise EnvironmentIncomplete(str(exc)) from exc


def require_priced_models(max_llm_usd: float, env: Mapping[str, str]) -> None:
    """Raise ValueError when ``max_llm_usd`` caps the session's LLM dollars and the price sheet lists no rate for the
    model the judge, the patch resolver and the fix critic ask or the one the specialists of ``env`` run on: their
    calls would record tokens only, which the cap cannot count."""

    if not max_llm_usd:
        return
    models = {"the judge's": single_call(env).model, "the specialists'": specialist_model(env)}
    unpriced = [f"{whose} model {model}" for whose, model in models.items() if price_of(model) is None]
    if unpriced:
        raise ValueError(
            f"--max-llm-usd cannot count the dollars of {' or '.join(unpriced)}, which the price sheet does not list;"
            " run on a listed model or without a dollar cap"
        )


def recipe_kb_from_env() -> RemoteRecipeClient | None:
    """The Recipe KB client ``KB_STORE_URL`` and ``KB_STORE_TOKEN`` configure, ``None`` when neither is set; raises
    :class:`EnvironmentIncomplete` when only one is."""

    if not any(os.environ.get(name, "").strip() for name in ("KB_STORE_URL", "KB_STORE_TOKEN")):
        return None
    try:
        return RemoteRecipeClient.from_env()
    except RemoteRecipeConfigurationError as exc:
        raise EnvironmentIncomplete(f"the Recipe KB is half configured: {exc}") from exc


def recipe_kb_or_local() -> RemoteRecipeClient:
    """The Recipe KB of :func:`recipe_kb_from_env`, and without ``KB_STORE_URL`` and ``KB_STORE_TOKEN`` the local one
    in ``multibranch`` under the local knowledge root (:func:`knowledge_local_root`). Raises
    :class:`EnvironmentIncomplete` when only one of the two is set, or naming ``KNOWLEDGE_LOCAL_ROOT`` when the local
    directory cannot be made or written: it is made when missing and probed with a file made and removed, as the
    session's other local storage is, since its first write comes only when the session closes."""

    client = recipe_kb_from_env()
    if client is not None:
        return client
    root = knowledge_local_root() / "multibranch"
    with contextlib.suppress(OSError):  # one that cannot be made is named by the write check
        make_shared_dirs(root)
    problems = writable_problems({"KNOWLEDGE_LOCAL_ROOT": root})
    if problems:
        raise EnvironmentIncomplete(
            f"the local Recipe KB {root} cannot be written: {problems[0]}; set KNOWLEDGE_LOCAL_ROOT to a writable"
            " directory, or KB_STORE_URL and KB_STORE_TOKEN to use the KB Store"
        )
    log.info("Recipe KB: the local one in %s", root)
    return RemoteRecipeClient(LocalKBStore(root))


def require_writable_storage(env: Mapping[str, str], dirs: Mapping[str, Path]) -> None:
    """Raise :class:`EnvironmentIncomplete` naming ``HYPERLOOM_RSI_ARCHIVE`` when ``env`` does not set it (there is no
    default: the archive is the deployment's shared folder), and otherwise naming, in one message, the archive and each
    of ``dirs`` (a directory by the variable that names it) this account cannot create and remove a file in, with its
    errno, owner and mode. With ``dirs`` (a hosted session, whose legs may be different accounts of one group), a
    warning is logged for each that is not setgid; a local session's archive is one account's to set up.

    A real write (:func:`~hyperloom_common.shared_storage.writable_problems`), not ``os.access``: each leg of a hosted
    run may be another account of one group, and on NFS and in a user namespace neither ``access()`` nor a comparison
    of ids says what a write will do."""

    if not env.get(ARCHIVE_ENV, "").strip():
        raise EnvironmentIncomplete(
            f"{ARCHIVE_ENV} is not set: name the writable shared directory the session archives its search tree in"
        )
    named = {**dirs, ARCHIVE_ENV: Path(env[ARCHIVE_ENV].strip())}
    for warning in setgid_warnings(named) if dirs else ():
        log.warning("%s", warning)
    problems = writable_problems(named)
    if problems:
        raise EnvironmentIncomplete(
            f"this account (uid {os.geteuid()}) cannot write the shared storage: {'; '.join(problems)}"
        )


def require_session_environment(settings: RunSettings, env: Mapping[str, str]) -> None:
    """Raise ValueError when ``env`` contradicts the workload of ``settings``, names in
    ``INFERENCE_OPTIMIZER_AGENT_BACKEND`` an agent backend the specialists cannot run (none there is, or the DeepSeek
    Harness without its SDK installed), or cannot price its dollar cap, and :class:`EnvironmentIncomplete` when the
    backend cannot reach the model its roles run on."""

    require_workload_switch(settings.workload, env)
    single_call(env)
    require_priced_models(settings.max_llm_usd, env)


def hosted_runner_cache(env: Mapping[str, str]) -> Path:
    """This host's runner cache directory, which ``HYPERLOOM_RUNNER_CACHE`` must name as an absolute path; raises
    :class:`EnvironmentIncomplete` naming the variable otherwise. Hosted sessions take no default: a cache built where
    the measurement sandboxes do not mount it leaves them with no runner, and a sealed sandbox cannot fetch one."""

    value = env.get(RUNNER_CACHE_ENV, "").strip()
    if not value or not Path(value).is_absolute():
        raise EnvironmentIncomplete(
            f"{RUNNER_CACHE_ENV} is not set to an absolute path: name the directory of the runner cache on the shared"
            " storage the measurement sandboxes mount"
        )
    return Path(value)


__all__ = [
    "EnvironmentIncomplete",
    "hosted_runner_cache",
    "recipe_kb_from_env",
    "recipe_kb_or_local",
    "require_priced_models",
    "require_session_environment",
    "require_workload_switch",
    "require_writable_storage",
    "single_call",
]
