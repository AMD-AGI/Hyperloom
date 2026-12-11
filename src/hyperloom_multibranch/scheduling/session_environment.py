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
import sys
from collections.abc import Mapping, MutableMapping
from pathlib import Path

from hyperloom.common.benchmark_config import BENCHMARK_CONFIG_ENV, benchmark_config_path
from hyperloom.common.preflight import PreflightRefused
from hyperloom.common.preflight.credentials import check_credentials
from hyperloom.common.preflight.model_catalog import require_model_in_catalog
from hyperloom.common.preflight.preflight_env import (
    ANTHROPIC_FALLBACK_KEYS,
    PROVIDER_FALLBACK_KEYS,
    apply_gateway_model_defaults,
    load_dotenv,
    load_kernel_agent_env_if_written,
    provider_only_mode,
    restore_provider_only_mode,
)
from hyperloom_common.env import EnvValueError, knowledge_local_root
from hyperloom_common.kb_store_local import LocalKBStore
from hyperloom_common.llm.llm_config import AGENT_BACKEND_CLAUDE, expand_custom_header_env_refs, resolve_agent_backend
from hyperloom_common.shared_storage import make_shared_dirs, setgid_warnings, writable_problems
from hyperloom.common.perf_metric import agentx_enabled
from hyperloom.measure.long_context.staging import CACHE_ENV as RUNNER_CACHE_ENV
from hyperloom.orchestrator.knowledge.remote_recipe.client import RemoteRecipeClient, RemoteRecipeConfigurationError
from hyperloom_multibranch.contracts.llm_prices import price_of
from hyperloom_multibranch.contracts.toolbox import WorkloadKind
from hyperloom_multibranch.blackboard.rsi.archive import ARCHIVE_ENV, LOCAL_ARCHIVE_DIR
from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.scheduling.local_peers import AGENTX_ENV, specialist_model
from hyperloom_multibranch.scheduling.manifest import read_manifest
from hyperloom_multibranch.scheduling.settings import RunSettings, Workload
from hyperloom_multibranch.specialist.backends import BACKENDS, BackendUnavailable, SingleCall

log = logging.getLogger(__name__)

#: The runner cache of a session measured on this machine's cards, in its workspace, where no variable names one.
LOCAL_RUNNER_CACHE_DIR = "runner-cache"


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
    directory cannot be made or written: it is made when missing and probed with a file made and removed, since its
    first write comes only when the session closes."""

    client = recipe_kb_from_env()
    if client is not None:
        return client
    root = knowledge_local_root() / "multibranch"
    try:
        make_shared_dirs(root)
    except OSError as exc:
        problem = f"KNOWLEDGE_LOCAL_ROOT {root} cannot be made: {exc}"
    else:
        problem = next(iter(writable_problems({"KNOWLEDGE_LOCAL_ROOT": root})), "")
    if problem:
        raise EnvironmentIncomplete(
            f"the local Recipe KB {root} cannot be used: {problem}; set KNOWLEDGE_LOCAL_ROOT to a writable"
            " directory, or KB_STORE_URL and KB_STORE_TOKEN to use the KB Store"
        )
    log.info("Recipe KB: the local one in %s", root)
    return RemoteRecipeClient(LocalKBStore(root))


def load_operator_env() -> None:
    """Fill what the process environment leaves unset from the checkout's ``.env`` and, where install.sh wrote one in
    this container, the kernel-agent env file, by the rules of ``hyperloom optimize``'s preflight: the process's own
    variables win, a single-provider environment takes no other provider's credentials from the kernel-agent env file,
    a gateway that serves only its own models supplies the model ids it implies, and the credential references of the
    gateway headers are expanded, since the specialists' agent CLI sends the headers it inherits as written. What the
    loaders report goes to stderr: stdout carries the session directory alone. Raises :class:`EnvironmentIncomplete`
    naming a file that is refused, and ValueError naming a ``.env`` line that cannot be read."""

    with contextlib.redirect_stdout(sys.stderr):
        try:
            load_dotenv()
            provider_mode = provider_only_mode()
            snapshot = {key: os.environ.get(key) for key in (*PROVIDER_FALLBACK_KEYS, *ANTHROPIC_FALLBACK_KEYS)}
            load_kernel_agent_env_if_written()
            restore_provider_only_mode(provider_mode, snapshot)
            apply_gateway_model_defaults()
        except PreflightRefused as exc:
            raise EnvironmentIncomplete(str(exc).strip()) from exc
    expand_custom_header_env_refs()


def require_llm_access(env: Mapping[str, str]) -> None:
    """Raise :class:`EnvironmentIncomplete` when the LLM credentials of the process environment pair one provider's key
    with the other's endpoint or leave no usable endpoint and key, as ``hyperloom optimize`` refuses them, or when the
    roles of a session of ``env`` run on Claude and the Anthropic gateway's model catalog cannot be read or does not
    list the model they run on. A session on Codex or the DeepSeek Harness asks no catalog. The probe's lines go to
    stderr."""

    with contextlib.redirect_stdout(sys.stderr):
        try:
            check_credentials()
            if resolve_agent_backend(env) == AGENT_BACKEND_CLAUDE:
                require_model_in_catalog(single_call(env).model)
        except PreflightRefused as exc:
            raise EnvironmentIncomplete(str(exc).strip()) from exc


def name_local_storage(env: MutableMapping[str, str], workspace: Path, session: SessionLayout | None) -> None:
    """Name in ``env`` the RSI archive and the runner cache of a session measured on this machine's cards, so that every
    reader in the session finds the same ones (a test's runner, which starts from the environment the command was
    launched with, is told the runner cache by its template), and log which they are. ``session`` is the one a leg
    runs over, ``None`` for a command that starts one. The archive is the one ``env`` names; else the one ``session``
    recorded in its manifest, so that the leg reads and archives where the session did; else, for a command that
    starts a session, :data:`~hyperloom_multibranch.blackboard.rsi.archive.LOCAL_ARCHIVE_DIR` in ``workspace``. A leg
    is warned when ``env`` names another archive than the recorded one, which it then takes, and is named none over a
    session that recorded none, as one an earlier build wrote: that session named its archive in the environment, so
    :func:`require_writable_storage` refuses the leg until it is named again. The runner cache is the one ``env``
    names, else its own default in ``workspace``. The workspace's archive is the sessions of that workspace alone,
    where a deployment's shared one is all of its sessions. Each is made when missing, but an archive ``env`` names or
    a session recorded: that one must exist. Raises :class:`EnvironmentIncomplete` naming the variable, the directory
    and the error when one cannot be made."""

    recorded = None if session is None else read_manifest(session.manifest).rsi_archive
    archive = env.get(ARCHIVE_ENV, "").strip()
    if archive:
        log.info("the RSI archive is %s, which %s names", archive, ARCHIVE_ENV)
        if recorded and Path(archive).resolve() != Path(recorded).resolve():
            log.warning(
                "%s names the RSI archive %s, not %s, which the session recorded: this leg reads the named one's"
                " predecessors, and where that archive does not hold the session's search tree a CLOSE it runs"
                " archives it there and runs the knowledge steps, again when an earlier CLOSE ran them on the"
                " recorded one",
                ARCHIVE_ENV,
                archive,
                recorded,
            )
    elif recorded:
        env[ARCHIVE_ENV] = recorded
        log.info("the RSI archive is %s, which the session recorded: %s names none", recorded, ARCHIVE_ENV)
    elif session is None:
        env[ARCHIVE_ENV] = str(_made(ARCHIVE_ENV, workspace.absolute() / LOCAL_ARCHIVE_DIR))
        log.info(
            "the RSI archive is %s, this workspace's own: %s names no archive shared with other workspaces",
            env[ARCHIVE_ENV],
            ARCHIVE_ENV,
        )
    named = bool(env.get(RUNNER_CACHE_ENV, "").strip())
    env[RUNNER_CACHE_ENV] = str(_made(RUNNER_CACHE_ENV, local_runner_cache(env, workspace.absolute())))
    log.info("the runner cache is %s%s", env[RUNNER_CACHE_ENV], f", which {RUNNER_CACHE_ENV} names" if named else "")


def local_runner_cache(env: Mapping[str, str], workspace: Path) -> Path:
    """The runner cache of a session measured on this machine's cards: the directory ``HYPERLOOM_RUNNER_CACHE`` names
    in ``env``, its ``~`` expanded, which not every reader of the variable does, else :data:`LOCAL_RUNNER_CACHE_DIR`
    in ``workspace``, which this account can write. A sandbox's runner and a hosted session take no such default
    (``cache_root``, ``/runner-cache``)."""

    named = env.get(RUNNER_CACHE_ENV, "").strip()
    return Path(named).expanduser() if named else workspace / LOCAL_RUNNER_CACHE_DIR


def _made(variable: str, directory: Path) -> Path:
    """``directory``, made when missing. Raises :class:`EnvironmentIncomplete` naming ``variable``, the directory and
    the error the make met: the write check that follows could only report a directory that was never made as
    missing."""

    try:
        make_shared_dirs(directory)
    except OSError as exc:
        raise EnvironmentIncomplete(f"{variable} {directory} cannot be made: {exc}") from exc
    return directory


def require_writable_storage(env: Mapping[str, str], dirs: Mapping[str, Path]) -> None:
    """Raise :class:`EnvironmentIncomplete` naming ``HYPERLOOM_RSI_ARCHIVE`` when ``env`` does not set it (a hosted
    session takes no default: the archive is the deployment's shared folder; :func:`name_local_storage` names a local
    session's), and otherwise naming, in one message, the archive, the runner cache ``env`` names, if any, and each of
    ``dirs`` (a directory by the variable that names it) this account cannot create and remove a file in, with its
    errno, owner and mode. With ``dirs`` (a hosted session, whose legs may be different accounts of one group), a
    warning is logged for each that is not setgid; a local session's directories are one account's to set up.

    A real write (:func:`~hyperloom_common.shared_storage.writable_problems`), not ``os.access``: each leg of a hosted
    run may be another account of one group, and on NFS and in a user namespace neither ``access()`` nor a comparison
    of ids says what a write will do."""

    if not env.get(ARCHIVE_ENV, "").strip():
        raise EnvironmentIncomplete(
            f"{ARCHIVE_ENV} is not set: name the writable shared directory the session archives its search tree in"
        )
    cache = env.get(RUNNER_CACHE_ENV, "").strip()
    named = {**({RUNNER_CACHE_ENV: Path(cache)} if cache else {}), **dirs, ARCHIVE_ENV: Path(env[ARCHIVE_ENV].strip())}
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
    "load_operator_env",
    "name_local_storage",
    "recipe_kb_from_env",
    "recipe_kb_or_local",
    "require_llm_access",
    "require_priced_models",
    "require_session_environment",
    "require_workload_switch",
    "require_writable_storage",
    "single_call",
]
