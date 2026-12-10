# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Subprocess-based specialist dispatcher.

Per-task git worktree under ``runs/specialist/<task_id>/worktree/``, an agent
CLI subprocess scoped via ``--add-dir``, and a ``specialist_done.json``
(+ ``worktree/patches/``) exit signal harvested into the final
:class:`SpecialistRunResult`.

Three agent CLIs can drive that contract, and the deployment picks one
(:func:`hyperloom_common.llm.llm_config.resolve_agent_backend`):
``claude --print --output-format stream-json`` authenticates against the
Anthropic side, ``codex exec --json`` against the OpenAI side and
``dsh --profile headless`` through the DeepSeek Harness. An OpenAI-only deployment has no
Anthropic credential at all, so spawning the Claude CLI there produced a
``Not logged in`` exit on every specialist task and silently cost the session
those domains. Everything around the spawn — worktree setup, the reap loop,
heartbeat/staleness, patch discovery and done-file harvesting — is
backend-agnostic and shared; only the argv and the ``process.log`` parsers
differ.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import subprocess
import time
from concurrent.futures import CancelledError
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping

from hyperloom.common.agent_cli import resolve_codex_executable
from hyperloom.common.codex_session import (
    CODEX_BASE_OVERRIDES,
    CodexSessionError,
    probe_codex_sandbox_capability,
    reasoning_effort_overrides,
    resolve_codex_provider_config,
    resolve_codex_sandbox_mode,
)
from hyperloom_common.llm.llm_config import (
    AGENT_BACKEND_CLAUDE,
    AGENT_BACKEND_CODEX,
    AGENT_BACKEND_DEEPSEEK,
    resolve_agent_backend,
    resolve_forge_llm_model,
)
from hyperloom.common.env_safety import (
    redact_file_in_place,
)
from hyperloom_common.fs_utils import (
    create_nofollow,
    write_text_nofollow,
)
from hyperloom.common.env_safety import RunAsError

from hyperloom.agent_runtime.agent_cli_config import (
    SpecialistAgentUnavailableError,
    codex_mcp_config,
    codex_provider_resolver_overlay,
    write_private_codex_config,
)
from hyperloom.common.agent_isolation import AgentIsolation
from hyperloom.agent_runtime.launch_env import (
    LaunchPlace,
    PreparedLaunch,
    SandboxedProcess,
    SpecialistLaunch,
    apply_gpu_env,
    claude_login_isolation,
    codex_sandbox_off,
    compose_launch_env,
    prepare_launch,
    resolve_launch_isolation,
    stage_mcp_config,
)
from hyperloom.agent_runtime.dsh_launch import (
    DshLaunchRequest,
    build_dsh_launch,
    remove_dsh_profiles,
    resolve_dsh_executable,
)
from hyperloom.agent_runtime.reap import ExecutionCleanupUnconfirmed, ReapPolicy, kill_tree_of, raise_if_cancelled, reap
from hyperloom.agent_runtime.reap_watch import PROCESS_LOG_NAME, ReapWatch
from .trace_harvest import harvest_agent_trace
from hyperloom.common.deadline import cancel_scope_listener, current_cancel_scope
from .worktrees import HeldWorktree
from .subprocess_harvest import collect_patches, read_done
from .subprocess_types import SpecialistSpawn, SpecialistSubprocessResult
from ..delivery.deliverable import declared_targets
from .wall_budget import clear_wall_budget_extension, wall_budget_extension


log = logging.getLogger(__name__)

_CODEX_BYPASS = "bypass"


# Configuration
@dataclass(frozen=True)
class SpecialistSubprocessConfig:
    """Static config for spawning agent-CLI subprocesses per specialist.

    Captured once at CLI boot and reused for every dispatch; per-task state is
    passed at run time via :meth:`SpecialistSubprocessDispatcher.run`.
    """

    agent_backend: str = ""
    """Which agent CLI to spawn: ``"claude"``, ``"codex"``, ``"deepseek"``, or ``""``.

    Empty resolves the deployment's backend per dispatch via
    :func:`resolve_agent_backend`. The CLI pins it explicitly at boot
    so the backend cannot disagree with the executable and model chosen next to
    it; leaving it empty is for callers that construct a config directly.
    """

    claude_executable: str = "claude"
    """Path / name of the claude CLI binary. Default looks it up on $PATH."""

    codex_executable: str = ""
    """Path / name of the codex CLI binary. Empty resolves it per
    :func:`resolve_codex_executable`."""

    dsh_executable: str = ""
    """Path / name of the DeepSeek Harness ``dsh`` CLI. Empty resolves it per
    :func:`resolve_dsh_executable`."""

    model: str = ""
    """Model id for the selected agent CLI. Empty = that CLI's own default."""

    framework_source_roots: tuple[str, ...] = ()
    """Roots used to seed ``git worktree add`` and as ``--add-dir`` parents.

    The first existing root becomes the worktree base; the rest are exposed
    to the CLI as additional ``--add-dir`` entries.
    """

    mcp_config_path: str | None = None
    """Optional path to a JSON file holding ``{"mcpServers": {...}}``."""

    poll_interval_seconds: float = 5.0
    """How often the reaper polls done.json / process exit / heartbeat."""

    heartbeat_stale_seconds: float = 900.0
    """Liveness window for the CLI's output, as :func:`~hyperloom.agent_runtime.reap_watch.cli_alive` reads it.

    Longer than the agent CLI's own API request timeout (600 s for Claude Code), after which it logs a retry, so a CLI
    waiting on its model still writes within it; a CLI waiting on a tool it started is alive however long it is quiet.
    A process that never writes any output is reaped after this window. After output has appeared, its mtime can
    refresh the liveness clock for one window before the subsequent stale window expires, yielding about two windows
    of silence before reap.
    """


def _add_error(outcome: dict[str, Any], error: str) -> None:
    """Append ``error`` to the reaped outcome's error, ``; ``-separated."""
    prior = str(outcome.get("error") or "").strip()
    outcome["error"] = f"{prior}; {error}" if prior else error


def _local_tree_pgid(proc: Any) -> int | None:
    """The process group to name in an operator's log for this specialist, or None.

    Nothing probes this number. A served process is setsid'd by design, so it
    leaves the group its spawn created, and every attempt to decide from such an
    identity whether a lane was free was refuted in review. What the number is
    still worth is a starting point for the human who has to go looking for
    work a task may have left running.

    A local specialist is spawned with ``start_new_session=True``, so its root
    pid is also the id of the group and session it leads, and that number keeps
    naming the group once the root itself has exited.

    Args:
        proc: The specialist's process handle, which may be absent when the
            cleanup that failed never spawned one.

    Returns:
        int | None: A local process group to record for an operator's benefit,
        or None when there is none to name. Either way it decides nothing:
        no lane is held or released on the strength of this number.
    """
    if proc is None:
        return None
    pid = getattr(proc, "pid", None)
    return pid if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else None


def _launch_failure(process_log: Path, error: str) -> SpecialistSubprocessResult:
    """Result of a task whose agent CLI never ran."""
    return SpecialistSubprocessResult(
        done_payload=None,
        exit_code=None,
        elapsed_seconds=0.0,
        process_log_path=str(process_log),
        error=error,
    )


# Dispatcher
class SpecialistSubprocessDispatcher:
    """Spawn + reap one agent-CLI subprocess for a specialist task.

    Reusable across many specialist tasks; owns no per-task state.
    """

    def __init__(self, config: SpecialistSubprocessConfig):
        """Store the static spawn config for reuse across dispatches.

        Args:
            config (SpecialistSubprocessConfig): Session-wide config
                captured at CLI boot; reused for every :meth:`run` call.
        """
        self.config = config

    # Public entry point
    async def run(self, request: SpecialistSpawn) -> SpecialistSubprocessResult:
        """Spawn an agent-CLI subprocess, reap it, return the parsed result.

        The CLI is the one the deployment's credentials can drive (module
        docstring); the spawn, reap and harvest contract is identical either way.

        Args:
            request (SpecialistSpawn): The task, its workspace, prompts, tool
                denials, GPU ids, reap deadline and
                progress callback.

        Returns:
            SpecialistSubprocessResult: Parsed outcome — done payload (if
                any), exit code, timing, timeout / stale-heartbeat flags,
                process log path, and discovered patches.
        """
        scope = current_cancel_scope()
        raise_if_cancelled(scope)
        # Drop any extension left over from a prior run of this task id.
        clear_wall_budget_extension(request.task_id)
        # The worktree's directory and the pre-image the harvest diffs against, both recorded before the specialist
        # can replace or commit anything.
        worktree, admin = request.worktree, request.worktree_admin
        held = HeldWorktree.before_launch(worktree, admin) if worktree is not None else None
        request.workspace.mkdir(parents=True, exist_ok=True)
        prompt_file = request.workspace / "prompt.md"
        # A reused workspace may hold a link the previous run's account planted at this name.
        write_text_nofollow(request.workspace, (prompt_file.name,), request.user_prompt)
        launch = await self._ready(request, prompt_file, request.workspace / PROCESS_LOG_NAME)
        if isinstance(launch, SpecialistSubprocessResult):
            return launch
        backend, process_log, prepared = launch.backend, launch.process_log, launch.prepared
        watch = self._reap_watch(request)

        with cancel_scope_listener() as scope:
            log_fh: Any = None
            proc: Any = None
            proc_started: float
            try:
                raise_if_cancelled(scope)
                proc_started = time.monotonic()
                # Created fresh, never through a name the previous run's account planted; owner-only.
                log_fh = create_nofollow(request.workspace, (process_log.name,))
                spawned = self._spawn_local(request, launch, prepared, log_fh)
                if isinstance(spawned, SpecialistSubprocessResult):
                    return spawned
                proc = spawned

                # Reap loop — poll done-file / exit / heartbeat staleness / deadline.
                policy = self._reap_policy(request, held)
                outcome = await reap(proc, watch, policy, deadline=request.deadline, started=proc_started)
                unset = proc.setup_failure(process_log) if isinstance(proc, SandboxedProcess) else ""
                if unset:
                    return _launch_failure(process_log, f"specialist sandbox could not be set up: {unset}")
            except (CancelledError, asyncio.CancelledError):
                self._confirm_cancel_teardown(request, proc)
                raise
            finally:
                await prepared.sweep_marked(launch.reap_mark, task_id=request.task_id)
                prepared.release()
                if log_fh is not None:
                    log_fh.close()
                try:
                    await asyncio.to_thread(redact_file_in_place, process_log, mode=0o600)
                finally:
                    self._release_task(backend, request)

        return self._harvest_result(request, watch, launch, outcome, held=held)

    async def _ready(
        self, request: SpecialistSpawn, prompt_file: Path, process_log: Path
    ) -> SpecialistLaunch | SpecialistSubprocessResult:
        """Choose how to isolate the specialist, build its CLI and environment, and prepare the launch in its tier;
        a launch that cannot be made returns the task's result."""
        # An isolation that must be and cannot be fails the task: running the specialist unconfined would defeat it.
        try:
            isolation = resolve_launch_isolation()
        except RunAsError as exc:
            return _launch_failure(process_log, f"specialist isolation refused: {exc}")
        env, reap_mark = compose_launch_env(request.task_id)
        backend = ""
        gpu = bool(request.gpu_ids)
        private, mcp = (prompt_file, process_log), self.config.mcp_config_path
        place = LaunchPlace(
            request.workspace, request.worktree, private, request.readable, gpu, mcp, request.worktree_admin
        )
        try:
            backend = self._agent_backend()
            if backend == AGENT_BACKEND_CLAUDE:
                isolation = claude_login_isolation(isolation, env)
            cmd = self._build_launch(backend, request, env, isolation)
            apply_gpu_env(env, request.workspace, request.gpu_ids)
            prepared = await asyncio.to_thread(prepare_launch, isolation, place, cmd, env)
        except SpecialistAgentUnavailableError as exc:
            # No runtime for this deployment's credential shape. Report it as the
            # task's failure rather than degrading to a CLI that cannot auth.
            return _launch_failure(
                process_log, f"specialist agent runtime unavailable (backend={backend or 'unresolved'}): {exc}"
            )
        except (RunAsError, OSError) as exc:
            return _launch_failure(process_log, f"specialist isolation refused: {exc}")
        return SpecialistLaunch(cmd, env, isolation, backend, prompt_file, process_log, prepared, reap_mark)

    @staticmethod
    def _spawn_local(request: SpecialistSpawn, launch: SpecialistLaunch, prepared: PreparedLaunch, log_fh: Any) -> Any:
        """Spawn the agent CLI as a local process logging to ``log_fh``; a failure returns the task's result."""
        stdin_fh: Any = None
        try:
            spawn = prepared.local(launch.cmd, launch.env)
            stdin_fh = launch.prompt_file.open("rb")
            proc = subprocess.Popen(
                spawn.argv,
                stdin=stdin_fh,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=spawn.env,
                cwd=str(request.worktree or request.workspace),
                start_new_session=True,
                **spawn.kwargs,
            )
        except (FileNotFoundError, OSError, RunAsError) as exc:
            log_fh.close()
            return _launch_failure(launch.process_log, f"failed to spawn {launch.backend} subprocess: {exc!r}")
        finally:
            # Popen duplicates the descriptor before returning. Close the
            # parent's copy on success and every spawn failure.
            if stdin_fh is not None:
                try:
                    stdin_fh.close()
                except OSError:
                    log.warning("failed to close specialist prompt stdin", exc_info=True)
        return prepared.started(proc)

    def _harvest_result(
        self,
        request: SpecialistSpawn,
        watch: ReapWatch,
        launch: SpecialistLaunch,
        outcome: dict[str, Any],
        *,
        held: HeldWorktree | None,
    ) -> SpecialistSubprocessResult:
        """Read the reaped specialist's done payload, patches and agent trace into its result.

        ``held`` is the worktree as recorded before the run, and how the app's git reads it. No patch is collected when
        the worktree's path no longer names the directory it recorded: the agent may have left a link to any directory
        of the host there. The refusal comes first, as it removes such a link.
        """
        process_log = watch.workspace / PROCESS_LOG_NAME
        refused = held.refusal() if held is not None else ""
        # Parse done.json (best-effort) — first existing candidate.
        done_payload = None
        for cand in watch.done_files:
            done_payload = read_done(cand)
            if done_payload is not None:
                break

        # No final done.json — fall back to the most recent incremental partial
        # so a killed-but-productive specialist still surfaces its findings.
        if done_payload is None:
            for cand in self._partial_files(request):
                partial = read_done(cand)
                if partial is not None:
                    partial["_recovered_from_partial"] = True
                    done_payload = partial
                    if not outcome.get("error"):
                        outcome["error"] = "recovered_from_partial"
                    break

        # Patches: harvest from the worktree via git diff first, else scan
        # disk. Runs after the done payload, whose targets scope the harvest.
        patches: list[str] = []
        collected_patch_roots: dict[str, str] = {}
        if not refused:
            patches, collected_patch_roots = collect_patches(
                request.worktree,
                request.workspace,
                request.worktree_base,
                pinned=held.git if held is not None else None,
                targets=declared_targets(done_payload),
            )

        trace = harvest_agent_trace(launch.backend, request.workspace, process_log, launch.env)
        if trace.error and (outcome["exit_code"] not in (None, 0) or done_payload is None):
            _add_error(outcome, trace.error)
        if refused:
            _add_error(outcome, refused)

        return SpecialistSubprocessResult(
            done_payload=done_payload,
            exit_code=outcome["exit_code"],
            elapsed_seconds=outcome["elapsed"],
            timed_out=outcome["timed_out"],
            stale_heartbeat=outcome["stale_heartbeat"],
            process_log_path=str(process_log),
            patches=patches,
            patch_roots=collected_patch_roots,
            trace=trace,
            worktree_refused=refused,
            error=outcome["error"],
        )

    def _confirm_cancel_teardown(self, request: SpecialistSpawn, proc: Any) -> None:
        """Tear a cancelled specialist down, raising ``ExecutionCleanupUnconfirmed`` unless teardown is confirmed."""
        try:
            confirmed = kill_tree_of(proc) if proc is not None else True
        except (OSError, subprocess.SubprocessError) as exc:
            raise ExecutionCleanupUnconfirmed(
                f"task={request.task_id}: specialist cleanup failed: {exc}", tree_pgid=_local_tree_pgid(proc)
            ) from exc
        if confirmed is not True:
            raise ExecutionCleanupUnconfirmed(
                f"task={request.task_id}: specialist cleanup unconfirmed", tree_pgid=_local_tree_pgid(proc)
            )

    # Internals
    def _build_launch(
        self, backend: str, request: SpecialistSpawn, env: dict[str, str], isolation: AgentIsolation
    ) -> list[str]:
        """Build the CLI argv for ``backend``; child-only values go into ``env``."""
        if backend == AGENT_BACKEND_DEEPSEEK:
            dsh_request = DshLaunchRequest(
                executable=resolve_dsh_executable(self.config.dsh_executable),
                model=resolve_forge_llm_model(AGENT_BACKEND_DEEPSEEK, explicit=self.config.model),
                mcp_config_path=self.config.mcp_config_path,
                workspace=request.workspace,
                system_prompt=request.system_prompt,
                user_prompt=request.user_prompt,
            )
            launch = build_dsh_launch(dsh_request, env)
            env.update(launch.env_additions)
            return launch.cmd
        if backend == AGENT_BACKEND_CODEX:
            # Codex's higher-priority developer instructions live in private task-local config.
            cmd, launch_env_additions = self._build_codex_launch(
                workspace=request.workspace,
                worktree=request.worktree,
                system_prompt=request.system_prompt,
                base_env=env,
                sandbox_off=codex_sandbox_off(isolation),
            )
            env.update(launch_env_additions)
            # Per-task CODEX_HOME so concurrent specialists and the operator's
            # own Codex state stay independent. It lives in the task workspace
            # rather than a temp dir because Codex refuses to create its helper
            # binaries under /tmp and would run without its PATH aliases.
            env["CODEX_HOME"] = str(request.workspace / ".codex")
            return cmd
        cmd = self._build_claude_cmd(
            system_prompt_file=request.workspace / "system_prompt.md",
            system_prompt=request.system_prompt,
            workspace=request.workspace,
            worktree=request.worktree,
            disallowed_tools=frozenset(request.disallowed_tools),
        )
        stage_mcp_config(isolation, request.workspace, cmd)
        return cmd

    @staticmethod
    def _roots(request: SpecialistSpawn) -> tuple[Path, ...]:
        """Where ``request``'s specialist writes its done file and checkpoints: the worktree first (the path the
        prompt advertises), then the workspace."""
        return (request.worktree, request.workspace) if request.worktree is not None else (request.workspace,)

    def _reap_watch(self, request: SpecialistSpawn) -> ReapWatch:
        """What the reaper polls for ``request``: each done file in the worktree first."""
        done_files = tuple(root / "specialist_done.json" for root in self._roots(request))
        return ReapWatch(workspace=request.workspace, done_files=done_files)

    def _partial_files(self, request: SpecialistSpawn) -> tuple[Path, ...]:
        """``request``'s partial checkpoints, worktree first: published while it runs and recovered as best-so-far on a
        budget kill; never a reap signal."""
        return tuple(root / "specialist_done.partial.json" for root in self._roots(request))

    def _reap_policy(self, request: SpecialistSpawn, held: HeldWorktree | None) -> ReapPolicy:
        """How ``request``'s specialist is reaped: the configured cadence, the ``extend_lease`` extension of its task
        re-read every poll, and its partial checkpoints forwarded to its progress callback while it runs."""
        return ReapPolicy(
            poll_interval_seconds=self.config.poll_interval_seconds,
            quiet_window_seconds=self.config.heartbeat_stale_seconds,
            extension_seconds=partial(wall_budget_extension, request.task_id),
            while_running=self._partial_publisher(request, held),
        )

    def _partial_publisher(
        self, request: SpecialistSpawn, held: HeldWorktree | None
    ) -> Callable[[float], Awaitable[None]] | None:
        """What republishes ``request``'s checkpoints written since the last poll; None without a progress callback."""
        progress_cb = request.progress_cb
        if progress_cb is None:
            return None
        partial_files = self._partial_files(request)
        newest = 0.0

        async def publish(elapsed: float) -> None:
            nonlocal newest
            newest = await self._publish_partial_progress(
                partial_files=partial_files, since_mtime=newest, elapsed=elapsed, progress_cb=progress_cb, held=held
            )

        return publish

    @staticmethod
    def _release_task(backend: str, request: SpecialistSpawn) -> None:
        """Drop what a task holds once its subprocess is gone, however it ended."""
        clear_wall_budget_extension(request.task_id)
        if backend == AGENT_BACKEND_DEEPSEEK:
            remove_dsh_profiles(request.workspace)

    def _agent_backend(self) -> str:
        """Return the agent CLI this dispatch should spawn.

        An explicitly configured backend wins; otherwise the deployment's
        selection decides (:func:`resolve_agent_backend`).

        Returns:
            str: :data:`AGENT_BACKEND_CLAUDE`, :data:`AGENT_BACKEND_CODEX` or :data:`AGENT_BACKEND_DEEPSEEK`.

        Raises:
            SpecialistAgentUnavailableError: If the selected backend is not
                one this dispatcher can spawn.
        """
        pinned = (self.config.agent_backend or "").strip().lower()
        backend = pinned or resolve_agent_backend()
        if backend not in (AGENT_BACKEND_CLAUDE, AGENT_BACKEND_CODEX, AGENT_BACKEND_DEEPSEEK):
            raise SpecialistAgentUnavailableError(
                f"agent_backend={self.config.agent_backend!r} is not one of "
                f"{AGENT_BACKEND_CLAUDE!r} / {AGENT_BACKEND_CODEX!r} / {AGENT_BACKEND_DEEPSEEK!r}"
            )
        return backend

    def _writable_dirs(self, workspace: Path, worktree: Path | None) -> list[str]:
        """Return the dirs an agent CLI may write, in precedence order.

        Worktree first (where patches are authored), then the workspace (where
        ``specialist_done.json`` lands). The framework source trees are absent:
        ``integrate_patch`` is their only writer. Reads are unaffected.

        Args:
            workspace (Path): Task workspace.
            worktree (Path | None): Per-task worktree, when present.

        Returns:
            list[str]: Directory paths, de-duplicated, in order.
        """
        dirs: list[str] = []
        if worktree is not None:
            dirs.append(str(worktree))
        dirs.append(str(workspace))
        return dirs

    def _build_codex_launch(
        self,
        *,
        workspace: Path,
        worktree: Path | None,
        system_prompt: str,
        base_env: Mapping[str, str],
        sandbox_off: bool = False,
    ) -> tuple[list[str], dict[str, str]]:
        """Build secure Codex argv, private config, and child-only env values.

        Codex 0.144.4 accepts ``developer_instructions`` in ``config.toml`` as a
        real developer-role message. The same schema declares MCP servers under
        ``mcp_servers``. The user prompt is represented only by the positional
        ``-`` marker and is supplied through file-backed stdin. ``sandbox_off``: Codex's own sandbox is off, whatever is
        configured, because the launch is confined already.
        """
        cfg = self.config
        executable = resolve_codex_executable(cfg.codex_executable)
        if not executable:
            raise SpecialistAgentUnavailableError(
                "no codex CLI found: set SpecialistSubprocessConfig.codex_executable, "
                "install `codex` on $PATH, or install the Codex SDK runtime "
                "(pip install 'hyperloom-inference_optimizer[llm]')"
            )
        resolver_env = codex_provider_resolver_overlay(base_env)
        try:
            provider_config = resolve_codex_provider_config(env=resolver_env)
        except CodexSessionError as exc:
            raise SpecialistAgentUnavailableError(f"codex gateway is not configured: {exc}") from exc
        sandbox_mode = _CODEX_BYPASS if sandbox_off else self._codex_sandbox_mode(base_env)

        provider_env_additions = dict(provider_config.env_additions)
        child_env_before_mcp = dict(base_env)
        child_env_before_mcp.update(provider_env_additions)
        effective_source = os.environ.copy()
        effective_source.update(resolver_env)
        effective_source.update(provider_env_additions)
        mcp_lines, mcp_env_additions = codex_mcp_config(
            cfg.mcp_config_path,
            source=effective_source,
            child_env=child_env_before_mcp,
            protected_env_names=frozenset(provider_env_additions),
        )
        env_additions = dict(provider_env_additions)
        env_additions.update(mcp_env_additions)
        codex_home = workspace / ".codex"
        try:
            write_private_codex_config(
                codex_home=codex_home,
                developer_instructions=system_prompt,
                mcp_lines=mcp_lines,
            )
        except OSError as exc:
            raise SpecialistAgentUnavailableError(
                f"cannot prepare private Codex config under {codex_home}: {exc}"
            ) from exc

        overrides = (*provider_config.overrides, *reasoning_effort_overrides(effective_source))
        cmd = self._codex_argv(executable, sandbox_mode, workspace, worktree, overrides)
        return cmd, env_additions

    @staticmethod
    def _codex_sandbox_mode(base_env: Mapping[str, str]) -> str:
        """The configured Codex sandbox mode; one that cannot run a specialist is refused."""
        try:
            sandbox_mode = resolve_codex_sandbox_mode(env=dict(base_env))
        except CodexSessionError as exc:
            raise SpecialistAgentUnavailableError(f"codex sandbox policy is not usable: {exc}") from exc
        if sandbox_mode == "read-only":
            raise SpecialistAgentUnavailableError(
                "Codex sandbox mode 'read-only' cannot run a specialist: "
                "the specialist must write its result and may need to author patches"
            )
        if sandbox_mode != _CODEX_BYPASS and not probe_codex_sandbox_capability(env=dict(base_env)):
            raise SpecialistAgentUnavailableError(
                f"Codex sandbox mode {sandbox_mode!r} requires a working bubblewrap "
                "sandbox, but the capability probe failed; refusing to fall back to bypass"
            )
        return sandbox_mode

    def _codex_argv(
        self, executable: str, sandbox_mode: str, workspace: Path, worktree: Path | None, overrides: tuple[str, ...]
    ) -> list[str]:
        """Assemble the ``codex exec`` argv for a specialist under ``sandbox_mode``."""
        cfg = self.config
        writable_dirs = self._writable_dirs(workspace, worktree)
        cmd: list[str] = [
            executable,
            "exec",
            "--json",
            "--strict-config",
            "--skip-git-repo-check",
        ]
        if sandbox_mode == _CODEX_BYPASS:
            cmd.append("--dangerously-bypass-approvals-and-sandbox")
        else:
            cmd.extend(["--sandbox", sandbox_mode])
        # Primary working root; the reap loop spawns with the same cwd.
        cmd.extend(["-C", str(worktree or workspace)])
        for extra_dir in writable_dirs[1:]:
            cmd.extend(["--add-dir", extra_dir])
        for override in (*CODEX_BASE_OVERRIDES, *overrides):
            cmd.extend(["-c", override])
        if cfg.model:
            cmd.extend(["-m", cfg.model])
        cmd.append("-")
        return cmd

    def _build_claude_cmd(
        self,
        *,
        system_prompt_file: Path,
        system_prompt: str,
        workspace: Path,
        worktree: Path | None,
        disallowed_tools: frozenset[str] = frozenset(),
    ) -> list[str]:
        """Assemble the ``claude`` CLI argv for a specialist subprocess.

        System and user prompts travel through separate channels: system via
        ``--system-prompt-file``, user via stdin.

        Args:
            system_prompt_file (Path): Destination for the written system prompt;
                passed to ``--system-prompt-file``.
            system_prompt (str): The system prompt text to write.
            workspace (Path): Task workspace surfaced as an ``--add-dir``.
            worktree (Path | None): Write-isolated worktree surfaced as the
                first ``--add-dir`` when present.
            disallowed_tools: Tool names to remove from the available set.

        Returns:
            list[str]: The full command argv to spawn.
        """
        write_text_nofollow(system_prompt_file.parent, (system_prompt_file.name,), system_prompt, mode=0o600)

        cfg = self.config
        cmd: list[str] = [
            cfg.claude_executable,
            "--print",
            "--output-format",
            "stream-json",
            "--verbose",
            # Unattended: a permission prompt waits with no output and no tool running, so the run is reaped as stale.
            # Worktrees and the tool denylist scope behaviour but are not filesystem containment.
            "--permission-mode",
            "bypassPermissions",
            # HOME and CLAUDE_CONFIG_DIR are forwarded for credentials; the operator's settings and hooks are not
            # the specialist's.
            "--setting-sources=",
            "--system-prompt-file",
            str(system_prompt_file),
        ]
        if cfg.model:
            cmd.extend(["--model", cfg.model])
        if disallowed_tools:
            cmd.extend(["--disallowedTools", ",".join(sorted(disallowed_tools))])
        from .leaf import build_leaf_agents_json

        cmd.extend(["--agents", build_leaf_agents_json()])
        if cfg.mcp_config_path:
            cmd.extend(["--mcp-config", cfg.mcp_config_path])
        for d in self._writable_dirs(workspace, worktree):
            cmd.extend(["--add-dir", d])
        return cmd

    async def _publish_partial_progress(
        self,
        *,
        partial_files: tuple[Path, ...],
        since_mtime: float,
        elapsed: float,
        progress_cb: Any,
        held: HeldWorktree | None = None,
    ) -> float:
        """Forward a freshly-rewritten partial checkpoint to ``progress_cb``.

        Publishes at most one file per call: worktree first, then workspace.

        Args:
            partial_files: Candidate checkpoint paths, worktree first.
            since_mtime: Newest mtime already published.
            elapsed: Seconds since spawn, passed to the callback.
            progress_cb: Async callback receiving ``(payload, elapsed)``.
            held: The worktree as recorded before the run: a checkpoint in it is read only through that directory,
                and none while its path names another (the agent may have left a link to any host directory there).

        Returns:
            The newest mtime seen, so the caller can skip unchanged files.
        """
        newest = since_mtime
        for cand in partial_files:
            if held is not None and cand.parent == held.path and not held.intact():
                continue
            try:
                mtime = cand.stat().st_mtime
            except OSError:
                continue
            if mtime <= since_mtime:
                continue
            payload = read_done(cand, held=held)
            if payload is None:
                continue
            newest = max(newest, mtime)
            try:
                await progress_cb(payload, elapsed)
            except sqlite3.Error:
                log.exception("specialist progress callback raised")
            break
        return newest


__all__ = [
    "SpecialistSubprocessConfig",
    "SpecialistSubprocessDispatcher",
]
