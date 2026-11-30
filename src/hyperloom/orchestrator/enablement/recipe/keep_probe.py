# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""KEEP-time observation of the graded environment.

The only durable version assertions today are build-time: captured before any
later setup command or patch runs, then used to validate the final image. This
observes the assertion set and the distribution closure *at* the KEEP, after
every mutation that reaches the launched image, through the interpreter the
accepted bench launched and under the override that bench applied.

A bare-environment probe would report a different environment than the one
graded -- a source build reaches its packages only through the override's
prefixes -- so both probes run with the override applied exactly as the launch
applies it. Where the launching interpreter is not the orchestrator's to
resolve, nothing is reported: naming a plausible interpreter would reproduce the
defect this closes in a new place.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess  # nosec B404 - local interpreter probe, argv-only, no shell.
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

log = logging.getLogger(__name__)

_PROBE_TIMEOUT_SEC = 120

#: One invocation returns both the closure and the assertion set; the adapters'
#: own helper makes the same shape of call one package at a time.
_PROBE_SCRIPT = (
    "import json,sys\n"
    "import importlib.metadata as m\n"
    "d={}\n"
    "for dist in m.distributions():\n"
    "    name=(dist.metadata['Name'] if dist.metadata else '') or ''\n"
    "    if name:\n"
    "        d[name]=dist.version or ''\n"
    "print(json.dumps({'interpreter_tag': sys.version.split()[0], 'interpreter': sys.executable, "
    "'distributions': d}))\n"
)


def _is_attempt_row(entry: Any) -> bool:
    """True for a build-attempt row; a row with no outcome recorded none."""
    return isinstance(entry, dict) and entry.get("ok") is not None


def select_linked_build(enablement: Mapping[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return the ``(sentinel, attempt_row)`` pair of the final round's build.

    A build is linked to a round when its routing sentinel's ``probe_task_id``
    equals that round's task id -- an equality between two fields product code
    already writes, so "this build produced the environment the round validated"
    is decidable from data rather than inferred from recency. The attempt row is
    then joined by ``Path(attempt_root).name == task_id``; being an equality it
    is order-independent, so concurrent completions interleaving in the manifest
    cannot bind a step to another build's row.

    The round is ``last_specialist_task_id`` while that marker is set, and
    otherwise the kept rounds, latest first. The marker alone is not enough to
    key a recipe on: it is one-shot, consumed the moment a specialist-requested
    build is enqueued, so by the time the recipe is emitted the build it points
    at has usually cleared it. The kept rounds live as long as the recipe does,
    and a build requested by a round that was kept is part of the accepted stack
    whether or not it was the last one.

    A sentinel is recognized by that equality alone, never by the absence of an
    outcome: routing merges its fields into the attempt row of the same build
    whenever one is already in the manifest, which for a build the executor ran
    is always, so the linked sentinel and the joined row are usually one row.

    Returns:
        ``(None, None)`` when no sentinel is linked; ``(sentinel, None)`` when
        the linked build has no matching attempt row.
    """
    manifest = enablement.get("build_manifest")
    if not isinstance(manifest, list):
        return None, None
    for candidate in _linkable_round_ids(enablement):
        for entry in manifest:
            if not isinstance(entry, dict):
                continue
            if str(entry.get("probe_task_id") or "").strip() != candidate:
                continue
            task_id = str(entry.get("task_id") or "").strip()
            for row in manifest:
                if _is_attempt_row(row) and task_id and Path(str(row.get("attempt_root") or "")).name == task_id:
                    return entry, row
            return entry, None
    return None, None


def _linkable_round_ids(enablement: Mapping[str, Any]) -> list[str]:
    """Return the round ids a build may be linked through, most recent first."""
    out: list[str] = []
    marker = str(enablement.get("last_specialist_task_id") or "").strip()
    if marker:
        out.append(marker)
    rounds = enablement.get("kept_rounds")
    if isinstance(rounds, list):
        for row in reversed(rounds):
            if not isinstance(row, dict):
                continue
            task_id = str(row.get("task_id") or "").strip()
            if task_id and task_id not in out:
                out.append(task_id)
    return out


def resolve_keep_interpreter(override: Mapping[str, Any] | None, *, server_python: str = "") -> str:
    """Return the interpreter the graded server ran, or ``""``.

    Within the override the priority is ``runtime_python_exe`` then
    ``framework_python`` -- the order ``apply_runtime_override`` itself encodes
    and the launcher reads back. An override naming neither falls back to the
    interpreter the caller resolved: an enablement that patches the framework in
    place never provisions a runtime, and without the fallback that topology's
    closure would stay unobserved.

    Args:
        override: The runtime override launch bound, if any.
        server_python: The interpreter that launched the graded server when
            the override names none -- the server's ``framework_python``, which
            on a split-venv host is not the benchmark client's own.
    """
    resolved = str((override or {}).get("runtime_python_exe") or "").strip()
    resolved = resolved or str((override or {}).get("framework_python") or "").strip()
    if resolved:
        return resolved
    return str(server_python or "").strip()


def keep_assertion_packages(
    *,
    provision_versions: Mapping[str, str] | None,
    build_manifest: Sequence[Any],
    specialist_task_id: str,
) -> tuple[str, ...]:
    """Return the package names whose versions are asserted at the KEEP.

    Both sources contribute names only. Every version in the assertion set is
    the one the KEEP probe observes; substituting a provisioning-time or
    build-time version is the defect that observation exists to close.

    Args:
        provision_versions: The round's provisioning map, or ``None`` when no
            provisioning stage ran at all -- a KEEP reached through a build's
            launch-only probe. A stage that ran and installed nothing names
            nothing, and does not borrow the build's names.
        build_manifest: The durable build manifest the linked attempt is joined
            from. Read only when no provisioning stage ran, because keying the
            names on a provisioning result would otherwise leave every accepted
            build -- the principal path carrying version assertions --
            permanently unobserved.
        specialist_task_id: The round declaring this KEEP, whose probe the
            linked build's routing sentinel names.

    Returns:
        The names to assert, empty when no source names any, which the
        sufficiency rules read as an assertion set never observed at the KEEP.
    """
    if provision_versions is not None:
        return tuple(str(name) for name in provision_versions)
    _sentinel, row = select_linked_build(
        {"build_manifest": list(build_manifest or []), "last_specialist_task_id": specialist_task_id}
    )
    return tuple(str(name) for name in (row or {}).get("installed_versions") or {})


def probe_environment_closure(
    interpreter: str,
    *,
    env: Mapping[str, str],
    packages: tuple[str, ...] = (),
) -> tuple[dict[str, Any], dict[str, str]]:
    """Observe the distribution closure and the assertion set at the KEEP.

    Args:
        interpreter: The interpreter the graded server ran.
        env: The environment the graded server was launched into, composed by
            the caller. It is what the probe runs under, because a ``PYTHONPATH``
            the launch saw and the probe does not yields a closure that is
            missing distributions the KEEP actually depended on.
        packages: Names to lift into the assertion map.

    Returns:
        ``(environment_closure, installed_versions_at_keep)``; both empty when
        the probe cannot run or returns nothing, which the sufficiency rules
        read as absent rather than as an empty environment.
    """
    if not interpreter:
        return {}, {}
    env = dict(env)
    try:
        completed = subprocess.run(  # nosec B603 - argv-only, no shell.
            [interpreter, "-c", _PROBE_SCRIPT],
            capture_output=True,
            text=True,
            env=env,
            timeout=_PROBE_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        log.debug("enablement: KEEP environment probe failed to spawn", exc_info=True)
        return {}, {}
    if completed.returncode != 0:
        return {}, {}
    try:
        payload = json.loads(completed.stdout or "{}")
    except ValueError:
        return {}, {}
    distributions = {str(k): str(v) for k, v in (payload.get("distributions") or {}).items()}
    if not distributions:
        return {}, {}
    closure = {
        "interpreter_tag": str(payload.get("interpreter_tag") or ""),
        "interpreter": str(payload.get("interpreter") or ""),
        "distributions": distributions,
    }
    lowered = {name.lower().replace("-", "_"): version for name, version in distributions.items()}
    assertions = {
        pkg: lowered[pkg.lower().replace("-", "_")] for pkg in packages if pkg.lower().replace("-", "_") in lowered
    }
    return closure, assertions


def _keep_probe_env(override: Mapping[str, Any] | None) -> dict[str, str]:
    """Return the inherited environment with the graded override applied."""
    from hyperloom.inference_optimizer.runtime_environment import apply_runtime_override

    env = dict(os.environ)
    if override:
        apply_runtime_override(env, dict(override))
    return env


def graded_framework(params: Mapping[str, Any], materialized_config: str) -> str:
    """Return the framework the graded launch served, config first.

    The materialized config is what the launch read, so its own
    ``benchmark.framework`` outranks the round's params and the ambient
    ``$FRAMEWORK``; those decide only for a round that named no config, or
    whose config declares no framework.
    """
    if materialized_config:
        from ...actions.executors.serving._server_argv import config_point

        declared = config_point(materialized_config).framework.strip().lower()
        if declared:
            return declared
    from hyperloom.inference_optimizer.framework_registry import DEFAULT_FRAMEWORK

    return str(params.get("framework") or os.environ.get("FRAMEWORK") or DEFAULT_FRAMEWORK).strip().lower()


def graded_launch_env(override: Mapping[str, Any] | None, materialized_config: str) -> dict[str, str]:
    """Return the environment the graded server was launched into.

    The override is applied first and the config's ``benchmark.envs`` over
    it, matching the order the launch itself composes them in. Resolving
    *which* interpreter the graded launch used has to happen under this same
    environment -- an override or a config that rewrites ``PATH`` selects a
    different executable than the ambient one does.
    """
    env = _keep_probe_env(override)
    if not materialized_config:
        return env
    from ...actions.executors.serving._server_argv import config_launch_env

    return config_launch_env(materialized_config, env)


@dataclass(frozen=True)
class KeepEvidence:
    """What a round's provisioning and build left behind for its KEEP probe.

    Attributes:
        build_manifest: The durable build manifest the linked attempt is joined from.
        specialist_task_id: The round declaring this KEEP.
        provision_result: The round's provisioning result, or ``None`` when no
            provisioning stage ran.
    """

    build_manifest: Sequence[Any]
    specialist_task_id: str
    provision_result: Any


def probe_keep_environment(
    params: Mapping[str, Any],
    evidence: KeepEvidence,
    *,
    framework: str,
    materialized_config: str = "",
) -> tuple[dict[str, Any], dict[str, str]]:
    """Observe the closure and assertion set under the accepted runtime.

    The runtime is the round's own provisioning result when it provisioned
    one, else the override the round was dispatched with -- a KEEP reached
    through a build's launch-only probe has no provisioning stage at all, so
    keying on it would leave every accepted build permanently unobserved.
    An enablement that patches the framework tree in place has neither, and
    is graded under the *serving framework's* interpreter with no override
    applied; the probe runs there too, because a closure observed only when
    some runtime was provisioned is absent for exactly the topology whose
    replay most needs it. The composed launch environment is what both the
    interpreter resolution and the probe itself run under. That fallback is
    ``_resolve_probe_python``, the single source of the server's
    ``framework_python``, on every backend -- on a split-venv host the
    benchmark client runs from one venv while the server runs from another,
    and recording the client's distributions against that KEEP would be a
    confidently wrong closure, which is worse than an absent one.

    Both the framework and the environment that fallback resolves against
    come from the accepted round's own materialized config -- the same
    artifact the launch read -- overlaid with the runtime override, because
    a config's ``benchmark.envs`` can itself set ``PATH`` and decide which
    executable the graded server was. Resolving against the ambient process
    environment instead names whichever interpreter this coordinator happens
    to see. ``framework`` is therefore the caller's ``graded_framework``.
    The packages named in the assertion set are sourced the same way, from
    the build attempt this round's probe was opened for when no provisioning
    stage ran; their versions are the probe's observation either way.
    """
    from ...actions.executors._benchmark_interpreter import _resolve_probe_python

    provision_result = evidence.provision_result
    override: dict[str, Any] = {}
    if provision_result is not None and getattr(provision_result, "ok", False):
        override = provision_result.runtime.to_runtime_override()
    if not override:
        raw = params.get("runtime_override")
        override = dict(raw) if isinstance(raw, dict) else {}
    graded_env = graded_launch_env(override, materialized_config)
    interpreter = resolve_keep_interpreter(override, server_python=_resolve_probe_python(framework, env=graded_env))
    provision_versions = (
        None if provision_result is None else getattr(provision_result, "installed_versions", None) or {}
    )
    packages = keep_assertion_packages(
        provision_versions=provision_versions,
        build_manifest=evidence.build_manifest,
        specialist_task_id=evidence.specialist_task_id,
    )
    # The serving framework is always asserted: an enablement that patches it
    # in place provisions and builds nothing, so without this it names no
    # package at all, while its patches hold only against the version graded.
    packages = tuple(dict.fromkeys((*packages, framework))) if framework else packages
    return probe_environment_closure(interpreter, env=graded_env, packages=packages)
