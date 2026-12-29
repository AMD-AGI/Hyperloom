# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Master: a start's refusals and warnings.

A part of ``arbor.master``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from arbor import component, directions, lifecycle, triggers
from arbor.pack.loader import config_problems

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.master")


def _interface_warning(campaign) -> str | None:
    """What the host's ``component.interface`` warns of against this Arbor's contract; None without one, or when this
    Arbor serves it."""
    raw = component.block(campaign.config) if component.is_component(campaign) else {}
    if not isinstance(raw, dict) or raw.get("interface") is None:
        return None
    from arbor import interface

    return interface.declared_mismatch(raw["interface"])


def _pack_answers(campaign, allow_results: bool = False) -> tuple[list[str], list[str]]:
    """What the pack's check answers a start in this campaign's mode: (refused, warnings)."""
    from arbor.pack import schema as pack_schema

    mode = pack_schema.COMPONENT if component.is_component(campaign) else pack_schema.STANDALONE
    return pack_schema.start(campaign.pack.pack_dir, mode, allow_results)


def _add_new(into: list[str], found: list[str]) -> None:
    """Append to ``into`` what ``found`` says that ``into`` did not hold before this call, in order."""
    into += [said for said in found if said not in into]


def _add_each(into: list[str], found: list[str]) -> None:
    """Append to ``into``, one by one, what ``found`` says that ``into`` does not hold: a thing said twice is added
    once."""
    for said in found:
        if said not in into:
            into.append(said)


def _prompt_refusals(campaign, session_dir) -> list[str]:
    """A prompt profile or override that names a file that is not there (arbor/policy/prompts.py): refused now, not at the
    first agent turn, and never a silent fall back to the built-in instructions."""
    from arbor.policy import prompts

    refused = []
    for role in prompts.ROLES:
        try:
            prompts.template(campaign.config, role, session_dir, prompts.base_dir(campaign))
        except prompts.PromptError as exc:
            refused.append(str(exc))
    return refused


def _power_guard_warnings(campaign) -> list[str]:
    """A power guard with the sampler off is never checked, and a guard that is never checked reads exactly like
    one that always holds (arbor/measure/guards.py leaves an unreported metric unchecked). Said at the start, where
    it can still be fixed, rather than found in a row."""
    from arbor import objective as _objective

    _asked_power = sorted(
        {
            g.get("metric")
            for g in ((_objective.effective(campaign) or {}).get("guards") or [])
            if g.get("metric") in _objective.POWER_KEYS
        }
    )
    if _asked_power and str((campaign.config.get("server_env") or {}).get("POWER_SAMPLE", "")) != "1":
        return [
            f"the objective guards {', '.join(_asked_power)}, which only the power sampler writes, and "
            f"POWER_SAMPLE is not 1 in server_env: every one of those guards will go unchecked"
        ]
    return []


#: What a campaign told to stop at its map is refused with when it runs no map rounds.
_NO_MAP_TO_STOP_AT = (
    'component.stop_at "map" needs map rounds, which this campaign does not '
    "run: they need the dossier skill in the pack, a workload that is not a "
    "document, and map_rounds above 0. It would never write a map"
)


def _add_said(into: list[str], said: str | None) -> None:
    """Append ``said`` to ``into`` where it says something and is not there yet."""
    if said and said not in into:
        into.append(said)


def _container_workspace(campaign, session_dir) -> tuple[str, str] | None:
    """The container and the root of its workspace, for a session that has both; else None."""
    container, root = campaign.config.get("docker_container"), campaign.config.get("workspace_root")
    return (container, root) if session_dir and container and root else None


def _history_refusal(campaign, session_dir) -> str | None:
    """A fresh session on a workspace with history behind its start: every diff and the round end's A/B would be
    taken against the history's first commit (arbor/execute/workspace.py ``history_problem``). A session that has
    started keeps going as it was."""
    container, root = campaign.config.get("docker_container"), campaign.config.get("workspace_root")
    if not (session_dir and container and root) or (Path(session_dir) / "session.json").exists():
        return None
    from arbor.execute import workspace as _workspace

    try:
        return _workspace.history_problem(container, root, campaign.config)
    except Exception:  # a workspace that cannot be read is another check's to refuse
        _logger.debug("the workspace's history was not read at the start", exc_info=True)
        return None


def _mount_refusal(campaign, session_dir) -> str | None:
    """A standalone container must see the session where the bench writes: <session_mount>/<name>. Checked at every
    start, a resume included, before any GPU time."""
    if component.server_on_host(campaign) or not session_dir:
        return None
    from arbor.execute.workspace import session_mount_problem

    session_dir.mkdir(parents=True, exist_ok=True)
    return session_mount_problem(
        campaign.config.get("docker_container", ""),
        session_dir,
        campaign.config.get("session_mount", "/workspace/sessions"),
    )


def start_refusals(
    campaign, session_dir, allow_results: bool = False, write: bool = True
) -> tuple[list[str], list[str]]:
    """Why a start of ``campaign`` is refused before it touches the session, and the warnings it gives: (refused,
    warnings). ``prepare`` acts on them; ``arbor check`` (arbor/cli/check.py) asks for them without starting, with
    ``write`` False: no ``host_launch.json``, which a host reads as a start's."""
    # The mode (arbor/component.py; docs/component-mode.md decision 3): an unknown mode,
    # a component config without a deadline or session_root, off "@host" or under
    # ARBOR_ROLL=1, or a mode the session did not start in, exits 2 before anything else
    # touches the session. In component mode so does a campaign that does not validate
    # (a missing script, a broken pack): it would only crash later, and a host resumes a crash.
    refused = component.refusals(campaign.config, os.environ, session_dir)
    # The campaign's plugins (arbor/plugins.py): one that does not load, or does at a point what the point does not
    # allow, refuses the start in either mode.
    from arbor import plugins

    _add_new(refused, plugins.refusals(campaign.config))
    # A callback on a retired event, which never fired (arbor/lifecycle/__init__.py RETIRED_EVENTS): a warning, this release.
    warnings: list[str] = triggers.callback_warnings(campaign.config)
    # A session written in a format this Arbor does not continue (arbor/checkpoints/, version.CONTINUES).
    from arbor import checkpoints

    _add_new(refused, checkpoints.refusals(session_dir))
    refused += _prompt_refusals(campaign, session_dir)
    # The pack, held to its definition (arbor/pack/schema.py), in both modes: a finding whose type refuses (the pack
    # cannot be read, a campaign on it cannot run, a key is retired) refuses the start; every other is a warning.
    pack_refused, pack_warnings = _pack_answers(campaign, allow_results)
    _add_new(refused, pack_refused)
    warnings += pack_warnings
    # The bench's GPU count against the launch's, where the config already shows both (arbor/measure/scope.py): said
    # before a server is booted for a root that would not be measured.
    from arbor.measure import scope as _scope

    _add_new(warnings, _scope.config_warnings(campaign.config))
    # The tools the host side starts by name (arbor/execute/watch.py): a campaign that serves, on a host with no curl.
    from arbor.execute import watch as _watch

    _add_new(warnings, _watch.start_warnings(campaign.config))
    # The layout the campaign's own config tells the bench, against the one its own launch serves: refused, in both
    # modes. Its root would set a bar on one scale; its iterations would not be measured (`bench_divisor`); and an
    # agent that then changed the count in the live config would be read on another scale than the bar, a gain of
    # that factor with nothing served differently. The person who wrote the config corrects it, before any server.
    own_off = _scope.own_config_off(campaign.config)
    if own_off:
        refused.append("config: " + _scope.layout_said(own_off, own=True))
    # A bound on one turn that will end none (`agent_turn_minutes`): on the other agent backend, or at or above the
    # agent phase's cap.
    _add_new(warnings, component.agent_turn_warnings(campaign.config))
    if component.is_component(campaign):
        # The config's keys, under a host only: standalone configs differ (a document campaign has no bench).
        _add_new(refused, config_problems(campaign))
        # The contract the host says it speaks (component.interface): one this Arbor does not serve is a warning, never
        # a refusal (arbor/interface.py ``declared_mismatch``).
        said = _interface_warning(campaign)
        if said:
            warnings.append(said)
    # What the campaign is made of (arbor/lifecycle/makeup.py): a serving pack that says nothing about its skills gives its
    # agent no dossier, no map and no profiler, in either mode.
    from arbor.lifecycle import makeup

    try:
        warnings += makeup.warnings(makeup.of(campaign, lifecycle.arbor_root(campaign)))
    except Exception as exc:  # the table never stops a start
        _logger.debug("the campaign's make-up was not read for its warnings", exc_info=True)
        print(f"[arbor] could not read the campaign's make-up: {exc}", file=sys.stderr, flush=True)
    # The objective (arbor/objective.py): one Arbor cannot read, or another than the session started on.
    from arbor import objective as _objective

    _add_said(refused, _objective.problem(campaign, session_dir))
    # The cards' power cap, performance level and partition, where the config declared them
    # (arbor/measure/host_platform.py). A cap that did not take is not a quality problem but a correctness one:
    # the config declares 900 W, the cards are at 1400, and every number the session books
    # carries a cap nobody held it to. Declaring nothing asserts nothing, and the state is recorded
    # either way; it is the gap between what was declared and what is true that refuses a start.
    from arbor.measure import host_platform as _platform

    if _platform.declares(campaign.config):  # declaring nothing reads no card at all
        _add_each(refused, _platform.declared_problems(_platform.gpus_for(campaign.config), campaign.config))
    _add_each(warnings, _power_guard_warnings(campaign))
    # A set map waits for a profile of the served config unless the pack or config opts out, with a reason
    # (arbor/profile_gate.py): an opt-out without one is refused here, not found at the first map.
    from arbor import profile_gate

    _add_new(refused, profile_gate.refusals(campaign))
    if component.stops_at_map(campaign.config) and not directions.enabled(campaign):
        refused.append(_NO_MAP_TO_STOP_AT)
    # host_launch.json: Arbor's base launch beside the host's record, refused or not, for the
    # host to read (arbor/base_launch.py). Only when the host names a record.
    if write and component.is_component(campaign) and session_dir:
        from arbor import base_launch

        try:
            base_launch.write(campaign.config, session_dir)
        except OSError as exc:
            print(f"[arbor] could not write {base_launch.HOST_LAUNCH_FILE}: {exc}", file=sys.stderr, flush=True)
    # With nothing refused so far, the container's side, the first that says something. First the kept tree: a
    # standalone session that starts again in another container must find its kept tree there
    # (arbor/execute/kept.py ``foreign``). Here for a clean workspace, so that ``arbor check`` says it too; a dirty
    # one (a launcher's restore, not committed yet) is compared once the start has committed it (``kept.ensure``).
    # The look is made here and not in a function of its own: it loads the session's kept record, which is read
    # no deeper than it was. Then a history behind a fresh session's start, and a session the container does not see.
    if not refused:
        wrong, where = None, _container_workspace(campaign, session_dir)
        if where:
            from arbor.execute import kept as _kept, workspace as _workspace

            try:
                dirty = _workspace.has_changes(*where)
                wrong = None if dirty else _kept.foreign(where[0], campaign.config, session_dir)
            except Exception:  # a workspace that cannot be read is another check's to refuse
                _logger.debug("the workspace was not read for a tree that is not the kept one", exc_info=True)
        wrong = wrong or _history_refusal(campaign, session_dir) or _mount_refusal(campaign, session_dir)
        if wrong:
            refused.append(wrong)
    return refused, warnings
