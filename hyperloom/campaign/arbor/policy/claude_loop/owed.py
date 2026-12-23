# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: the skills a turn owes: the hooks that record and gate them, what a turn owes, what its row says.

A part of ``arbor.policy.claude_loop``, which gives every name here back but one; import from there. The one is
``_owed_unchecked_said``, which a function here binds again (``global``): a copy in the entry would stay
what it was at the import, so it is read and set here.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from arbor.lifecycle import owed as _owed

from arbor.policy.claude_loop.values import _DATACLASS_FIELDS, _THREE
from arbor.policy.claude_loop.shapes import _Owes, _Turn

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


#: How often a turn that ends with an owed skill unused is held and told so, before it is left unpaid (arbor/lifecycle/owed.py).
OWED_HOLDS = 2
#: How often a call that reads the campaign's code is refused while a skill owed before that read is unused; the
#: next one passes, and the skill stays owed.
OWED_DENIALS = _THREE


def _owed_callbacks(owes: _Owes):
    """The turn's two hooks for its owed skills, as the agent SDK calls a hook (``input_data, tool_use_id,
    context``): ``used`` records each Skill and Read call of the main agent (PostToolUse), and ``stop`` holds a turn
    that ends with an owed skill unused, telling the agent which, at most ``OWED_HOLDS`` times (Stop).

    Both come over the SDK's one control channel, in order, so ``stop`` has seen every call before it. The turn's
    own log of blocks (``_log_block``) runs in the reader of the messages, which can be behind. A call made inside a
    sub-agent carries ``agent_id`` and pays nothing: the skill is meant to shape the main turn."""

    async def used(input_data, tool_use_id=None, context=None):
        if not input_data.get("agent_id"):
            owes.calls.append({"tool": input_data.get("tool_name"), "input": input_data.get("tool_input") or {}})
        return {}

    async def stop(input_data, tool_use_id=None, context=None):
        left = owes.left()
        if not left or owes.holds >= OWED_HOLDS:
            return {}
        owes.holds += 1
        names = ", ".join(f"`{e['skill']}`" for e in left)
        costs = any(owes.costs(e) for e in left)
        print(
            f"[arbor] the turn ended with {names} owed and unused: held ({owes.holds} of {OWED_HOLDS})",
            file=sys.stderr,
            flush=True,
        )
        return {
            "decision": "block",
            "reason": (
                f"This turn owes {names}, not used yet. Use {'it' if len(left) == 1 else 'each'} now "
                f"with the Skill tool, let it shape your change, then finish the turn as its "
                f"instructions say."
                + (" A turn that ends without it is not taken." if costs else "")
                + f" (Asked {owes.holds} of {OWED_HOLDS} times.)"
            ),
        }

    return used, stop


def _owed_gate(owes: _Owes):
    """The turn's hook for a skill owed before it reads the campaign's code (PreToolUse, which runs before the
    call does): a call of the main agent that reads the code (``owed.blocks``) is refused, and told why
    (``owed.denial``), while the skill is unused. From the turn's first such call on, refused or not, the skill is
    owed as any other, so the row of a turn that used it before reading says ``used``.

    The skill counts as used here once the agent has made its Skill call (or read one of its files): the call's
    result is the proof the row goes by, and it comes later. A read is refused ``OWED_DENIALS`` times for a skill,
    then passes: the turn's end still holds for it. A skill the turn did not load is not waited for; the read is
    noted, and the row says ``unchecked``."""

    async def before(input_data, tool_use_id=None, context=None):
        if input_data.get("agent_id"):
            return {}
        tool, given = input_data.get("tool_name"), input_data.get("tool_input") or {}
        if tool in (_owed.SKILL_TOOL, _owed.READ_TOOL):
            owes.issued.append({"tool": tool, "input": given})
        for entry in owes.entries:
            if entry.get("at") != _owed.AT_READ or not _owed.blocks(entry, tool, given):
                continue
            name = entry["skill"]
            owes.reads.add(name)
            if _owed.pays(entry, owes.issued) or name in owes.missing or owes.denials.get(name, 0) >= OWED_DENIALS:
                continue
            owes.denials[name] = owes.denials.get(name, 0) + 1
            print(
                f"[arbor] a {tool} call reads the campaign's code with `{name}` owed and unused: refused "
                f"({owes.denials[name]} of {OWED_DENIALS})",
                file=sys.stderr,
                flush=True,
            )
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": _owed.denial(entry),
                }
            }
        return {}

    return before


#: The tools a read gate looks at: the ones that read by path, the shell, and the Skill tool that lifts it.
_GATED_TOOLS = "|".join((*_owed.PATH_TOOLS, _owed.SHELL_TOOL, _owed.SKILL_TOOL))


def _owed_hooks(owes: _Owes | None, options_cls) -> dict | None:
    """The SDK's ``hooks`` for a turn that owes skills, or None: when it owes none, or when this SDK has no hooks
    (the turn then runs as it always did, and ``owes`` says why nothing was checked)."""
    if owes is None or not owes.entries:
        return None
    if "hooks" not in getattr(options_cls, _DATACLASS_FIELDS, {}):
        owes.unchecked_why = "this agent SDK has no hooks"
        return None
    try:
        from claude_agent_sdk import HookMatcher
    except ImportError:
        owes.unchecked_why = "this agent SDK has no hooks"
        return None
    used, stop = _owed_callbacks(owes)
    owes.checked = True
    hooks = {
        "PostToolUse": [HookMatcher(matcher=f"{_owed.SKILL_TOOL}|{_owed.READ_TOOL}", hooks=[used])],
        "Stop": [HookMatcher(hooks=[stop])],
    }
    if any(entry.get("at") == _owed.AT_READ for entry in owes.entries):
        hooks["PreToolUse"] = [HookMatcher(matcher=_GATED_TOOLS, hooks=[_owed_gate(owes)])]
    return hooks


_owed_unchecked_said = False


def _say_owed_unchecked(why: str) -> None:
    """Once a run: owed skills are said in the prompt and cannot be checked, so no turn is refused for one."""
    global _owed_unchecked_said
    if not _owed_unchecked_said:
        _owed_unchecked_said = True
        print(
            f"[arbor] owed skills are not enforced in this run ({why}): each row says `unchecked`",
            file=sys.stderr,
            flush=True,
        )


def _kernel_lane(map_doc: dict | None, proposing: bool, forged: bool) -> bool:
    """Whether a turn is a kernel lane's, which owes the lane's skills: a proposing turn of a map that is a kernel
    plan's lane, whose stage the forge did not do."""
    # A kernel plan's lane (a stretch's, or such a lane's own session): not a dealt worker's order or a host's
    # plan, which are lanes too and carry no stages.
    lane = (map_doc or {}).get("lane") or {}
    # A turn whose stage the forge did (``forged``) writes no kernel, so it owes none of the lane's skills.
    return bool(
        proposing and not forged and (map_doc or {}).get("scope") == "lane" and lane.get("kind") == "kernel-plan"
    )


def _add_plugin_folders(entries: list[dict], plugins) -> None:
    """Give each owed entry's folders the copy the turn sees: a family's skill is in the plugin built for the
    session (one of ``plugins``, the folder named for the family), not in the repository."""
    for entry in entries:
        family, _, leaf = str(entry["skill"]).partition(":")
        if leaf:
            entry["folders"] = [
                *(entry.get("folders") or ()),
                *(str(Path(p) / "skills" / leaf) for p in plugins or () if Path(p).name == family),
            ]


def _turn_owes(context: _Turn, names, plugins, proposing: bool = True, forged: bool = False) -> _Owes | None:
    """What an agent turn owes (arbor/lifecycle/owed.py): None when it owes nothing, so the turn runs as it always did. Each
    entry's folders gain the copy the turn sees: a family's skill is in the plugin built for the session, not in the
    repository. A skill's metadata never stops an iteration: an error here owes nothing.

    The proposing turn owes by the round's rows. A chapter's own turn (``proposing`` false: the dossier's, the
    map's) proposes no change and is no turn of the round's count: it owes only the skills owed before the code is
    read, and what it leaves unpaid refuses nothing."""
    campaign, state, arbor_root, map_doc = context.campaign, context.at.state, context.arbor_root, context.map_doc
    if not names:
        return None
    try:
        from arbor import skillcheck

        rows = state.lessons or []
        since = int((map_doc or {}).get("round_started") or 0)
        outcomes, turn = _owed.history(rows, since) if proposing else ([], 0)
        kernel_lane = _kernel_lane(map_doc, proposing, forged)
        entries = _owed.owes(
            names,
            skillcheck.find(Path(arbor_root)),
            config=campaign.config,
            so_far=_owed.Round(outcomes, turn, _owed.carried(rows, since) if proposing else {}, lane=kernel_lane),
        )
    except Exception as exc:  # a turn whose dues cannot be read owes nothing, and the line says so
        _logger.debug("what the turn owes was not read", exc_info=True)
        print(
            f"[arbor] WARNING: what this turn owes could not be read ({exc}): it owes nothing",
            file=sys.stderr,
            flush=True,
        )
        return None
    _add_plugin_folders(entries, plugins)
    return _Owes(entries, refuses=proposing) if entries else None


def _owed_record(turns: list[_Owes]) -> list[dict]:
    """The row's ``skills_owed`` for an iteration's turns, in order: a skill is named once, by its last turn."""
    last: dict[str, dict] = {}
    for owes in turns:
        for entry in owes.record():
            last.pop(entry["skill"], None)
            last[entry["skill"]] = entry
    return list(last.values())
