# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Component mode: a run that was aborted, its cause, and what clears it.

A part of ``arbor.component`` (``arbor/component.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from arbor.component_parts.names import UNREACHABLE_HEAD, _ABORTED_FILE, _REPLACE


def unreachable(session_dir) -> bool:
    """True when ABORTED.md says the run stopped because the model could not be reached."""
    try:
        text = (Path(session_dir) / _ABORTED_FILE).read_text(errors=_REPLACE)
    except OSError:
        return False
    return text.startswith(UNREACHABLE_HEAD)


#: ABORTED.md's line that says what ended the run and whose fault it is, as the classifier names them.
_CAUSE_LINE = re.compile(r"^Cause: (?P<cause>[a-z_+]+) \((?P<by>[a-z]+)\)$", re.MULTILINE)


#: ABORTED.md's line that names the node the run stopped on (arbor/execute/trees.py ``node_id``).
_NODE_LINE = re.compile(r"^Node: (?P<node>\S+)$", re.MULTILINE)


def cause_line(cause: str, by: str, node: str | None = None) -> str:
    return f"Cause: {cause} ({by})" + (f"\nNode: {node}" if node else "")


def aborted_node(session_dir) -> str | None:
    """The node an ABORTED.md was written on; None without the file or the line."""
    try:
        text = (Path(session_dir) / _ABORTED_FILE).read_text(errors=_REPLACE)
    except OSError:
        return None
    m = _NODE_LINE.search(text)
    return m["node"] if m else None


def another_node_may_serve(session_dir) -> bool:
    """Whether the run stopped because of its node (ABORTED.md's cause is the environment's: the kept tree did not
    serve there, or its cards were held): the same command may then go on elsewhere."""
    ended_by = aborted_cause(session_dir)
    return bool(ended_by) and ended_by[1] == "environment"


def clearable(session_dir) -> tuple[bool, str]:
    """Whether a ``clear`` message would set this session's ABORTED.md aside, and when it would not, why: the way
    back that stop already has. One function for both who ask: the message's handler (arbor/master.py), and the
    exit record of an ``aborted`` end (``clearable``), so the record never says yes where the message is refused.

    It takes a stop whose cause is the agent's, the harness's or the node's, and one that names no cause. It refuses
    a run nothing ended, an unreachable model, a moved validator, a stuck server and a stuck forge (cleared while
    the process still holds its card, the next iteration would serve beside it), and a change left in a submodule's
    content (cleared while it is there, every later reading would hold it)."""
    from arbor import outcome as oc
    if not (Path(session_dir) / _ABORTED_FILE).exists():
        return False, "nothing ended this run: there is no ABORTED.md to clear"
    if unreachable(session_dir):
        return False, "the model could not be reached: the same command goes on by itself once it answers"
    own_way = {oc.INSTRUMENT_MOVED: "a pinned validator moved: `python3 -m arbor repin` pins it again and sets "
                                    "the stop aside",
               oc.SERVER_STUCK: "a server of Arbor's did not stop: the stop is set aside at a start once that "
                                "server is gone and its cards are free",
               oc.FORGE_STUCK: "a kernel lane's forge did not stop: the stop is set aside at a start once that "
                               "forge is gone and the cards are free",
               oc.CHANGE_UNCARRIED: "a change was left in a submodule's content: the stop is set aside at a start "
                                    "once no submodule holds other content than Arbor recorded (put the "
                                    "submodule back as it was)"}
    cause = (aborted_cause(session_dir) or (None, None))[0]
    if cause in own_way:
        return False, own_way[cause]
    return True, ""


def clear_other_node(session_dir, node: str, now: float | None = None) -> str | None:
    """A start on another node than the one a run stopped on because of the node: that ABORTED.md moved aside, so the
    run goes on here; the new name. None, and nothing moved, on the same node, for any other stop, or when the stop
    does not name its node."""
    stopped_on = aborted_node(session_dir)
    if not another_node_may_serve(session_dir) or not stopped_on or not node or stopped_on == node:
        return None
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(time.time() if now is None else now))
    moved = Path(session_dir) / f"ABORTED-node-{stamp}.md"
    (Path(session_dir) / _ABORTED_FILE).rename(moved)
    return moved.name


def aborted_cause(session_dir) -> tuple[str, str] | None:
    """What ended a run that ABORTED.md ended, and whose fault it is (arbor/outcome.py's ``cause`` and ``by``, as the
    last row has them); None without the file or the line (an ABORTED.md from before the line, or a person's)."""
    try:
        text = (Path(session_dir) / _ABORTED_FILE).read_text(errors=_REPLACE)
    except OSError:
        return None
    m = _CAUSE_LINE.search(text)
    return (m["cause"], m["by"]) if m else None


def clear_unreachable(session_dir, now: float | None = None) -> str | None:
    """A resumed run after an `unreachable` exit: that ABORTED.md moved aside, so the run
    starts instead of exiting at once; the new name, or None when there was none to move.
    Any other ABORTED.md stays, and still ends the run (`aborted`)."""
    if not unreachable(session_dir):
        return None
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(time.time() if now is None else now))
    moved = Path(session_dir) / f"ABORTED-unreachable-{stamp}.md"
    (Path(session_dir) / _ABORTED_FILE).rename(moved)
    return moved.name
