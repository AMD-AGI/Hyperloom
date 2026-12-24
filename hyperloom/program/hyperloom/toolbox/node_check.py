# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What another node must show before a session places a branch on it, read on the node itself.

A branch on another node is judged at home: its keeps are measured again by the session's toolbox, merged as patches on
the files of the installed package, and read from its worktree by path. That holds only where the node runs the
session's image and sees the session's directory at the path it has at home. And nothing at home reads another node's
cards: a node can be given with a card another process holds, or at another power setting than the session declares.

So each node is proved once, when the session starts (:func:`prove_node`), by one command run in its container: this
module, by the interpreter the session itself runs on, which is at the same path there if the image is the same, with
the import path the session was started with and the name of its snapshot of an operator's tree, since a node's line
starts from the container's own environment. The
command answers on its standard output, in JSON, with what it read (:func:`facts`), and :func:`problems` holds the
answer to the session's own:

- the node answers to the name it was given under (:func:`~hyperloom.sandbox.node.node_name`);
- its commands run as the session's account;
- its image is the session's (:func:`~hyperloom.measure.pins.pin_session_image`, read there as the session read it:
  the image the node's own container names, else the identity of its software stack, so a node that names none is not
  taken for one of an image the session's launcher named);
- it sees the session's directory: a file the session wrote there a moment before reads the same;
- no other account can reach that directory (:func:`private_to`): the node executes scripts the session writes there;
- no process holds any of the cards the node was given with;
- those cards are of the kind the session's own are (:meth:`~hyperloom_common.gpu_card.GpuCard.same_kind`): what an
  agent tunes on another kind is measured again on the session's and wasted;
- they read as the session declares its own (:func:`~hyperloom.measure.runner.hardware.check_settings`);
- it can read what a branch reads outside that directory as the session reads it at home, such as the model and the
  staged tools the bench's client runs from (:attr:`NodeRequest.reads`);
- it has the programs a branch's commands run by name where this machine finds them, such as the session's
  ``python3`` and the agent's CLI (:attr:`NodeRequest.runs`): a command there is given this machine's ``PATH``, so
  a program that is elsewhere on the node would not be the one the session runs at home;
- its own environment holds the credentials a branch's commands are given by name, whose values never cross to a node
  (:func:`~hyperloom.sandbox.launch_line.held_on_node`): whoever started the node's container gave them there;
- its clock is within :data:`CLOCK_BOUND_SEC` of this machine's, and the time the question took: an agent's
  deadline is a time of this machine's clock that the node reads against its own, and the watch of an agent's
  heartbeat compares the two. Both bound minutes, so the seconds a slow line adds do not matter.

A node with a problem is left out of the session's account of cards, with the problem said; nothing there is changed.
A branch's own measurements on a node are the agent's and judge nothing, so the rule that keeps a test off part of a
node whose power management is enabled is not asked of another node.
"""

from __future__ import annotations

import json
import os
import secrets
import shlex
import stat
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hyperloom.common.gpu_power_settings import DeclaredPowerSettings
from hyperloom.common.outside_facts import ROCR_VISIBLE_DEVICES_ENV
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom.measure.pins import ImagePinError, ImageSource, pin_session_image
from hyperloom.measure.user_tree import USER_TREE_ENV
from hyperloom.sandbox.node import import_path, node_name
from hyperloom.sandbox.socket import RunSettings, Sandbox, SandboxError
from hyperloom_common.amd_smi import AmdSmiError
from hyperloom_common.gpu_card import GpuCard, read_cards

__all__ = [
    "CLOCK_BOUND_SEC",
    "OTHER_NAME",
    "PROVE_SECONDS",
    "NodeRequest",
    "facts",
    "main",
    "needs",
    "private_to",
    "problems",
    "prove_node",
]

#: How long a node has to answer.
PROVE_SECONDS = 180.0
#: How far a node's clock may be from this machine's. The proof cannot tell a difference from the wait before the
#: node stamps its clock or after it, so it never accuses a node wrongly and may pass one that is off by this and
#: the time its question took.
CLOCK_BOUND_SEC = 30.0
#: How the problem of a node opens that answers to another name than it was given under.
OTHER_NAME = "it answers to the name"
_ENCODING = "utf-8"
#: The bits of a directory's mode that give its group or everyone else anything.
_OTHERS = stat.S_IRWXG | stat.S_IRWXO


@dataclass(frozen=True)
class NodeRequest:
    """What a node is asked to show: ``node`` is the name it was given under, ``cards`` the cards it was given with,
    ``framework`` the session's, ``directory`` the session's directory, ``probe`` a file below it the session wrote
    for this check, ``declared`` the hardware settings the session declares and ``kind`` the card its tests run on,
    ``None`` when none was read. ``reads`` are the paths outside that
    directory a branch reads on the node as the session reads them at home, each after what it is, ``runs`` the
    programs a branch's commands run by name, at the paths this machine finds them, each after what it is, and
    ``credentials`` the names of the credentials a branch's commands are given by name; a name, never a value."""

    node: str
    cards: tuple[int, ...]
    framework: str
    directory: str
    probe: str
    declared: DeclaredHardware = DeclaredHardware()
    kind: GpuCard | None = None
    reads: tuple[tuple[str, str], ...] = ()
    credentials: tuple[str, ...] = ()
    runs: tuple[tuple[str, str], ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> NodeRequest:
        document = json.loads(text)
        declared = document.pop("declared")
        hardware = DeclaredHardware(**{**declared, "power": DeclaredPowerSettings(**declared["power"])})
        kind = document.pop("kind")
        reads = tuple((what, path) for what, path in document.get("reads", ()))
        runs = tuple((what, path) for what, path in document.get("runs", ()))
        told = {"cards": tuple(document["cards"]), "declared": hardware, "reads": reads, "runs": runs}
        told["kind"] = None if kind is None else GpuCard(**kind)
        return cls(**{**document, **told, "credentials": tuple(document.get("credentials", ()))})


def facts(request: NodeRequest) -> dict[str, Any]:
    """What this machine reads of itself for ``request``; nothing is changed. Each reading that fails says why in the
    place of its value, so one that cannot be made does not hide the others."""

    began = time.time()
    return {
        "node": node_name(),
        "uid": os.getuid(),
        "image": _image(request.framework),
        "directory": _directory(Path(request.directory)),
        "probe": _probe(Path(request.probe)),
        "cards": _holders(request.cards),
        "kinds": _kinds(request.cards),
        "settings": _settings(request),
        "reads": {path: _unread(Path(path)) for _, path in request.reads},
        "runs": {path: _unrun(Path(path)) for _, path in request.runs},
        "unset": [name for name in request.credentials if not os.environ.get(name)],
        "clock": [began, time.time()],
    }


def _mode(path: Path) -> int:
    """The mode of what is at ``path``, 0 when nothing is. Raises the ``OSError`` of a place this account cannot look
    at, such as one below a directory it may not enter."""

    try:
        return path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return 0


def _unread(path: Path) -> str:
    """Why this account cannot read ``path`` here; empty when it can."""

    try:
        mode = _mode(path)
    except OSError as error:
        return f"cannot be looked at there ({error.strerror})"
    if not mode:
        return "is not there"
    wanted = os.R_OK | os.X_OK if stat.S_ISDIR(mode) else os.R_OK
    return "" if os.access(path, wanted) else "cannot be read by this account there"


def _unrun(path: Path) -> str:
    """Why this account cannot run the program at ``path`` here; empty when it can."""

    try:
        mode = _mode(path)
    except OSError as error:
        return f"cannot be looked at there ({error.strerror})"
    if not stat.S_ISREG(mode):
        return "is not there"
    return "" if os.access(path, os.X_OK) else "cannot be run by this account there"


def _image(framework: str) -> dict[str, str]:
    try:
        image = pin_session_image(framework, dict(os.environ)).image
        return {"digest": image.digest, "source": image.source.value}
    except ImagePinError as error:
        return {"unread": str(error)}


def private_to(directory: Path, uid: int) -> bool:
    """Whether no account but ``uid`` can reach ``directory``: it, or a directory above it, is ``uid``'s and gives its
    group and everyone else nothing. Then whatever lies below is that account's alone, whatever its own mode says.
    A directory that cannot be read is not private."""

    try:
        resolved = directory.resolve(strict=True)
        for place in (resolved, *resolved.parents):
            found = place.stat()
            if found.st_uid == uid and not found.st_mode & _OTHERS:
                return True
    except OSError:
        return False
    return False


def _directory(directory: Path) -> dict[str, Any]:
    try:
        mode = _mode(directory)
    except OSError as error:
        return {"unread": str(error.strerror)}
    if not stat.S_ISDIR(mode):
        return {"unread": "no directory"}
    return {"private": private_to(directory, os.getuid())}


def _probe(probe: Path) -> dict[str, str]:
    try:
        return {"text": probe.read_text(encoding=_ENCODING)}
    except OSError as error:
        return {"unread": str(error)}


def _holders(cards: Sequence[int]) -> dict[str, Any]:
    """Who holds ``cards``, read as the card pool reads them: a process that just ended is no holder, though the driver
    lists its memory for some seconds more, and a node is asked only once."""

    from hyperloom.sandbox.card_occupancy import read_settled_holders

    reading = read_settled_holders(cards)
    if reading.unavailable is not None:
        return {"unread": reading.unavailable}
    return {"holders": [{"card": h.card, "pid": h.pid, "command": h.command} for h in reading.holders]}


def _kinds(cards: Sequence[int]) -> dict[str, Any]:
    try:
        machine = read_cards()
    except AmdSmiError as error:
        return {"unread": str(error)}
    absent = [card for card in cards if card >= len(machine)]
    if absent:
        return {"unread": f"the machine has {len(machine)} and no card {absent[0]}"}
    return {"cards": {str(card): asdict(machine[card]) for card in cards}}


def _settings(request: NodeRequest) -> dict[str, Any]:
    from hyperloom.measure.runner.hardware import check_settings

    mask = {ROCR_VISIBLE_DEVICES_ENV: ",".join(map(str, request.cards))}
    return {"problems": list(check_settings(request.declared, mask).problems)}


def problems(request: NodeRequest, answer: Mapping[str, Any], *, uid: int, image_digest: str, probe: str) -> list[str]:
    """Where ``answer``, a node's :func:`facts`, is not what a session needs of the node: the session runs as ``uid`` on
    the image ``image_digest`` and wrote ``probe`` into the request's file. Empty when a branch may be placed there."""

    found: list[str] = []
    if answer["node"] != request.node:
        found.append(f"{OTHER_NAME} {answer['node']}")
    if answer["uid"] != uid:
        found.append(f"its commands run as account {answer['uid']}, the session as {uid}")
    image = answer["image"]
    if "unread" in image:
        found.append(f"its image cannot be told: {image['unread']}")
    elif image["digest"] != image_digest:
        stack = image.get("source") == ImageSource.STACK.value
        named = " (its software stack's, since its own environment names no image)" if stack else ""
        found.append(f"its image is {image['digest']}{named}, the session's {image_digest}")
    found.extend(_directory_problems(request, answer, probe))
    cards = answer["cards"]
    if "unread" in cards:
        found.append(f"who holds its cards cannot be read: {cards['unread']}")
    for holder in cards.get("holders", ()):
        said = f" ({holder['command']})" if holder["command"] else ""
        found.append(f"its card {holder['card']} is held by process {holder['pid']}{said}")
    found.extend(f"its cards are not as the session declares: {problem}" for problem in answer["settings"]["problems"])
    return found


def _kind_problems(kind: GpuCard | None, read: Mapping[str, Any]) -> list[str]:
    if kind is None:
        return []
    if "unread" in read:
        return [f"its cards cannot be described: {read['unread']}"]
    there = {card: GpuCard(**facts) for card, facts in read["cards"].items()}
    return [
        f"its card {card} is {other.describe()}, the session's {kind.describe()}"
        for card, other in there.items()
        if not other.same_kind(kind)
    ]


def _directory_problems(request: NodeRequest, answer: Mapping[str, Any], probe: str) -> list[str]:
    directory, read = answer["directory"], answer["probe"]
    if "unread" in directory:
        return [f"it does not see the session's directory {request.directory}: {directory['unread']}"]
    found = []
    if read.get("text") != probe:
        found.append(
            f"{request.directory} is another directory there: {read.get('unread', 'the file the session wrote reads otherwise')}"
        )
    if not directory["private"]:
        found.append(
            f"another account can reach {request.directory}, from which the node executes what the session writes"
        )
    return found


def needs(request: NodeRequest, answer: Mapping[str, Any], asked: float, answered: float) -> list[str]:
    """Where ``answer``, a node's :func:`facts`, lacks what a branch runs on, reads, runs, holds and counts time by
    there: cards of the request's ``kind``, a path of its ``reads``, a program of its ``runs``, a credential of its ``credentials``, and a clock
    within :data:`CLOCK_BOUND_SEC` of this
    machine's, which read ``asked`` before the node was asked and ``answered`` once it had; the node stamps its
    clock as it starts to read and once it has read. Empty when it lacks none."""

    found = _kind_problems(request.kind, answer["kinds"])
    for what, path in request.reads:
        why = answer["reads"].get(path, "was not looked for there")
        if why:
            found.append(f"{what}, {path}, {why}: a branch reads it as the session does at home")
    for what, path in request.runs:
        why = answer["runs"].get(path, "was not looked for there")
        if why:
            found.append(f"{what}, {path}, {why}: a branch's commands run it by this machine's PATH")
    found.extend(
        f"its environment does not hold {name}: its value is not sent to a node, so whoever starts the node's"
        " container gives it"
        for name in answer["unset"]
    )
    began, read = map(float, answer["clock"])
    off = max(asked - began, read - answered)
    if off > CLOCK_BOUND_SEC:
        found.append(
            f"its clock is {off:.0f} s from this machine's, more than the {CLOCK_BOUND_SEC:g} s an agent's deadline"
            " and the watch of its heartbeat allow"
        )
    return found


def _user_tree() -> dict[str, str]:
    """The session's snapshot of the operator's tree, which lies in the session's directory and is part of what
    identifies the software stack of a session that serves one; empty for any other session."""

    tree = os.environ.get(USER_TREE_ENV, "")
    return {USER_TREE_ENV: tree} if tree else {}


def prove_node(sandbox: Sandbox, request: NodeRequest, image_digest: str) -> list[str]:
    """Ask the node behind ``sandbox`` for its :func:`facts` and hold them to this session's (:func:`problems`): the
    session runs on the image ``image_digest`` and as this process's account. Writes the request's probe file first;
    its directory must exist. Empty when a branch may be placed on the node. Blocks."""

    probe = secrets.token_hex(16)
    Path(request.probe).write_text(probe, encoding=_ENCODING)
    command = f"{shlex.quote(sys.executable)} -m hyperloom.toolbox.node_check {shlex.quote(request.to_json())}"
    asked = time.time()
    try:
        settings = RunSettings(envs={**import_path(), **_user_tree()}, timeout_sec=PROVE_SECONDS)
        done = sandbox.run(command, settings=settings)
    except SandboxError as error:
        return [f"it was not reached: {error}"]
    answered = time.time()
    if done.exit_code != 0:
        said = done.stderr.strip().splitlines()[-1:] or ["nothing"]
        return [f"the check did not run there with {sys.executable} (exit {done.exit_code}): {said[0][:300]}"]
    try:
        answer = json.loads(done.stdout)
        found = problems(request, answer, uid=os.getuid(), image_digest=image_digest, probe=probe)
    except (ValueError, KeyError, TypeError) as error:
        return [f"its answer cannot be read: {error!r}"]
    try:
        return found + needs(request, answer, asked, answered)
    except (ValueError, KeyError, TypeError) as error:
        # An image that differs carries another module: what it did answer names the cause, and is said first.
        return [*found, f"its answer does not say what a branch reads and holds there: {error!r}"]


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m hyperloom.toolbox.node_check REQUEST``: print this machine's :func:`facts` for the request, in JSON."""

    arguments = sys.argv[1:] if argv is None else list(argv)
    if len(arguments) != 1:
        print("usage: python -m hyperloom.toolbox.node_check REQUEST", file=sys.stderr)
        return 2
    print(json.dumps(facts(NodeRequest.from_json(arguments[0])), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
