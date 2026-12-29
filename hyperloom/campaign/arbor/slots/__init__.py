# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The worker slots: where a standalone master's workers run, the session
and config each dealt order gets, and the trees that cross between the master's workspace and a slot's.

**A slot** is a share of the node: its own container (the workspace is the container's installed tree, so two workers
never share one), its cards (``tp`` each) and its port. The launcher starts the containers from the campaign's image,
each with its workspace git-inited, as it starts the master's. The config's ``workers`` block says where they are:

- ``count``: how many (default: as many as the cards allow, ``len(gpu_ids) // tp``);
- ``gpu_ids``: the cards the slots share out, ``tp`` each (default 0-7);
- ``container``: each slot's container, with ``{container}`` and ``{k}`` filled (default ``{container}-w{k}``);
- ``port_step``: slot k serves on the config's port plus k times this (default 10);
- ``slots``: each slot in full instead (``docker_container``, ``gpu_ids``, ``port``, and ``workspace_root`` when it
  differs from the campaign's);
- ``size``: the directions dealt in one order (default 2);
- ``reserve_minutes``: the run's time kept for the integration: no order is dealt with less left, and a dealt order's
  budget ends that much before the run's (default: one A/B for each slot). Once the run's workers have measured an
  iteration, no order is dealt with less than the reserve and one such iteration left (``round_floor``);
- ``ab_rounds``: the measured pairs of each integration A/B (default ``arbor.ab``'s, 3).

**An order's worker** runs in a session of its own, ``<master session>/workers/<order id>/session``, from a config
written beside it: the campaign's, with the slot's container, cards and port, that session, a dossier of its own there,
and the base's server flags and env. Its workspace starts at the round's base: reset to its first commit (the image),
then the base applied as one commit (``arbor base: ...``), before the worker's own init and baseline.

**The base** leaves the master's workspace as ``landed.patch`` does (the served files, from the first commit to HEAD),
with its ``arbor/config.json``. **An addition** comes back from a slot's workspace as the diff from that base commit to
its HEAD, with its config at both.

**Editable packages other than the workspace** (the config's ``editable_packages``, each a git tree of its own,
arbor/execute/trees.py) cross the same two ways for a launcher that deals (``arbor slots``, since arbor.host 2.82):
the base carries each package's kept tree (a tar of its tracked files and their listing, named by the tree's
hash, since 2.83), ``prepare`` lays it on the slot's own tree, and an addition carries each package's diff from
there to the head the worker last kept. A tree's hash says its content, so it is the same in every container; a
baseline commit is the container's own (in one a session was restored into it holds the restored KEEPs), which is
why nothing here compares baselines. A reader
matches a package by its ``name``; its ``path`` is where that container holds it. ``prepare`` builds nothing: where
a package's libraries could be stale it removes them, for the worker's server to build from the base's sources, and
it refuses a package that only an explicit ``rebuild`` command builds. The one process's dealer
(arbor/launcher/dealer.py) carries the workspace alone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from arbor import component
from arbor.execute import workspace as ws

# The library names the module bound that the entry's top level does not read, bound as before:
# every name the module had, it still has, and a test reaches a library through it. (`main` reads
# `sys` through an import of its own.)
import fnmatch as fnmatch
import re as re
import sys as sys

# Every name of every part, given back by an import: `arbor.slots.<name>` is the part's own object.
from arbor.slots.layout import (
    _KEY_CONFIG as _KEY_CONFIG,
    _MINUTE_S as _MINUTE_S,
    _UTF8 as _UTF8,
    _REV_PARSE as _REV_PARSE,
    _GIT_ADD as _GIT_ADD,
    _GIT_COMMIT as _GIT_COMMIT,
    _KEY_EDITABLE_PACKAGES as _KEY_EDITABLE_PACKAGES,
    _GIT as _GIT,
    _REPLACE as _REPLACE,
    _GIT_RESET as _GIT_RESET,
    _HARD as _HARD,
    _BINARY as _BINARY,
    _VERB_BASE as _VERB_BASE,
    _BASE_DIR as _BASE_DIR,
    _VERB_PREPARE as _VERB_PREPARE,
    _VERB_ADDITION as _VERB_ADDITION,
    _HEAD as _HEAD,
    _BASE_FILE as _BASE_FILE,
    _KEY_DEADLINE as _KEY_DEADLINE,
    _KEY_SLOT as _KEY_SLOT,
    _KEY_ORDER as _KEY_ORDER,
    _KEY_ROUND as _KEY_ROUND,
    _TMP_SUFFIX as _TMP_SUFFIX,
    _SESSION_DIR as _SESSION_DIR,
    KEY as KEY,
    SESSION_MOUNT as SESSION_MOUNT,
    BASE_PREFIX as BASE_PREFIX,
    PACKAGES as PACKAGES,
    DEFAULTS as DEFAULTS,
    STATED as STATED,
    DEFAULT as DEFAULT,
    MEASURED as MEASURED,
    Slot as Slot,
    Refused as Refused,
    _read as _read,
)
from arbor.slots.pool import (
    block as block,
    enabled as enabled,
    size as size,
    reserve_says as reserve_says,
    worker_rows as worker_rows,
    worker_iteration as worker_iteration,
    floor_says as floor_says,
    _named_slots as _named_slots,
    _counted_slots as _counted_slots,
    _slot_faults as _slot_faults,
    plan as plan,
    order_dir as order_dir,
    worker_config as worker_config,
    write_config as write_config,
)
from arbor.slots.packages import (
    export_base as export_base,
    PINNED as PINNED,
    SOURCES as SOURCES,
    pinned as pinned,
    sources as sources,
    tracked as tracked,
    slot_path as slot_path,
    _file_name as _file_name,
    _tree as _tree,
    _image_of as _image_of,
    _listing as _listing,
    _list_tree as _list_tree,
    SUBMODULES as SUBMODULES,
    KEPT_TREES as KEPT_TREES,
    _recorded_submodules as _recorded_submodules,
    base_packages as base_packages,
    _DIFF_HEAD as _DIFF_HEAD,
    _patch_files as _patch_files,
    _compiled as _compiled,
    _slot_root as _slot_root,
    LIBRARIES_FILE as LIBRARIES_FILE,
    _Check as _Check,
    _package_in_slot as _package_in_slot,
    _base_changes as _base_changes,
    _libraries as _libraries,
    check_packages as check_packages,
    _LAY as _LAY,
    _held_as_recorded as _held_as_recorded,
    apply_packages as apply_packages,
    package_additions as package_additions,
    _apply as _apply,
)
from arbor.slots.workspace import (
    prepare as prepare,
    workspace_kept as workspace_kept,
    addition as addition,
    stop as stop,
    stop_master as stop_master,
    stop_server as stop_server,
)


_VERB_CARRY = "carry"
#: What a refusal names when it is about the dealt order's id (``--order-id``).
_KEY_ORDER_ID = "order-id"


def reserve(config: dict, campaign=None) -> dict:
    """The integration's reserve, the time a master keeps before the campaign's end to measure what its workers
    kept: ``reserve_s``, where it is from (``reserve_from``: ``config`` or ``default``), and the time of one A/B
    it is made of (``ab_s``, and ``ab_from``: ``stated``, ``declared`` or ``default``, as ``rounds.ab_from``).

    ``workers.reserve_minutes`` when the config states it. Else one A/B for each slot (``rounds.ab_minutes``):
    every slot can bring an addition, and each addition costs the master one A/B. ``campaign``: the loaded
    campaign, whose pack may state or declare the A/B's time; without it the config alone is read."""
    from types import SimpleNamespace

    from arbor.launcher import rounds

    who = campaign if campaign is not None else SimpleNamespace(config=config or {}, pack=None)
    ab_s = 60.0 * rounds.ab_minutes(who)
    out = {"ab_s": ab_s, "ab_from": rounds.ab_from(who)}
    value = block(config).get("reserve_minutes")
    if value is not None:
        return {"reserve_s": 60.0 * float(value), "reserve_from": STATED, **out}
    try:
        count = len(plan(config))
    except (ValueError, TypeError):
        count = 1  # a block that does not plan is refused where it is planned
    return {"reserve_s": count * ab_s, "reserve_from": DEFAULT, **out}


def reserve_s(config: dict, campaign=None) -> float:
    return reserve(config, campaign)["reserve_s"]


def round_floor(config: dict, campaign=None, session_dir=None, kept: dict | None = None) -> dict:
    """The least time left with which a round starts, and with which an order is dealt in one: the reserve as
    ``reserve`` gives it, with ``iteration_s`` and ``iteration_from`` (``worker_iteration``) and ``floor_s``.

    The floor is the reserve, and one worker iteration when the workers of this session have measured theirs. A
    worker's session is new, so its first iteration starts whatever is left of its time and is cut by nothing:
    dealt with the reserve alone left, it runs into the reserve, or ends at once with its directions handed back
    for lack of time. With none measured the iteration is a guess of an hour, and a guess holds no round back: the
    floor is then the reserve alone, as it was. ``kept``: the reserve, when the caller has it."""
    kept = kept if kept is not None else reserve(config, campaign)
    est, where = worker_iteration(session_dir)
    return {
        **kept,
        "iteration_s": round(est, 1),
        "iteration_from": where,
        "floor_s": round(kept["reserve_s"] + (est if where == MEASURED else 0.0), 1),
    }


# ── the command a launcher asks ───────────────────────────────────────────────
#
# ``python3 -m arbor slots <verb> --config C``: what a launcher that deals needs of the slots, without reading the
# ``workers`` block's rules itself. Each verb prints one JSON object. A request it cannot carry out prints
# ``{"error": ..., "key": ...}`` (``key``: the config key or the flag at fault) and exits 2.

VERBS = ("plan", _VERB_BASE, _VERB_PREPARE, _VERB_ADDITION, _VERB_CARRY)
#: Each verb's answer, by its schema's name (``interface.ROLE_SCHEMAS``), and the id it carries as ``schema``: a
#: launcher may run against an Arbor older or newer than itself, and an answer with no name gives it nothing to check.
ANSWERS = {
    "plan": "slots_plan",
    "base": "slots_base",
    "prepare": "slots_prepared",
    "addition": "slots_addition",
    "carry": "slots_carried",
}
SCHEMAS = {
    "plan": "arbor.slots_plan/3",
    "base": "arbor.slots_base/3",
    "prepare": "arbor.slots_prepared/3",
    "addition": "arbor.slots_addition/3",
    "carry": "arbor.slots_carried/3",
}
#: What a worker kept, as a record the master reads (``<session>/workers/<order id>/addition.json``): its schema's
#: name and id, and the file's and its patch's names. A record between the launcher's step and the master, so its
#: paths are relative to the session; the answer that names it is the command's, with absolute paths.
ADDITION, ADDITION_SCHEMA = "addition", "arbor.addition/3"
ADDITION_FILE, ADDITION_PATCH = "addition.json", "addition.patch"
#: A ledger record laid into a dealt order's session from an earlier order's (``arbor slots carry``): the field
#: that says where it came from (the earlier order's id, its session below the master's, and the record's
#: iteration there), the kinds of record that are carried, and the verb's own record in the order's folder.
CARRIED_FROM = "carried_from"
CARRIED_TYPES = ("FACT", "DEAD_END")
CARRIED_FILE = "carried.json"
EXIT_REFUSED = 2
#: ``<session>/workers/slots/<name>.json``: the order a slot was last prepared for, and what ``prepare`` answered.
SLOT_RECORDS = "slots"
#: A dealt worker runs no kernel lane (``worker_config``); ``plan`` says so in data.
LANE = "off"


@dataclass(frozen=True)
class Place:
    """Where a dealt order runs: the round, as the master's work order numbers it, and the slot's name."""

    round_no: int
    slot_name: str


def _campaign(config_path: str):
    """The config as written, the loaded campaign and its session; refused for a config that does not read or has
    no ``workers`` block."""
    from arbor.cli.iterate import _find_arbor_root
    from arbor.pack.loader import load_campaign

    path = Path(config_path).resolve()
    try:
        raw = json.loads(path.read_text(encoding=_UTF8))
        if not isinstance(raw, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as exc:
        raise Refused(f"{path}: {exc}", _KEY_CONFIG) from None
    if not enabled(raw):
        raise Refused(
            f"the config has no `{KEY}` block: it says where the workers' slots are (their containers, "
            f"cards and ports), and without it nothing is dealt",
            KEY,
        )
    try:
        campaign = load_campaign(str(path), str(_find_arbor_root(path)))
    except Exception as exc:  # noqa: BLE001 - whatever the loader refuses is the config's fault, said as one line
        raise Refused(f"{path}: {exc}", _KEY_CONFIG) from None
    return raw, campaign, Path(campaign.session_root).absolute()


def _pool(raw: dict) -> list[Slot]:
    try:
        return plan(raw)
    except (ValueError, TypeError) as exc:
        raise Refused(str(exc), KEY) from None


def _slot_doc(slot: Slot) -> dict:
    return {
        "name": slot.name,
        "container": slot.container,
        "workspace": slot.workspace,
        "gpu_ids": list(slot.gpu_ids),
        "port": slot.port,
    }


def answer_plan(config_path: str) -> dict:
    """``plan``: the campaign's slots, the order size and the integration's reserve. Reads only."""
    raw, campaign, _session = _campaign(config_path)
    return {
        "schema": SCHEMAS["plan"],
        "slots": [_slot_doc(s) for s in _pool(raw)],
        "size": size(raw),
        **reserve(raw, campaign),
        "kernel_lane": LANE,
    }


def answer_base(config_path: str, round_no: int) -> dict:
    """``base``: the master's tree exported for a round's workers, under the session: the workspace, and each
    editable package the master tracks (``packages``, :func:`base_packages`; an empty list when it tracks none).
    It also says where each pinned source of the config stands in the master's container (``sources``,
    :func:`sources`; an empty list when the config names none): the commit an addition of this round is held to.
    Given again for a round that has its base it answers with the recorded one and writes nothing; refused when
    the master's tree has moved since, because workers prepared from the first base must not find a second."""
    from arbor.launcher import integrate

    raw, _campaign_, session = _campaign(config_path)
    out = integrate.where(session, round_no) / _BASE_DIR
    head = ws.git(raw.get("docker_container", ""), raw.get("workspace_root", ""), _REV_PARSE, _HEAD)
    doc = _read(out / _BASE_FILE)
    if doc is None:
        try:
            doc = export_base(raw, out, session)
        except ValueError as exc:  # the config's pinned sources are not ones to read
            raise Refused(str(exc), PINNED) from None
    elif doc.get("commit") != head:
        raise Refused(
            f"round {round_no}'s base was exported at {str(doc.get('commit'))[:10]} and the master's "
            f"workspace is at {head[:10]} now: workers prepared from the first base must not find a "
            f"second, so nothing was exported ({out / _BASE_FILE})",
            _KEY_ROUND,
        )
    return {
        "schema": SCHEMAS["base"],
        "round": round_no,
        "commit": doc["commit"],
        "patch": doc["patch"],
        "dir": str(out),
        PACKAGES: doc.get(PACKAGES) or [],
        SOURCES: doc.get(SOURCES) or [],
    }


def _deadline(given: str | None) -> str:
    """``--deadline`` as it goes into the worker's block: ``none``, or the time as given once it reads as one.
    Refused when it is not given: silence must not start a worker that never ends."""
    if given is None:
        raise Refused(
            "--deadline is required: the worker's deadline as ISO 8601 with a timezone (the campaign's, "
            "or the job's hand-off time, less the integration's reserve), or `none` for a worker that "
            "its order alone bounds",
            _KEY_DEADLINE,
        )
    text = str(given).strip()
    if text.lower() == component.NO_DEADLINE:
        return component.NO_DEADLINE
    try:
        component.parse_deadline(text)
    except (ValueError, TypeError) as exc:
        raise Refused(f"--deadline {given!r}: {exc}", _KEY_DEADLINE) from None
    return text


def _slot_named(raw: dict, slot_name: str) -> Slot:
    """The config's slot of that name; refused where the config has none."""
    pool = _pool(raw)
    slot = next((s for s in pool if s.name == slot_name), None)
    if slot is None:
        raise Refused(f"no slot {slot_name!r}: the config's are {', '.join(s.name for s in pool)}", _KEY_SLOT)
    return slot


def _dealt_order(order_path: str) -> dict:
    """The dealt work order in the file at ``order_path``; refused where the file is not one."""
    from arbor import roles

    order = _read(Path(order_path))
    if not order or order.get("schema") != roles.ORDER_SCHEMA or not order.get("id"):
        raise Refused(f"{order_path}: not a work order ({roles.ORDER_SCHEMA}) with an id", _KEY_ORDER)
    return order


def _round_base(session: Path, round_no: int) -> dict:
    """The round's base, as ``arbor slots base`` exported it; refused where the round has none."""
    from arbor.launcher import integrate

    base = _read(integrate.where(session, round_no) / _BASE_DIR / _BASE_FILE)
    if base is None:
        raise Refused(
            f"round {round_no} has no base: `python3 -m arbor slots base --config C --round {round_no}` "
            f"exports it first",
            _KEY_ROUND,
        )
    return base


def _asked_again(slot: Slot, last: dict, dealt: tuple) -> bool:
    """Whether ``last``, the slot's record of its last order, is of ``dealt`` (the order's id and the round) with no
    worker run yet: a prepare given again, which answers as it did. Refused while the slot's last worker is alive,
    and for an order that already ran in the slot."""
    theirs = Path(str(last.get("session") or ""))
    _not_alive(slot, last, "the slot's workspace is not reset under it")
    if (last.get("order"), last.get("round")) != dealt:
        return False
    if (theirs / "session.json").exists():
        raise Refused(
            f"order {dealt[0]} already ran in slot {slot.name} ({theirs}): the slot's "
            f"workspace holds what it kept, and a reset would lose it",
            _KEY_ORDER,
        )
    return True


def _untaken(slot: Slot, last: dict, config_path: str) -> Refused:
    """The refusal of a reset of a slot whose last order's addition nobody took."""
    return Refused(
        f"slot {slot.name}'s last order ({last.get('order')}, round {last.get('round')}) has an "
        f"addition nobody took: a reset now would lose whatever its worker kept. Take it first: "
        f"`python3 -m arbor slots addition --config {config_path} --round {last.get('round')} "
        f"--slot {slot.name} --order-id {last.get('order')}` (it answers null when the worker "
        f"kept nothing, and that counts as taken); or say that its work is to be dropped: "
        f"`--drop-last`",
        _KEY_SLOT,
    )


def _laid(raw: dict, slot: Slot, base: dict, session: Path, label: str) -> tuple[str, list[dict]]:
    """The slot made ready on ``base``: its packages checked (nothing is reset where one is refused), its workspace
    reset with the base applied, then each package's change applied. The commit the workspace starts at, and the
    packages as prepared. Refused where a tree could not be read, and where the base does not apply."""
    try:
        todo = check_packages(raw, slot, base, session / KEY / SLOT_RECORDS / LIBRARIES_FILE.format(name=slot.name))
    except RuntimeError as exc:  # a tree that could not be read: nothing was reset
        raise Refused(
            f"slot {slot.name}'s editable packages could not be read: {exc}", _KEY_EDITABLE_PACKAGES
        ) from None
    try:
        return prepare(slot, base, label), apply_packages(slot, todo, label)
    except RuntimeError as exc:
        raise Refused(str(exc), _KEY_ROUND) from None


def _write_worker_config(raw: dict, slot: Slot, where: Path, base: dict, ends: str) -> Path:
    """The worker's config, written in the order's folder: the campaign's on the slot with the base's flags, and the
    host's block with ``ends`` as its deadline. Its path."""
    doc = worker_config(raw, slot, where, base.get("config") or {})
    block = {k: v for k, v in component.block(raw).items() if k not in ("seconds", "handoff", "deadline")}
    doc["component"] = {**block, "deadline": ends}
    return write_config(where, doc)


def _write_order(order: dict, slot: Slot, where: Path, at: str, ends: str) -> Path:
    """The dealt order, written in its folder with its ``slot`` (and ``at``, the commit the workspace starts at) and
    the worker's deadline among its limits. Its path."""
    from arbor import roles

    limits = {
        **(order.get("limits") or {}),
        "time_budget_minutes": None,
        "deadline": None if ends == component.NO_DEADLINE else ends,
    }
    order.update(limits=limits, slot={**_slot_doc(slot), "base": at})
    order["slot"].pop("workspace")
    path = where / roles.ORDER_FILE
    path.write_text(json.dumps(order, indent=2) + "\n", encoding=_UTF8)
    return path


def _record_prepared(record: Path, answer: dict, packages: list[dict]) -> None:
    """The slot's record of the order it was prepared for: the answer, and the packages as prepared."""
    record.parent.mkdir(parents=True, exist_ok=True)
    tmp = record.with_suffix(_TMP_SUFFIX)
    tmp.write_text(
        json.dumps(
            {
                "slot": answer["slot"],
                "round": answer["round"],
                "order": answer["order"],
                "session": answer["session"],
                "answer": answer,
                PACKAGES: packages,
            },
            indent=1,
        )
        + "\n",
        encoding=_UTF8,
    )
    tmp.replace(record)


def answer_prepare(config_path: str, place: Place, order_path: str, deadline: str, drop_last: bool = False) -> dict:
    """``prepare``: a slot made ready for a dealt order.

    It resets the slot's workspace: back to its first commit (the image), untracked files removed, the round's
    base applied and committed. It writes ``<session>/workers/<order id>/config.json`` (the campaign's config on
    the slot, a session and a dossier of its own, the base's flags, no kernel lane, and the host's block with
    ``deadline`` as its own) and ``work_order.json`` there (the order with its ``slot``).

    Refused, with nothing reset: a slot whose last worker is alive; an order that already ran in the slot; and a
    slot whose last order's addition nobody took (``arbor slots addition``), since the reset would lose what that
    worker kept. ``drop_last`` says the last order's work is to be dropped, so that losing it is a decision. Given
    again for the same round, slot and order before any worker ran, it answers as it did and resets nothing.

    Each editable package of the round's base is made ready in the slot's own tree the same way
    (:func:`check_packages`, then :func:`apply_packages`): back at its first commit, the base's change applied and
    committed. Refused, with nothing reset: a package the slot does not hold, one whose tree there is not the
    master's, and one with a ``rebuild`` command whose libraries could be stale. It builds nothing."""
    raw, _campaign_, session = _campaign(config_path)
    if not component.is_component(raw):
        raise Refused(
            "`arbor slots prepare` writes a worker's config for a host's run (`mode: component`), with "
            "the host's block and a deadline of the worker's own. In one process, "
            "`arbor run --split workers` deals",
            "mode",
        )
    ends = _deadline(deadline)
    slot = _slot_named(raw, place.slot_name)
    order = _dealt_order(order_path)
    base = _round_base(session, place.round_no)
    where = order_dir(session, order["id"])
    record = session / KEY / SLOT_RECORDS / f"{slot.name}.json"
    last = _read(record)
    if last:
        if _asked_again(slot, last, (order["id"], place.round_no)):
            return last["answer"]
        if not last.get("taken") and not drop_last:
            raise _untaken(slot, last, config_path)
    label = f"round {place.round_no}, order {order['id']}, master {str(base.get('commit'))[:10]}"
    at, packages = _laid(raw, slot, base, session, label)
    config = _write_worker_config(raw, slot, where, base, ends)
    path = _write_order(order, slot, where, at, ends)
    answer = {
        "schema": SCHEMAS["prepare"],
        "round": place.round_no,
        "slot": slot.name,
        "order": order["id"],
        "config": str(config),
        "order_file": str(path),
        "session": str(where / _SESSION_DIR),
        "log": str(where / "worker.log"),
        "base": at,
        "deadline": ends,
    }
    _record_prepared(record, answer, packages)
    return answer


def _not_alive(slot: Slot, last: dict, why: str) -> None:
    """Refuse while the slot's last worker is alive, by its heartbeat, saying how long to wait: a worker that was
    killed outright leaves a fresh heartbeat for a while."""
    from arbor import host

    theirs = Path(str(last.get("session") or ""))
    beat = host.heartbeat(theirs)
    if beat and beat.get("alive"):
        gone = 2 * host.HEARTBEAT_S
        raise Refused(
            f"a worker is alive in slot {slot.name} (order {last.get('order')}, its session "
            f"{theirs}): {why}. Its heartbeat was written "
            f"{beat.get('age_s') or 0:.0f} s ago; a worker counts as gone when its heartbeat is "
            f"older than {gone} s or says that it has exited, so one that was killed outright reads "
            f"as alive until then: ask again in {max(0.0, gone - (beat.get('age_s') or 0)):.0f} s",
            _KEY_SLOT,
        )


def _prepared_for(slot: Slot, last: dict | None, dealt: tuple) -> dict:
    """``last``, the slot's record of its last order, where it is of ``dealt`` (the order's id and the round);
    refused where the slot was last prepared for another order, or for none."""
    order_id, round_no = dealt
    if not last or (last.get("order"), last.get("round")) != (order_id, round_no):
        was = f"order {last.get('order')} of round {last.get('round')}" if last else "nothing"
        raise Refused(
            f"slot {slot.name} was last prepared for {was}, not for order {order_id} of round "
            f"{round_no}: its workspace holds another order's work, or none",
            _KEY_ORDER_ID,
        )
    return last


def _package_keeps(slot: Slot, last: dict, where: Path, order_id: str) -> list[dict]:
    """What the order's worker kept in each editable package (``package_additions``); refused where a tree could not
    be read."""
    try:
        return package_additions(slot, last.get(PACKAGES) or [], where, where / _SESSION_DIR)
    except RuntimeError as exc:
        raise Refused(
            f"what order {order_id}'s worker kept in an editable package could not be read: {exc}",
            _KEY_EDITABLE_PACKAGES,
        ) from None


def _pinned_read(raw: dict, slot: Slot) -> list[dict]:
    """Where each pinned source of the config stands in the slot's container (``sources``); refused where the
    config's are not ones to read."""
    try:
        return sources(raw, slot.container)
    except ValueError as exc:  # the config's pinned sources are not ones to read
        raise Refused(str(exc), PINNED) from None


def _addition_doc(answer: dict, added: dict, packages: list[dict], session: Path, read: list[dict]) -> dict:
    """The addition's record: what the worker kept (``added``, ``packages``), each patch by its path below the
    session, and where the pinned sources stood (``read``)."""
    return {
        "schema": ADDITION_SCHEMA,
        "order": answer["order"],
        "round": answer["round"],
        "slot": answer["slot"],
        "base": added["base"],
        "head": added["head"],
        "patch": Path(added["patch"]).relative_to(session).as_posix() if added["patch"] else None,
        "base_config": added["base_config"],
        "config": added["config"],
        PACKAGES: [{**p, "patch": Path(p["patch"]).relative_to(session).as_posix()} for p in packages],
        SOURCES: read,
        **({"left": added["left"]} if added.get("left") else {}),
    }


def answer_addition(config_path: str, place: Place, order_id: str) -> dict:
    """``addition``: what the slot's worker kept for a dealt order, taken for the master.

    It reads the slot's workspace and changes nothing in it. It writes, in the order's folder under the session,
    ``addition.patch`` (the served files' diff from the slot's base to the commit the worker last kept) and
    ``addition.json``, the record the master's integration reads. A worker that kept nothing leaves neither, and
    the answer's ``addition`` is null. Where the workspace was left at another tree than the kept one (a worker
    killed inside an iteration), the answer and the record say so (``left``); the addition is still what it kept.

    What the worker kept in an editable package is taken the same way (``packages``, :func:`package_additions`):
    one ``addition-<name>.patch`` for each package it changed, listed on the record and the answer. The list is
    always written, empty when no package changed. A worker that kept nothing in the workspace and something in
    a package has an addition whose ``patch`` is null.

    The record also says where each pinned source of the config stands in the slot's container (``sources``,
    :func:`sources`): what the worker's candidate read, which is in no patch. The master's integration holds it to
    the round's base.

    Refused: a slot whose last worker is alive; an order that is not the one the slot was last prepared for; a
    round with no base. Given again it writes the same files and answers the same."""
    from arbor.launcher import integrate

    raw, _campaign_, session = _campaign(config_path)
    slot = _slot_named(raw, place.slot_name)
    if _read(integrate.where(session, place.round_no) / _BASE_DIR / _BASE_FILE) is None:
        raise Refused(f"round {place.round_no} has no base: nothing was prepared in it", _KEY_ROUND)
    last = _prepared_for(slot, _read(session / KEY / SLOT_RECORDS / f"{slot.name}.json"), (order_id, place.round_no))
    _not_alive(slot, last, "what it kept is taken once it has ended")
    where = order_dir(session, order_id)
    out, record = where / ADDITION_PATCH, where / ADDITION_FILE
    added = workspace_kept(slot, (last.get("answer") or {}).get("base") or "", raw, out, where / _SESSION_DIR)
    packages = _package_keeps(slot, last, where, order_id) if added else []
    answer = {
        "schema": SCHEMAS["addition"],
        "round": place.round_no,
        "slot": slot.name,
        "order": order_id,
        "addition": None,
        "head": None,
        "left": None,
        PACKAGES: [],
    }
    if added is None or (added["patch"] is None and not packages):
        record.unlink(missing_ok=True)
        _taken(session, slot, last, None)
        return answer
    doc = _addition_doc(answer, added, packages, session, _pinned_read(raw, slot))
    tmp = record.with_suffix(_TMP_SUFFIX)
    tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding=_UTF8)
    tmp.replace(record)
    answer.update(addition=str(record), head=added["head"], left=added.get("left"), packages=packages)
    _taken(session, slot, last, str(record))
    return answer


def _taken(session: Path, slot: Slot, last: dict, where: str | None) -> None:
    """Note in the slot's record that its last order's addition was taken (also when the worker kept nothing):
    ``prepare`` resets the slot for another order only after it, or when told to drop the work."""
    path = session / KEY / SLOT_RECORDS / f"{slot.name}.json"
    tmp = path.with_suffix(_TMP_SUFFIX)
    tmp.write_text(json.dumps({**last, "taken": {"addition": where}}, indent=1) + "\n", encoding=_UTF8)
    tmp.replace(path)


def _order_directions(order: dict) -> set:
    """The ids of the directions a work order holds."""
    listed = (order.get("map") or {}).get("directions") or []
    return {d.get("id") for d in listed if isinstance(d, dict) and d.get("id")}


def _earlier_orders(session: Path, order: dict) -> list[tuple[dict, Path]]:
    """The other dealt orders of the session that held one of ``order``'s directions, each with its folder, by
    round and then by id: the orders whose workers knew something of what this one is to work on."""
    from arbor import roles

    mine = _order_directions(order)
    found = []
    for path in sorted((session / KEY).glob(f"*/{roles.ORDER_FILE}")):
        doc = _read(path)
        if doc and doc.get("id") and doc.get("id") != order.get("id") and mine & _order_directions(doc):
            found.append((doc, path.parent))
    return sorted(found, key=lambda pair: (int(pair[0].get("round") or 0), str(pair[0]["id"])))


def _own_records(folder: Path) -> list[tuple]:
    """The valid records an earlier order's own worker wrote into its ledger, oldest first: each as the line's
    object and as the ledger reads it. A record that was itself carried is passed over: the session that wrote
    it gives it. So is a record whose id cannot be a key, a list or a mapping (an agent writes its records by
    hand, and such an id passes the ledger's own reading): an id is what a later record supersedes an earlier
    one by, and the loop's own reading of the session breaks on such a record. An id that is a number is laid:
    the loop reads it and shows it."""
    from collections.abc import Hashable

    from arbor.knowledge import ledger

    path = ledger.ledger_path(folder / _SESSION_DIR)
    if not path.is_file():
        return []
    known = set(ledger.Finding.__dataclass_fields__)
    records = []
    for line in path.read_text(encoding=_UTF8, errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or row.get(CARRIED_FROM):
            continue
        try:
            finding = ledger.Finding(**{k: v for k, v in row.items() if k in known})
        except TypeError:
            continue
        if finding.valid and isinstance(finding.id, Hashable):
            records.append((row, finding))
    return records


def _carried_rows(records: list[tuple], stands: dict, order_id: str, theirs: str) -> list[dict]:
    """The records of an earlier order's ledger as a later order's session takes them: its FACT and DEAD_END
    records whose id still stands as one, each as it was written but for three things. Its ``iteration`` is 0:
    the loop takes an iteration's records by number, and the old number would meet the new session's own. It has
    no ``retracts``: that names a KEEP of the session it came from. And ``carried_from`` says where it came from.

    ``stands`` is the type of the LAST record the earlier orders wrote under each id. A later record under an id
    supersedes the earlier one where it was written, and the types that are not carried do so too: a dead end
    the harness filed again as an UNKNOWN (a REVERT close under the bar leaves the idea open on purpose), or a
    fact its worker later wrote as an assumption, is not laid as if it stood."""
    rows = []
    for row, finding in records:
        if finding.type not in CARRIED_TYPES or stands.get(finding.id) not in CARRIED_TYPES:
            continue
        rows.append(
            {
                **{k: v for k, v in row.items() if k != "retracts"},
                "iteration": 0,
                CARRIED_FROM: {"order": order_id, "session": theirs, "iteration": finding.iteration},
            }
        )
    return rows


def answer_carry(config_path: str, place: Place, order_id: str) -> dict:
    """``carry``: the ledger records earlier workers wrote on a dealt order's directions, laid into the order's
    session before its worker starts.

    A dealt worker runs in a session of its own, so what an earlier round's worker learned of a direction (its
    FACT and DEAD_END records) stays in that worker's session. Where a direction is dealt again, this lays those
    records into the new order's ledger, first in the file, each marked with where it came from
    (``carried_from``): the worker reads them in its first program, and a record it writes under the same id
    supersedes a carried one. A record that an earlier worker or its harness superseded under the same id with
    one of another type (a dead end filed again as open, a fact withdrawn to an assumption) is not laid. It
    changes no workspace and no other session.

    Refused: an order that is not the one the slot was last prepared for, and an order whose worker has started
    (its session is there): records are laid first or not at all. Asked again before the worker starts, it answers
    as it did and writes nothing twice. With no earlier order for the directions it lays nothing and says so
    (``records`` 0)."""
    from arbor import roles
    from arbor.knowledge import ledger

    raw, _campaign_, session = _campaign(config_path)
    slot = _slot_named(raw, place.slot_name)
    _prepared_for(slot, _read(session / KEY / SLOT_RECORDS / f"{slot.name}.json"), (order_id, place.round_no))
    where = order_dir(session, order_id)
    theirs = where / _SESSION_DIR
    if (theirs / "session.json").exists():
        raise Refused(
            f"order {order_id}'s worker has started ({theirs}): an earlier worker's ledger records are "
            f"laid before it starts, or not at all",
            _KEY_ORDER_ID,
        )
    done = _read(where / CARRIED_FILE)
    if done:
        return done
    given, rows = [], []
    earlier = [
        (doc, folder, _own_records(folder))
        for doc, folder in _earlier_orders(session, _read(where / roles.ORDER_FILE) or {"id": order_id})
    ]
    stands = {finding.id: finding.type for _doc, _folder, records in earlier for _row, finding in records}
    for doc, folder, records in earlier:
        took = _carried_rows(records, stands, doc["id"], (folder / _SESSION_DIR).relative_to(session).as_posix())
        if took:
            given.append({"order": doc["id"], "round": doc.get("round"), "records": len(took)})
            rows += took
    path = ledger.ledger_path(theirs)
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, default=str) + "\n" for row in rows), encoding=_UTF8)
    answer = {
        "schema": SCHEMAS["carry"],
        "round": place.round_no,
        "slot": slot.name,
        "order": order_id,
        "records": len(rows),
        "from": given,
        "ledger": str(path) if rows else None,
    }
    tmp = (where / CARRIED_FILE).with_suffix(_TMP_SUFFIX)
    tmp.write_text(json.dumps(answer, indent=1) + "\n", encoding=_UTF8)
    tmp.replace(where / CARRIED_FILE)
    return answer


def action_parser(verb: str):
    """The parser of one verb, as ``python3 -m arbor slots <verb>`` builds it."""
    import argparse

    says = {
        "plan": "the campaign's slots, the order size and the integration's reserve; reads only",
        "base": "export the master's tree for a round's workers, under the session; changes no workspace",
        "prepare": "make a slot ready for a dealt order: RESETS the slot's workspace to its first commit, removes "
        "untracked files, applies the round's base; writes the worker's config and its order",
        "addition": "take what the slot's worker kept for a dealt order: writes its patch and the record the "
        "master's integration reads, under the session; changes no workspace",
        "carry": "lay the ledger records earlier workers wrote on a dealt order's directions into the "
        "order's session, before its worker starts; changes no workspace and no other session",
    }
    ap = argparse.ArgumentParser(prog=f"arbor slots {verb}", description=says[verb])
    ap.add_argument(
        "--config",
        required=True,
        help="the campaign's config (under Arbor's launcher: the one it derives, <session>/launcher/config.json)",
    )
    if verb in (_VERB_BASE, _VERB_PREPARE, _VERB_ADDITION, _VERB_CARRY):
        ap.add_argument("--round", type=int, required=True, help="the round, as the master's work order numbers it")
    if verb in (_VERB_PREPARE, _VERB_ADDITION, _VERB_CARRY):
        ap.add_argument("--slot", required=True, help="the slot's name, as `plan` gives it (w1, w2, ...)")
        # Each of the two takes one of these and refuses the other by name: one flag with two meanings (a file
        # here, an id there) gets a wrong call sooner or later, and the refusal would then point the wrong way.
        ap.add_argument(
            "--order",
            default=None,
            metavar="FILE",
            help="`prepare`: the dealt work order's file (`python3 -m arbor.roles deal --out`)",
        )
        ap.add_argument(
            "--order-id",
            dest="order_id",
            default=None,
            metavar="ID",
            help="`addition` and `carry`: the dealt work order's id, as `prepare` answered it (`order`)",
        )
    if verb == _VERB_PREPARE:
        ap.add_argument(
            "--drop-last",
            dest="drop_last",
            action="store_true",
            help="reset the slot although nobody took its last order's addition (`arbor slots "
            "addition`): what that worker kept is lost, and this says it is meant",
        )
        ap.add_argument(
            "--deadline",
            default=None,
            metavar="ISO|none",
            help="the worker's deadline: the campaign's (or the job's hand-off time) less the "
            "integration's reserve, as ISO 8601 with a timezone; `none` for a worker bounded by "
            "its order alone. Required: a worker with no end is asked for, never the default",
        )
    return ap


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in VERBS:
        print(f"usage: python3 -m arbor slots {{{'|'.join(VERBS)}}} --config C ...", file=sys.stderr)
        return EXIT_REFUSED
    verb = argv[0]
    args = action_parser(verb).parse_args(argv[1:])
    try:
        if verb == "plan":
            doc = answer_plan(args.config)
        elif verb == _VERB_BASE:
            doc = answer_base(args.config, args.round)
        elif verb == _VERB_PREPARE:
            if args.order_id is not None or args.order is None:
                raise Refused(
                    "`prepare` takes the dealt order's file as `--order FILE`; `--order-id` is `addition`'s", _KEY_ORDER
                )
            doc = answer_prepare(args.config, Place(args.round, args.slot), args.order, args.deadline, args.drop_last)
        elif verb == _VERB_CARRY:
            if args.order is not None or args.order_id is None:
                raise Refused(
                    "`carry` takes the dealt order's id as `--order-id ID`; `--order` is `prepare`'s, and names a file",
                    _KEY_ORDER_ID,
                )
            doc = answer_carry(args.config, Place(args.round, args.slot), args.order_id)
        else:
            if args.order is not None or args.order_id is None:
                raise Refused(
                    "`addition` takes the dealt order's id as `--order-id ID`; `--order` is `prepare`'s, "
                    "and names a file",
                    _KEY_ORDER_ID,
                )
            doc = answer_addition(args.config, Place(args.round, args.slot), args.order_id)
    except Refused as exc:
        print(json.dumps({"error": exc.error, "key": exc.key}))
        return EXIT_REFUSED
    print(json.dumps(doc))
    return 0
