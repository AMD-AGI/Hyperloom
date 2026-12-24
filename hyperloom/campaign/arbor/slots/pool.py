# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Slots: the config's `workers` block as slots: the plan, a dealt order's folder, the config a worker runs under, a worker's own iterations, and how the reserve and the floor are said.

A part of ``arbor.slots``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
from pathlib import Path
from arbor import component

from arbor.slots.layout import (
    DEFAULT,
    DEFAULTS,
    KEY,
    MEASURED,
    PACKAGES,
    SESSION_MOUNT,
    Slot,
    _MINUTE_S,
    _SESSION_DIR,
    _UTF8,
)


def block(config: dict) -> dict:
    raw = (config or {}).get(KEY)
    return raw if isinstance(raw, dict) else {}


def enabled(config: dict) -> bool:
    return bool(block(config))


def size(config: dict) -> int:
    return int(block(config).get("size") or DEFAULTS["size"])


def reserve_says(kept: dict) -> str:
    """What a line that names a default reserve adds, so its reader knows what it is made of and how to change it;
    nothing for a reserve the config states."""
    if kept.get("reserve_from") != DEFAULT:
        return ""
    ab = kept["ab_s"] / _MINUTE_S
    return (
        f". The reserve is one A/B of {ab:.0f} min for each slot"
        + (", a default nothing of this campaign states" if kept.get("ab_from") == DEFAULT else "")
        + f": `{KEY}.reserve_minutes` in the config states another"
    )


def worker_rows(session_dir) -> list[dict]:
    """The rows of every worker the master of ``session_dir`` has had: each dealt order's own session
    (``<session>/workers/<order>/session``). [] before any, and a session that does not read is passed over."""
    rows: list[dict] = []
    if not session_dir:
        return rows
    for path in sorted((Path(session_dir) / KEY).glob("*/session/session.json")):
        try:
            doc = json.loads(path.read_text(encoding=_UTF8))
        except (OSError, ValueError):
            continue
        rows += [r for r in (doc.get("lessons") if isinstance(doc, dict) else None) or [] if isinstance(r, dict)]
    return rows


def worker_iteration(session_dir) -> tuple[float, str]:
    """One worker iteration's length in seconds, and where it is from: ``measured`` (the estimate every check that
    an iteration fits uses, ``component.estimate``, over the ordinary iterations of this master's workers) or
    ``default`` (none measured: the estimate's first guess, which holds nothing back)."""
    est, basis = component.estimate(worker_rows(session_dir), component.ITERATION_KIND)
    return est, DEFAULT if basis == "default" else MEASURED


def floor_says(floor: dict) -> str:
    """The floor in a sentence's words, for a line that says a round does not start for it."""
    reserve_min = floor["reserve_s"] / _MINUTE_S
    if floor.get("iteration_from") != MEASURED:
        return f"the integration's reserve ({reserve_min:.0f} min)"
    return (
        f"the round's floor ({floor['floor_s'] / _MINUTE_S:.0f} min: the integration's reserve of {reserve_min:.0f} "
        f"min and one worker iteration of {floor['iteration_s'] / _MINUTE_S:.0f} min, as this run's workers measured)"
    )


def _named_slots(b: dict, workspace: str) -> list[Slot]:
    """The slots the config's block names one by one (``slots``)."""
    return [
        Slot(
            k,
            str(s.get("docker_container") or ""),
            str(s.get("workspace_root") or workspace),
            tuple(component.gpu_list(s.get("gpu_ids")) or ()),
            int(s.get("port") or 0),
            tuple(sorted((str(n), str(p).rstrip("/")) for n, p in s[PACKAGES].items()))
            if isinstance(s.get(PACKAGES), dict)
            else (),
        )
        for k, s in enumerate(b["slots"], 1)
    ]


def _counted_slots(config: dict, b: dict, tp: int) -> list[Slot]:
    """The slots made from the block's count and cards: ``tp`` cards each, a container and a port by number."""
    container, workspace = config.get("docker_container", ""), config.get("workspace_root", "")
    pool = component.gpu_list(b.get("gpu_ids")) or list(range(8))
    count = len(pool) // tp if b.get("count") is None else int(b["count"])
    step, pattern = int(b.get("port_step") or DEFAULTS["port_step"]), str(b.get("container") or DEFAULTS["container"])
    base = int(config.get("port", 8888))
    return [
        Slot(
            k, pattern.format(container=container, k=k), workspace, tuple(pool[(k - 1) * tp : k * tp]), base + step * k
        )
        for k in range(1, count + 1)
    ]


def _slot_faults(out: list[Slot], tp: int, master: tuple[str, str]) -> list[str]:
    """Everything wrong with a plan of slots. ``master``: the master's own container and workspace."""
    container, workspace = master
    why = []
    if not out:
        why.append("workers: no slot (count, or gpu_ids for tp cards each)")
    for s in out:
        if not s.container or not s.workspace:
            why.append(f"workers: slot {s.name} has no container or workspace")
        if len(s.gpu_ids) != tp:
            why.append(f"workers: slot {s.name} has cards {list(s.gpu_ids)}, not tp {tp}")
        if not s.port:
            why.append(f"workers: slot {s.name} has no port")
    for what, values in (
        ("container", [(s.container, s.workspace) for s in out]),
        ("port", [s.port for s in out]),
        ("card", [g for s in out for g in s.gpu_ids]),
    ):
        if len(set(values)) != len(values):
            why.append(f"workers: two slots share a {what}")
    if container and workspace and any((s.container, s.workspace) == (container, workspace) for s in out):
        why.append("workers: a slot is the master's own workspace")
    return why


def plan(config: dict) -> list[Slot]:
    """The config's slots; ValueError naming everything wrong with them."""

    b, tp = block(config), int(config.get("tp") or 1)
    container, workspace = config.get("docker_container", ""), config.get("workspace_root", "")
    out = _named_slots(b, workspace) if b.get("slots") else _counted_slots(config, b, tp)
    why = _slot_faults(out, tp, (container, workspace))
    if why:
        raise ValueError("; ".join(why))
    return out


# ── an order's session and config ─────────────────────────────────────────────


def order_dir(session_dir, order_id: str) -> Path:
    return Path(session_dir) / KEY / order_id


def worker_config(config: dict, slot: Slot, where: Path, base_config: dict) -> dict:
    """The config a dealt order's worker runs from: the campaign's, on ``slot``, in its own session under ``where``,
    serving the base's flags and env (without card masks: the slot's ``gpu_ids`` set them).

    Its kernel lane is off, stated in its own policy: a worker is a process of its own, which no master's
    ``stretch.dealing`` reaches, and a pack whose default is the lane would run one in the worker's session, where
    the master's map never sees what it found.

    Its ``session_mount`` is its own: where the slot's container sees the parent of the worker's session. The
    worker's session is ``<master session>/workers/<order id>/session``, so that parent is two folders below
    the master's session, at the same place under the master's mount. With the master's mount copied as it was,
    the worker's start looked for its session beside the master's and was refused in every container."""
    from arbor import stretch

    out = {k: v for k, v in config.items() if k != KEY}
    out["policy"] = {
        **(config.get("policy") if isinstance(config.get("policy"), dict) else {}),
        stretch.KNOB: stretch.OFF,
    }
    out.update(
        docker_container=slot.container,
        workspace_root=slot.workspace,
        port=slot.port,
        gpu_ids=",".join(map(str, slot.gpu_ids)),
        session_root=str(where / _SESSION_DIR),
        dossier=str(where / "dossier"),
        review_gate=False,
    )
    if slot.packages and isinstance(config.get("editable_packages"), list):
        theirs = dict(slot.packages)  # where this slot's container holds each package
        out["editable_packages"] = [
            {**p, "path": theirs.get(p.get("name"), p.get("path"))} if isinstance(p, dict) else p
            for p in config["editable_packages"]
        ]
    mount = str(config.get("session_mount") or SESSION_MOUNT).rstrip("/")
    master = Path(where).parent.parent  # <master session>/workers/<order id>
    out["session_mount"] = f"{mount}/{master.name}/{KEY}/{Path(where).name}"
    if base_config:
        out["server_env"] = component.strip_masks(base_config.get("server_env") or {})
        out["server_flags"] = base_config.get("server_flags") or ""
    return out


def write_config(where: Path, doc: dict) -> Path:
    where.mkdir(parents=True, exist_ok=True)
    path = where / "config.json"
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding=_UTF8)
    return path
