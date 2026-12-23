# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The host's CPU tuning state, recorded at every start and checked against what a bench wants.

An A/B attributes a delta to the code under test, which only holds if the two readings were taken
on the same machine in the same state. A de-tuned host returns a lower number and reads as a code
regression: the governor dropped to ``powersave``, boost turned off, the NUMA layout changed under
a rebooted node. Without a record there is nothing to check against afterwards, and re-running and
hoping it reproduces is not a check.

The ``amdgpu`` driver version is the host's too, and is recorded for the same reason. A campaign in
a container has the stack inside it pinned by the image id its scope records (``measure/scope.py``),
but the driver is the host's, outside any image: a node rebooted onto a new one between the arms of
an A/B moves the number with nothing in the record to say so. A run on the host names no image at
all, and there nothing else on the record names the driver it ran against -- the user-space stack
is its own question, which the editable trees and the campaign's own config answer.

So each start writes ``<session>/platform.json`` -- the same shape Hyperloom's own probe records,
so the two are comparable field for field -- and says in the log when the host is not configured
the way a benchmark wants it. Nothing is refused on it: a campaign measuring a de-tuned node is
still measuring something, and the operator who sees the line is the one who can fix it. The
record is what makes the question answerable a week later.

Every field degrades on its own. A kernel that does not expose SMT, a container without the host's
sysfs, a non-Linux box: each leaves its field ``None`` or ``"unknown"`` and the rest stand. The
probe reads files and nothing else -- no subprocess, no device, no privilege -- so it is safe
anywhere ``version.provenance()`` is, including a SIGTERM handler.

The CPU fields and the helpers that read them follow Hyperloom's ``platform_probe.py`` (AMD, MIT;
https://github.com/AMD-AGI/Hyperloom/blob/2e886f4afd/src/hyperloom/common/platform_probe.py), so a
record from either side reads against the other field for field. Hyperloom's ``platform_fingerprint``
is not followed: it reaches into Hyperloom's partition and stack modules, and Arbor records those itself.
"""

from __future__ import annotations

import json
import logging
import math
import socket
import subprocess
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)
_POWER_CAP = "power_cap_w"
_UNKNOWN = "unknown"
_UNAVAILABLE = "unavailable"
_UNREADABLE = "unreadable"

#: Filesystem root the probe reads under. Overridden in tests.
DEFAULT_ROOT = Path("/")

FILE = "platform.json"

#: The config keys that declare what the cards must already be at, and the reading each is held to.
#: Declaring nothing asserts nothing: the state is recorded either way.
DECLARED = {
    "gpu_power_cap_w": _POWER_CAP,
    "gpu_perf_level": "perf_level",
    "compute_partition": "accelerator_partition",
}

_SMI_TIMEOUT_S = 60.0

_CPU_ROOT = "sys/devices/system/cpu"
_NODE_ROOT = "sys/devices/system/node"
_AMDGPU_MODULE = "sys/module/amdgpu"
_AMDGPU_DRIVER_ROOT = "sys/bus/pci/drivers/amdgpu"

#: What a clean benchmark wants of the host, and why. Anything else is reported, never refused.
WANTED = {
    "governor": ("performance", "a scaling governor that ramps costs the first requests of a measurement"),
    "boost": ("on", "boost off caps the cores below their rated clock, which reads as a slower build"),
}

_CACHED: dict[str, Any] | None = None
_CACHED_GPUS: dict[tuple, dict[str, Any]] = {}


def read_kernel_file(path: Path | str, *, root: Path = DEFAULT_ROOT) -> str:
    """Read a ``/sys`` or ``/proc`` file, returning ``""`` when unreadable."""
    p = Path(path)
    target = p if p.is_absolute() else root / p
    try:
        return target.read_text().strip()
    except (OSError, UnicodeDecodeError, ValueError):
        return ""


def sysfs_available(*, root: Path = DEFAULT_ROOT) -> bool:
    """Whether host CPU sysfs is visible, i.e. whether a probe is meaningful."""
    return bool(read_kernel_file(f"{_CPU_ROOT}/smt/active", root=root)) or (root / _CPU_ROOT / "cpu0").exists()


def smt_state(*, root: Path = DEFAULT_ROOT) -> str | None:
    """``"on"`` / ``"off"``, or None when the kernel does not expose SMT."""
    raw = read_kernel_file(f"{_CPU_ROOT}/smt/active", root=root)
    return None if not raw else ("on" if raw == "1" else "off")


def socket_count(*, root: Path = DEFAULT_ROOT) -> int | None:
    """Distinct physical package IDs, or None when none are readable."""
    try:
        ids = {read_kernel_file(p) for p in (root / _CPU_ROOT).glob("cpu*/topology/physical_package_id")}
    except OSError:
        return None
    return len(ids - {""}) or None


def numa_node_count(*, root: Path = DEFAULT_ROOT) -> int | None:
    """Count of NUMA nodes, or None when the node tree is absent."""
    try:
        return len(list((root / _NODE_ROOT).glob("node[0-9]*"))) or None
    except OSError:
        return None


def nodes_per_socket(*, root: Path = DEFAULT_ROOT) -> str | None:
    """``"NPS1"``-style label, or None when it cannot be derived."""
    sockets, nodes = socket_count(root=root), numa_node_count(root=root)
    return f"NPS{nodes // sockets}" if sockets and nodes else None


def cpufreq_governor(*, root: Path = DEFAULT_ROOT) -> str:
    """Scaling governor of cpu0, or ``"unknown"``."""
    return read_kernel_file(f"{_CPU_ROOT}/cpu0/cpufreq/scaling_governor", root=root) or _UNKNOWN


def boost_state(*, root: Path = DEFAULT_ROOT) -> str:
    """Core Performance Boost as ``"on"`` / ``"off"`` / ``"unknown"``."""
    return {"1": "on", "0": "off"}.get(read_kernel_file(f"{_CPU_ROOT}/cpufreq/boost", root=root), _UNKNOWN)


def cpu_model(*, root: Path = DEFAULT_ROOT) -> str:
    """First ``model name`` line from ``/proc/cpuinfo``, or ``"unknown"``."""
    for line in read_kernel_file("proc/cpuinfo", root=root).splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return _UNKNOWN


def kernel_release(*, root: Path = DEFAULT_ROOT) -> str:
    """Running kernel release, or ``"unknown"``."""
    return read_kernel_file("proc/sys/kernel/osrelease", root=root) or _UNKNOWN


def amdgpu_driver(*, root: Path = DEFAULT_ROOT) -> str:
    """Version of the loaded ``amdgpu`` kernel module, or ``"unknown"``.

    ``"unknown"`` is both no module and a module whose ``version`` file is absent, which a
    kernel's own driver may be where a packaged one is not. The two are not told apart because
    nothing here can tell them apart without reading more than a file; ``kernel`` names the
    driver in that case.
    """
    return read_kernel_file(f"{_AMDGPU_MODULE}/version", root=root) or _UNKNOWN


def amdgpu_host_count(*, root: Path = DEFAULT_ROOT) -> int | None:
    """PCI devices bound to ``amdgpu``, or None when none are readable."""
    try:
        return len(list((root / _AMDGPU_DRIVER_ROOT).glob("*:*:*.*"))) or None
    except OSError:
        return None


def probe(*, root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    """The host's CPU tuning state. ``status`` is ``ok`` or ``unavailable``; never raises.

    A probe that cannot read the host is not an error. A campaign in a container without the host's
    sysfs, or on a machine that is not Linux, measures what it measures; it simply cannot say what
    the platform was, and the record says that rather than guessing.
    """
    try:
        if not sysfs_available(root=root):
            return {"status": _UNAVAILABLE, "reason": "no host CPU sysfs on this machine"}
        return {
            "status": "ok",
            "host": socket.gethostname(),
            "cpu": cpu_model(root=root),
            "smt": smt_state(root=root),
            "sockets": socket_count(root=root),
            "numa_nodes": numa_node_count(root=root),
            "nps": nodes_per_socket(root=root),
            "governor": cpufreq_governor(root=root),
            "boost": boost_state(root=root),
            "kernel": kernel_release(root=root),
            "amdgpu_driver": amdgpu_driver(root=root),
            # The HOST's cards, which is why the name says so: the lease's are under ``gpu``, and a
            # count that did not distinguish them would read as the campaign's on a shared node.
            "amdgpu_host_count": amdgpu_host_count(root=root),
        }
    except Exception as exc:  # provenance with a hole is found when it is too late
        log.debug("the host's platform could not be read", exc_info=True)
        return {"status": "error", "reason": str(exc)}


def _smi(args: list[str], *, run=subprocess.run, timeout: float = _SMI_TIMEOUT_S) -> tuple[dict[int, dict], int]:
    """``({number: row}, unread)`` from one ``amd-smi ... --json`` call; ``({}, 0)`` when it cannot be read.

    Keyed by the card's NUMBER, not by the text it was printed as. One call printing ``0`` and the
    other ``"0"`` is one card, and keying by the text made it two rows of which the later replaced
    the earlier: the fields of the call that lost are then missing, and a healthy node with a
    declared cap was refused for a cap it could not read.

    ``unread`` counts the rows this did not take: not a dict, no card number, or a number that does
    not read as one. They are counted rather than passed over because a card nobody read is a card
    no declared value can be held to, and the caller refuses on that.
    """
    try:
        r = run(["amd-smi", *args, "--json"], capture_output=True, text=True, timeout=timeout)
        rows = json.loads(r.stdout)["gpu_data"]
        # The whole read, not only the call: `gpu_data` that is null or a number is not a list to
        # walk, and a card number that is a list is no key. Both reached a start that declared
        # nothing and ended it, because this sits outside the per-card guard below.
        out: dict[int, dict] = {}
        unread = 0
        twice: set[int] = set()
        for row in rows:
            try:
                raw = row["gpu"]
                if isinstance(raw, bool):  # True is not card 1
                    raise ValueError(raw)
                number = int(raw)
                if float(raw) != number:  # 1.5 is not card 1, it is unread
                    raise ValueError(raw)
            # OverflowError: int(1e400) is not a number of a card either, and left unnamed it dropped
            # the whole call's reading rather than the one row.
            except (TypeError, ValueError, KeyError, IndexError, OverflowError):
                unread += 1
                continue
            if number in out or number in twice:
                # One call, two rows for one card. Which of them the card is at cannot be told from
                # here, so the card has no reading: dropped, and counted, so a lease finds it
                # `missing` and a start without one is refused on the count.
                twice.add(number)
                out.pop(number, None)
                unread += 1
                continue
            out[number] = row
        return out, unread
    except Exception:  # no amd-smi, a timeout, a release that prints something else
        log.debug("amd-smi's list of cards could not be read", exc_info=True)
        return {}, 0


def _cap_watts(limit: Any) -> float | None:
    """PPT0's socket power limit in watts, whichever shape this amd-smi release gives it."""
    ppt0 = (limit or {}).get("ppt0") if isinstance(limit, dict) else None
    v = (ppt0 or {}).get("socket_power_limit") if isinstance(ppt0, dict) else None
    if isinstance(v, dict):
        v = v.get("value")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def perf_level(value: Any) -> str:
    """``AMDSMI_DEV_PERF_LEVEL_AUTO`` and ``auto`` both read as ``"auto"``; ``""`` when absent."""
    s = str(value or "").strip()
    if s.upper().startswith("AMDSMI_DEV_PERF_LEVEL_"):
        s = s[len("AMDSMI_DEV_PERF_LEVEL_") :]
    return s.lower()


def probe_gpus(gpu_ids: set[int] | None = None, *, run=subprocess.run) -> dict[str, Any]:
    """The cards' power cap, DPM performance level and partition, for the campaign's cards.

    Unlike the CPU probe this shells out to ``amd-smi``, so it is not for a signal handler. It is
    read once at a start, where a second of subprocess is nothing against what follows.

    The cap and the performance level decide how much of a card's throughput is available and at
    what power, and the partition decides how many cards the workload even sees. All three are part
    of the measurement contract and none of them was recorded before.
    """
    static, static_unread = _smi(["static", "--limit", "--partition"], run=run)
    levels, levels_unread = _smi(["metric", "-l"], run=run)
    unread = static_unread + levels_unread
    if not static and not levels:
        return {
            "status": _UNAVAILABLE,
            "reason": "amd-smi did not answer, or answered in a shape this does not read (no gpu_data)",
        }
    # Reading the rows is guarded as a whole. Every start records the cards, including one that
    # declares nothing and asks for no judgement of them -- so a release of amd-smi that prints a
    # field in another shape must leave the record saying `unavailable`, not end the start before
    # it has a session. Seen in review: `partition` as the string "N/A" rather than an object, a
    # card number that is not an int among ones that are.
    try:
        cards: dict[str, Any] = {}
        found: set[int] = set()
        # Both calls are keyed by the card's number (``_smi``), so a card one printed as 0 and the
        # other as "0" is one card here and keeps the fields of both.
        for gpu in sorted(set(static) | set(levels)):
            if gpu_ids is not None and gpu not in gpu_ids:
                continue
            found.add(gpu)
            s = static.get(gpu) or {}
            part = s.get("partition")
            part = part if isinstance(part, dict) else {}
            cards[str(gpu)] = {
                "power_cap_w": _cap_watts(s.get("limit")),
                "perf_level": perf_level((levels.get(gpu) or {}).get("perf_level")),
                # The CARD's memory partition, not the host's NUMA layout: `nps` above is the
                # host's, and the two are different numbers about different hardware.
                "accelerator_partition": part.get("accelerator_partition"),
                "memory_partition": part.get("memory_partition"),
            }
    except Exception as exc:  # an unread shape is a reading Arbor does not have
        log.debug("amd-smi answered in a shape this does not read", exc_info=True)
        return {
            "status": _UNAVAILABLE,
            "reason": f"amd-smi answered in a shape this does not read ({type(exc).__name__}: {exc})",
        }
    if not cards:
        return {"status": _UNAVAILABLE, "reason": "amd-smi listed no card this campaign uses"}
    out: dict[str, Any] = {"status": "ok", "cards": cards}
    # Leased cards amd-smi never listed. They are not a reading, so a declared value cannot be
    # held to them -- and a declared value nobody could check is a mismatch, not a pass.
    if gpu_ids is not None and (never := sorted(gpu_ids - found)):
        out["missing"] = never
    # Rows amd-smi printed that this could not read. Under a lease such a row already showed as a
    # card `missing`, because its number never reached `found`; without one nothing noticed it, and
    # a declared value passed on the cards that were read. The count is recorded either way.
    if unread:
        out["unread"] = unread
    return out


def declares(config: dict[str, Any] | None) -> dict[str, Any]:
    """What the config declares of the cards; empty when it declares nothing."""
    return {k: (config or {}).get(k) for k in DECLARED if (config or {}).get(k) not in (None, "")}


def current_gpus(gpu_ids: set[int] | None = None) -> dict[str, Any]:
    """``probe_gpus`` for this process, read once per card set.

    A start asks twice -- once to hold the cards to what was declared, once to record them -- and
    ``arbor check`` asks without starting at all. Two amd-smi calls cost ~0.35 s, so reading them
    once a process keeps that off every caller but the first.
    """
    key = tuple(sorted(gpu_ids)) if gpu_ids else ()
    if key not in _CACHED_GPUS:
        _CACHED_GPUS[key] = probe_gpus(gpu_ids)
    return dict(_CACHED_GPUS[key])


def _unreadable_caps(asked: dict[str, Any]) -> list[str]:
    """The declared power caps that are not a number of watts."""
    # A declared value Arbor cannot read is the config's problem, and it is said here rather than
    # thrown: a typed cap (`"900W"`) would otherwise end the start in a traceback, which is a worse
    # way to learn that watts are a number.
    unreadable = []
    for key, want in asked.items():
        if DECLARED[key] != _POWER_CAP:
            continue
        try:
            # `float("nan")` and `float("inf")` succeed, and a cap compared against either refuses
            # the start for a reason that reads like a measurement rather than a typo.
            if not math.isfinite(float(want)):
                raise ValueError(want)
        except (TypeError, ValueError, OverflowError):
            unreadable.append(f"{key} is {want!r}, which is not a number of watts")
    return unreadable


def _unread_problems(gpus: dict[str, Any], asked: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """Why the declared values were held to no reading of some card: one line, or [] when every card was read."""
    # A leased card amd-smi never listed is a card the declaration was never held to.
    if gpus.get("status") == "ok" and gpus.get("missing"):
        return [
            f"{', '.join(sorted(asked))} declared, but amd-smi listed no card "
            f"{', '.join(str(n) for n in gpus['missing'])} for this campaign to hold it to: "
            f"an assertion nobody verified is not a satisfied one"
        ]
    # A row amd-smi printed that Arbor could not read is a card nobody read, and without a lease
    # any card of the node may be the campaign's: held to the cards that WERE read, a declared
    # value passes while one stands outside the check.
    #
    # Under a lease it is not. Every leased card is already held to the value -- one with no row at
    # all is `missing` just below, one with a field unread is refused field by field -- so an
    # unread row there is another lease's card, or no card. Refusing on it ended a start whose own
    # cards were every one of them read and at the declared value.
    if gpus.get("status") == "ok" and gpus.get("unread") and gpu_ids_of(config) is None:
        rows = gpus["unread"]
        return [
            f"{', '.join(sorted(asked))} declared, but amd-smi printed {rows} "
            f"row{'' if rows == 1 else 's'} this could not read, so a card of this node was "
            f"never held to it: an assertion nobody verified is not a satisfied one"
        ]
    if gpus.get("status") != "ok":
        return [
            f"{', '.join(sorted(asked))} declared, but the cards could not be read "
            f"({gpus.get('reason', 'no reading')}): an assertion nobody verified is not a satisfied one"
        ]
    return []


# By number where the key reads as one, else by text. ``probe_gpus`` now writes only numbers,
# but this reads a record and not its own output: a platform.json an older Arbor wrote can
# still name a card something else, and a value declared against it must not raise here.
def _card_order(kv):
    try:
        return (0, int(kv[0]), "")
    except (TypeError, ValueError):
        return (1, 0, str(kv[0]))


def _held(got: Any, field: str, want: Any) -> tuple[bool, str, str]:
    """Whether a card's ``field`` is at the declared value; and the two as a problem's line shows them."""
    if field == _POWER_CAP:
        ok = isinstance(got, (int, float)) and abs(float(got) - float(want)) <= 0.5
        shown = f"{got:g} W" if isinstance(got, (int, float)) else _UNREADABLE
        want_shown = f"{float(want):g} W"
    elif field == "perf_level":
        got, want_shown = perf_level(got), perf_level(want)
        ok, shown = got == want_shown, repr(got or _UNREADABLE)
        want_shown = repr(want_shown)
    else:
        ok = str(got or "").upper() == str(want).upper()
        shown, want_shown = repr(got or _UNREADABLE), repr(str(want))
    return ok, shown, want_shown


def declared_problems(gpus: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """Why the cards are not at the values the config declared; empty when they are, or none are.

    A declared value that could not be READ is a mismatch, not a pass. An assertion nobody verified
    is not a satisfied one, and a session that quietly skipped its own check is worse than one that
    never declared anything: its numbers carry a cap nobody confirmed.
    """
    asked = declares(config)
    if not asked:
        return []
    unreadable = _unreadable_caps(asked)
    if unreadable:
        return unreadable
    unread = _unread_problems(gpus, asked, config)
    if unread:
        return unread
    out: list[str] = []
    for gpu, row in sorted(gpus.get("cards", {}).items(), key=_card_order):
        for key, field in DECLARED.items():
            want = asked.get(key)
            if want is None:
                continue
            ok, shown, want_shown = _held(row.get(field), field, want)
            if not ok:
                out.append(f"GPU {gpu} {field} is {shown}, the config declared {want_shown} ({key})")
    return out


def wants(record: dict[str, Any]) -> list[str]:
    """Each way the host is not configured as a benchmark wants it; empty when it is, or unknown.

    A field the probe could not read is not a complaint: ``unknown`` is the absence of evidence,
    and reporting it as a fault would train the reader to ignore the line.
    """
    if record.get("status") != "ok":
        return []
    out = []
    for key, (want, why) in WANTED.items():
        got = record.get(key)
        if got is not None and got != _UNKNOWN and got != want:
            out.append(f"{key} is {got!r}, not {want!r}: {why}")
    return out


def summary(record: dict[str, Any]) -> str:
    """One line for the log."""
    if record.get("status") != "ok":
        return f"platform: {record.get('status')} ({record.get('reason', '')})"
    bits = [
        f"{record.get('cpu')}",
        f"SMT {record.get('smt')}",
        f"{record.get('sockets')} socket(s)",
        f"{record.get('nps') or '?'}",
        f"governor {record.get('governor')}",
        f"boost {record.get('boost')}",
    ]
    return "platform: " + ", ".join(str(b) for b in bits)


def gpu_summary(gpus: dict[str, Any]) -> str:
    """One line for the log: the cards, and what they are set to."""
    if gpus.get("status") != "ok":
        return f"cards: {gpus.get('status')} ({gpus.get('reason', '')})"
    cards = gpus.get("cards") or {}
    # By str(), so a field amd-smi printed as an object does not make the set unhashable: this is
    # a log line, and it must survive any shape the probe let through.
    seen = {
        (str(c.get("power_cap_w")), str(c.get("perf_level")), str(c.get("accelerator_partition")))
        for c in cards.values()
    }
    if len(seen) == 1:
        first = next(iter(cards.values()))
        cap, lvl, part = (first.get("power_cap_w"), first.get("perf_level"), first.get("accelerator_partition"))
        return (
            f"cards: {len(cards)} x {part if isinstance(part, str) and part else '?'}, "
            f"power cap {f'{cap:g} W' if isinstance(cap, (int, float)) else '?'}, "
            f"perf level {lvl if isinstance(lvl, str) and lvl else '?'}"
        )
    return f"cards: {len(cards)}, not all at the same cap, perf level or partition"


def current() -> dict[str, Any]:
    """The probe for this process, read once (``version.provenance()``'s contract)."""
    global _CACHED
    if _CACHED is None:
        _CACHED = probe()
    return dict(_CACHED)


def gpu_ids_of(config: dict[str, Any] | None) -> set[int] | None:
    """The campaign's cards as ``amd-smi`` numbers them, or None for every card.

    A host may give its lease as the PROCESS's device numbers rather than the cards' own
    (``ROCR_VISIBLE_DEVICES=2,3`` with ``gpu_ids`` 0,1 is cards 2 and 3), and ``amd-smi`` lists
    every card of the node whatever the masks say. Read as the cards' own, such a lease would
    assert against another lease's cards and refuse a start over a cap that was never this
    campaign's. ``watch.physical_gpu_ids`` is the mapping Arbor already has for this.

    Ids that are set but cannot be mapped give None here, and the caller reports the cards as
    unavailable rather than reading every card on the node.
    """
    raw = (config or {}).get("gpu_ids")
    if raw in (None, ""):
        return None
    from arbor.execute import watch

    try:
        ids = watch.campaign_cards(raw)
    except (TypeError, ValueError):
        return None  # a lease Arbor cannot read is a lease it cannot map
    return set(ids) if ids else None


def gpus_for(config: dict[str, Any] | None) -> dict[str, Any]:
    """The campaign's cards, read once a process; ``unavailable`` when its lease cannot be mapped.

    A lease that is set and cannot be mapped must not fall back to every card of the node: that
    reads another lease's cards, and a reading of the wrong cards is worse than none. Declaring a
    cap against it is then a mismatch, by the rule that an assertion nobody verified is not a
    satisfied one.
    """
    raw = (config or {}).get("gpu_ids")
    ids = gpu_ids_of(config)
    if raw not in (None, "") and ids is None:
        return {
            "status": _UNAVAILABLE,
            "reason": f"gpu_ids {raw!r} could not be mapped to the cards amd-smi numbers "
            f"(the device masks of this process do not leave them)",
        }
    return current_gpus(ids)


def record(
    session_dir,
    *,
    probed: dict[str, Any] | None = None,
    role: str | None = None,
    config: dict[str, Any] | None = None,
    gpus: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``<session>/platform.json``: the host this start ran on, and how it was tuned.

    Every start writes it, a worker's included: a dealt worker measures on its own node, in its own
    session, so that node gets its own record. A worker that runs in its master's session instead
    writes over the master's, which on one node says the same thing -- so ``role`` says which start
    wrote the file, rather than leaving the reader to assume it was the master's.

    The cards go under ``gpu``, so ``gpu.<n>.memory_partition`` is never read as the host's ``nps``.
    """
    doc = dict(probed if probed is not None else current())
    if role:
        doc["role"] = role
    doc["wanted"] = wants(doc)
    if config is not None or gpus is not None:
        doc["gpu"] = gpus if gpus is not None else gpus_for(config)
        doc["declared"] = declares(config)
        doc["declared_problems"] = declared_problems(doc["gpu"], config or {})
    d = Path(session_dir)
    d.mkdir(parents=True, exist_ok=True)
    part = d / f".{FILE}.tmp"
    part.write_text(json.dumps(doc, indent=1) + "\n")
    part.replace(d / FILE)
    return doc
