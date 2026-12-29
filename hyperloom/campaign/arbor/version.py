# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Arbor's version, and the versions of the interfaces a caller depends on.

``python3 -m arbor --version`` prints one line. ``python3 -m arbor version --json`` prints what a caller (Hyperloom, a
launcher) checks before it relies on a command, a pack format or a record, so it can keep working with an older
checkout and refuse one it cannot drive:

- ``version``: the release line (``VERSION``); ``git``: the checkout's ``git describe``, when it is one.
- ``python``: the oldest Python the checkout runs on (``PYTHON_MIN``); a host checks it before it starts Arbor.
- ``interface``: the host contract's version (``arbor.host/2.0``), which ``python3 -m arbor interface --json`` prints
  in full (``arbor/interface.py``); ``exit_codes`` and ``timing``: its exit codes by name and the numbers a host
  plans by.
- ``commands``: what ``python3 -m arbor`` accepts. ``master`` and ``worker`` from ``cli`` 2.
- ``interfaces``: each interface's version, raised whenever it changes in a way an old caller would break on:
  - ``cli``: the commands and their flags. 2 adds ``master``, ``worker`` and ``run --split``; 3 adds ``run --split
    workers`` (a config's ``workers`` block, ``arbor/launcher/dealer.py``) and ``master --deal``; 4 adds ``--opt-objective``
    and the config's ``opt_objective``, described in ``objective`` (``arbor/objective.py``); 5 adds ``--payload`` on
    every command and ``python3 -m arbor.directions``, the ``schema`` and ``directions`` commands, and
    ``<session>/invocation.json``, described in ``payload`` (``arbor/cli/payload.py``); 6 adds ``restore``, ``pause``
    (exit 76 for a paused run) and ``checkpoint list|show|verify|create|fork`` (``arbor/checkpoints/``); 7 adds
    ``interface`` (``arbor/interface.py``); 8 adds ``run --exit-at-handover`` (a host deals each worker report); 9 adds
    ``send``, a message into a session's inbox (``arbor/records/inbox.py``); 10 adds ``check`` (what a start would meet) and
    ``status`` (where a session is) (``arbor/cli/check.py``, ``arbor/cli/status.py``); 11 adds the start's own flags to
    ``check`` (``--review-gate``, ``--no-review-gate``, ``--opt-objective``, ``--skill-conflicts``), as ``run`` reads
    them; 12 keeps each command's invocation record (``invocations/NNNN-<command>.json``, ``arbor.invocation/1``),
    which names the command that started it; 13 adds ``repin``, which pins a session's moved validators again
    (``arbor/cli/repin.py``); 14 adds ``pack`` (``check``, ``table``, ``stamp``, ``diff``: a pack against its definition,
    ``arbor/pack/``), which ``python3 -m arbor.pack`` already was; 15 adds ``pack show``, a pack as it is loaded over
    the pack it extends; 16 adds ``launch``, the default launcher (``arbor/launcher/``): a campaign run as a host's,
    the master and each worker in turn; 17 adds ``usage``, what each iteration of a session used beside its verdict
    (``arbor/records/usage.py``); 18 adds ``metrics``, a session's metrics file read, and the names this Arbor writes
    (``arbor/metrics.py``);
  - ``pack``: ``pack.yaml``'s skills. 1 is ``v0.9.x`` (``skills:``, ``plugins:``, per-chapter ``lifecycle:``); 2 is
    ``lifecycle.load``, each skill placed by its own metadata; 3 is the first a pack states, as its first key
    (``schema: arbor.pack/3``, ``arbor/pack/schema.py``): a start holds the pack to its definition, refuses one it
    cannot read or run on and one that states a later number, and warns about one that states none;
  - ``component``: the config's component block, its keys in ``component_keys``, and the exit record's reasons in
    ``exit_reasons`` (``arbor/component.py``). 2 adds the reasons ``ordered`` and ``reported``; 3 adds the reason
    ``retraction_conflict`` and a KEEP snapshot's ``retracts`` (``arbor/records/retraction.py``); 4 adds ``bench_read``, the
    metrics read by path from the host client's report; 5 adds the reason ``paused`` (``arbor pause``); 6 adds
    ``interface``, the host contract the host speaks: one this Arbor does not serve is a warning at the start; 7 adds
    ``critic``, and changes what a host sees without it: a KEEP whose critic could not review it no longer lands
    (``"critic": "advisory"`` keeps the gate's verdict);
  - ``roles``: the master's work order, the worker's report and a command's ``role_exit.json``, their schemas in
    ``records`` (``arbor/roles.py``). 2 gives the order an ``id``, which the report names, and adds ``role_exit``; 3
    lets a worker of its own session end ``spent``, its spent directions closed ``killed`` with ``spent`` set;
  - ``session``: the session's own format, what a checkpoint holds (``arbor/checkpoints/``). 0 is a session with no
    checkpoint; 1 adds ``checkpoints/`` and ``restore``; 2 makes a checkpoint immutable and verified (its ``id``), and
    adds the workspace's exact history, the prompts, the dossier, the fingerprint, the bars, named checkpoints,
    ``pause`` and ``fork`` (``fork.json``).
- ``continues``: the range of each format this Arbor continues, ``{"session": [low, high]}``. ``run``, ``master`` and
  ``worker`` refuse a session outside it, and ``restore`` a checkpoint outside it. A new format raises ``high``; ``low``
  moves only when an Arbor can no longer read the oldest format, which its release notes say.
- ``chapters`` and ``events``: the lifecycle's (``arbor/lifecycle/__init__.py``); ``roles``: which side runs each chapter.
- ``objective``: how a caller names the metric to optimize in place of the pack's, checked before it writes it: the
  config key, the flag, the variable, the metric keys and names Arbor knows, and the record a run writes.
- ``payload``: a command's parameters as one JSON or YAML document (``--payload FILE``): the format's version, the
  formats, the commands it drives, the schema's id (``python3 -m arbor schema`` prints it) and the record a run writes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

#: How long a git command of this module may take, in seconds.
_GIT_TIMEOUT_S = 10

#: The release line: the development line after 0.10.0. A release's own commit sets the plain version.
VERSION = "0.11.0.dev0"
#: The pack interface's version and the roles interface's: the same number today, and each raised alone (the one
#: that moves gets a line of its own).
_PACK_INTERFACE = _ROLES_INTERFACE = 3
#: Each interface's version. Raise one when it changes in a way a caller written for the old one would break on.
INTERFACES: dict[str, int] = {
    "cli": 18,
    "pack": _PACK_INTERFACE,
    "component": 7,
    "roles": _ROLES_INTERFACE,
    "session": 2,
}
#: The formats this Arbor continues, each a range ``(low, high)``: a session written in a format outside it is refused.
CONTINUES: dict[str, tuple[int, int]] = {"session": (0, 2)}
#: What ``python3 -m arbor`` accepts.
COMMANDS: tuple[str, ...] = (
    "run",
    "master",
    "worker",
    "review",
    "conflicts",
    "restore",
    "pause",
    "checkpoint",
    "iterate",
    "version",
    "schema",
    "directions",
    "interface",
    "send",
    "check",
    "status",
    "usage",
    "metrics",
    "repin",
    "pack",
    "launch",
)
#: The oldest Python this checkout runs on, for a host to check before it starts Arbor (``import arbor.version``
#: needs nothing else). 3.10 is what serving images ship; a checkout without this name needs 3.11.
#: Written as a pair of numbers on one line, on purpose: a host reads it from this file's text, without importing
#: Arbor and before anything is installed, and takes 3.11 when it finds no such pair.
PYTHON_MIN: tuple[int, int] = (3, 10)
ROOT = Path(__file__).resolve().parent.parent


def git_describe(root: Path = ROOT) -> str | None:
    """The checkout's ``git describe --tags --always --dirty``; None outside a git checkout."""

    try:
        out = subprocess.run(
            ["git", "-C", str(root), "describe", "--tags", "--always", "--dirty"],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


_PROVENANCE: dict | None = None


def provenance() -> dict:
    """The Arbor that writes a record, as each host record carries it (``arbor``): ``{"version", "commit"}``, the
    commit None when Arbor is not its own git checkout (a vendored copy inside another repository).

    Read once per process, and early (``component.Run.start``): a record written in a SIGTERM handler must not wait on
    git."""
    global _PROVENANCE
    if _PROVENANCE is None:
        commit = None
        try:
            top = subprocess.run(
                ["git", "-C", str(ROOT), "rev-parse", "--show-toplevel", "HEAD"],
                capture_output=True,
                text=True,
                timeout=_GIT_TIMEOUT_S,
            )
            lines = top.stdout.split()
            if top.returncode == 0 and len(lines) == 2 and Path(lines[0]).resolve() == ROOT.resolve():
                commit = lines[1]
        except (OSError, subprocess.SubprocessError):  # git cannot be asked: no commit is named
            pass
        _PROVENANCE = {"version": VERSION, "commit": commit}
    return dict(_PROVENANCE)


def info(root: Path = ROOT) -> dict:
    """What ``version --json`` prints."""

    from arbor import component, interface, lifecycle, objective, profile_gate, roles, plugins
    from arbor.cli import payload

    return {
        "name": "arbor",
        "version": VERSION,
        "git": git_describe(root),
        "python": ".".join(map(str, PYTHON_MIN)),
        "interface": interface.ID,
        "exit_codes": interface.exit_codes(),
        "timing": interface.timing(),
        "commands": list(COMMANDS),
        "interfaces": dict(INTERFACES),
        "continues": {name: list(span) for name, span in CONTINUES.items()},
        "component_keys": list(component.BLOCK_KEYS),
        "exit_reasons": list(component.REASONS),
        "records": {
            "work_order": roles.ORDER_SCHEMA,
            "worker_report": roles.REPORT_SCHEMA,
            "role_exit": roles.EXIT_SCHEMA,
        },
        "chapters": list(lifecycle.CHAPTER_NAMES),
        "events": list(lifecycle.EVENT_NAMES),
        # Where a plugin may take part (arbor/plugins.py): each point's name, grade, whether it has keys, and the
        # version of what its function is given.
        "plugin_points": plugins.listing(),
        "roles": {side: list(chapters) for side, chapters in lifecycle.ROLES.items()},
        "objective": {
            "config_key": objective.CONFIG_KEY,
            "flag": "--opt-objective",
            "env": objective.ENV,
            "record": objective.FILE,
            "keys": list(objective.KNOWN),
            "names": dict(objective.NAMES),
            "forms": list(objective.FORMS),
        },
        "payload": {
            "version": payload.VERSION,
            "formats": list(payload.FORMATS),
            "flag": payload.FLAG,
            "commands": list(payload.COMMANDS),
            "schema": payload.SCHEMA_ID,
            "record": payload.RECORD,
        },
        # A set map waits for a profile of the served config whose capture record passes (arbor/profile_gate.py),
        # unless opted out.
        "profile_gate": {
            "default": "on",
            "opt_out": profile_gate.KEY,
            "reason": profile_gate.REASON,
            "stamp": f"{profile_gate.PROFILES}/<name>/{profile_gate.STAMP}",
            "schema": profile_gate.SCHEMA,
            "record": profile_gate.RECORD,
            "steady_min": profile_gate.STEADY_MIN,
        },
    }


def line(root: Path = ROOT) -> str:
    """What ``--version`` prints: ``arbor <version> (<git describe>)``."""

    described = git_describe(root)
    return f"arbor {VERSION}" + (f" ({described})" if described else "")


def parser() -> argparse.ArgumentParser:
    """The command's parser, built without parsing (arbor/cli/payload.py makes its argv and schema)."""
    parser = argparse.ArgumentParser(
        prog="python3 -m arbor version", description="Arbor's version, and its interfaces' versions."
    )
    parser.add_argument("--json", action="store_true", help="everything a caller checks, as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    print(json.dumps(info(), indent=2) if args.json else line())
    return 0


if __name__ == "__main__":
    sys.exit(main())
