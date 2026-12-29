# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The default launcher: Arbor's own host, for a campaign no other host runs (``python3 -m arbor launch``).

Arbor runs as a component of a host: the host owns the clock, starts each command, reads how it ended and starts the
next. A campaign that has no such host gets this one. It is written against the reference client alone
(``arbor/host/``, the contract's ``client``): it imports nothing else of Arbor's, and never the loop. What it does
any other launcher can do with the same client.

For one campaign it:

- **prepares** (``prepare.py``): reads the campaign's config and writes the one Arbor runs,
  ``<session>/launcher/config.json``: the same campaign in component mode, with a component block that names this
  launcher as its host and turns the config's time budget into the deadline. A config that is a host's already
  (``mode: component``) runs as it is;
- **checks**: ``arbor check`` on that config; a refusal ends here, and nothing is started;
- **asks** (``ask.py``): a new campaign waits for a person's review. The launcher prints what they are asked to read
  (the campaign, and the plan before the first iteration), takes ``approve`` or ``reject`` at a terminal, and sends it
  as the ``review`` message; it names the command that decides a skill conflict;
- **launches** (``run.py``): ``arbor master``, then ``arbor worker --order`` for the order it wrote, then the master
  again, in turn, each a process of its own, until a command's exit record says the campaign ended. The client's
  ``Run.role_exit`` says which command is next;
- **relays**: each command's output goes to a log under ``<session>/launcher/`` and to this process's own output;
- **passes a stop on**: a SIGTERM or an interrupt goes to the command that is running, which ends as the contract
  says (the iteration in flight booked NOT MEASURED), and no command is started after it;
- **recovers**: a command that ended ``resumable`` (the model could not be reached, a phase hung, a crash) is started
  again after a pause, a bounded number of times in a row; never one that was refused or paused;
- **rolls** (``roll.py``): on a cluster whose jobs are short, it gives Arbor this job's hand-off time, submits the
  next job, hands over from a checkpoint, and the next job's launcher restores it and goes on;
- **records**: ``<session>/launcher/launcher.json``, each launch and each command with how it ended. A launch that
  continues the session goes on from the last command's number.

It exits with the last command's code, as ``arbor run`` does.

This is its first version: one master and one worker in turn. The wait at a gate is still the command's own, and a
campaign under it is a host's run, with a host's defaults (docs/launcher.md says which).
"""

from __future__ import annotations

#: The host a campaign under this launcher names (``component.host``).
HOST_NAME = "arbor-launcher"
#: ``<session>/launcher/``: the config Arbor runs, this launcher's record, and each command's log.
DIR, CONFIG, RECORD = "launcher", "config.json", "launcher.json"
RECORD_SCHEMA = "arbor.launcher/1"


def main(argv: list[str] | None = None) -> int:
    """``python3 -m arbor launch``."""
    from arbor.launcher.run import main as _main

    return _main(argv)
