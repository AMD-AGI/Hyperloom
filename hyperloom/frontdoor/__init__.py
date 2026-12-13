# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The front door: Hyperloom's commands, in front of the engine.

``hyperloom optimize`` takes the command line Hyperloom 1.x took, turns it into the engine's config, starts the
engine as a child process on that config, and leaves a session directory a 1.x launcher can read. Nothing of the
engine is imported: it is found as a checkout and run as ``python -m arbor launch``.

The modules, in the order a run goes through them:

- ``flags``: the command line, each 1.x flag in its class (mapped, recorded, accepted, refused);
- ``hostenv``: what setup found on this host, as defaults of a run's environment;
- ``card``: the machine's GPUs, for which a base launch is resolved;
- ``launch``: the base launch, which is what the server is started with;
- ``setup``: ``hyperloom setup``, which makes a host ready: packages, the bench's staged tools, what a run needs;
- ``check``: ``hyperloom check``, the gate before a launch;
- ``agentx``: the AgentX workload, which a benchmark config asks for: its round, its grading, its rules;
- ``forge``: KernelForge in a campaign's kernel work, when a run asks for it;
- ``bench``: the bench of record, a round of ``inference_suite`` for every measurement;
- ``tree``: the served framework's tree, which the engine changes and commits in;
- ``session``: the session directory and its manifest;
- ``config``: the engine's config;
- ``launch_info``: the line a launcher reads to find the process and its session;
- ``engine``: where the engine is, how it is started, and what its exit means;
- ``jobs``: a campaign over several jobs: a job's hand-off time, and a resume in the next job's container;
- ``deliver``: the files a finished campaign leaves for Hyperloom 1.x's readers;
- ``state``: ``hyperloom session state``, where a session stands, in the lines Hyperloom 1.x printed;
- ``events``: ``hyperloom session events``, what a session's journal holds, counted;
- ``recover``: ``hyperloom recover``, a session's reports again after a run that ended badly, and how to go on;
- ``optimize``: the command, which is the modules above in order;
- ``reading``: one measured round of a session's tree with one of its launches, which changes nothing;
- ``api``: one campaign as a call, and a reading as a call, for code that arranges campaigns;
- ``not_carried``: the answer of a command 2.0 does not have.
"""

from __future__ import annotations


class Refused(Exception):
    """The command line asks for something this run cannot do. Each line says what, and the command exits 2."""

    def __init__(self, *lines: str) -> None:
        super().__init__("\n".join(lines))
        self.lines = list(lines)


__all__ = ["Refused"]
