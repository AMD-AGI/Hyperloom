# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host contract's own words for its versions, from 2.0 on (``arbor.host``).

What each version added, as its change said it: a part of the contract's description, which begins in
``arbor/interface.py`` and goes on from module to module, each named for the first version of its range.
``python3 -m arbor.contract number`` writes a version's paragraph here at a release, into the module of
the version's range; nothing else writes this file, and nothing reads it but a person.

2.13: ``arbor repin`` (arbor/repin.py): a person pins a session's moved validators again, between two commands; the
``repin`` event says which files, why and who, and a moved validator's stop is set aside so the same command continues.

2.14: the exit record of a run that ABORTED.md ended (``aborted``, ``unreachable``) says its ``cause`` and ``by``: what
ended it and whose fault, as the last iteration's row names them. A pinned validator that moved ends the run at its
first iteration (``cause`` ``instrument_moved``), and a start that finds every pin matching again goes on by itself.

2.15: ``lanes``: how a launcher starts a kernel campaign, a session seeded as one ``kernel-plan`` lane
(arbor/stages.py): the steps, the stages and their gates, the records and how it ends.

2.16: ``another_node`` on the exit record of a run that aborted because of its node (``by`` ``environment``): the same
command, started on another node, sets that stop aside and continues; on the same node it ends ``aborted`` again.

2.17: ``attribution`` (the verdicts, the causes and whose fault each can be, from arbor/outcome.py) and ``session``
(what a reader of session.json's rows may rely on); ``server_env`` among the launcher's keys, with its redacted form;
the client's ``ExitInfo`` and ``arbor status``'s ``end`` carry ``cause``, ``by`` and ``another_node``.

2.18: the cause ``server_stuck``: a server Arbor started did not stop on SIGTERM and holds its cards. Arbor never
sends SIGKILL, so the run ends ``aborted`` at once for a person to clear it, and the same command goes on after.

2.19: the cause ``inconclusive``: a WIN reverted on a reading inside the noise settles nothing. Its row says so
(``inconclusive``, by ``nobody``), and the change's second sample, at the revisit, decides by the mean (``samples``).

2.20: ``interfaces.pack`` 3: a pack states its schema (``schema: arbor.pack/3``), and a start holds it to its definition
in both modes (arbor/pack/schema.py): a standalone start refuses a pack a campaign cannot run on, where it warned; a
start under a host warns about an unknown directory, where it refused; a pack that states no schema is a warning.

2.21: ``makeup`` on ``arbor check`` (arbor/makeup.py): what the campaign is made of, before it starts: the pack and how
it states its skills, where each skill takes part, the dossier, the map, the profiler, the knowledge skills, the gates,
and what a serving campaign lacks. A start prints the same as a table, and warns about a serving pack that says nothing
about its skills.

2.22: a seeded lane measures its baseline. A standalone ``arbor run`` whose map is set before the run (``arbor.stages
seed``) serves the root and benches it before iteration 1, into ``root_baseline/``, as a run under a host does, unless
the config gives ``baseline_record``: the lane's first served iteration has a bar to be judged against.

2.23: ``revisit`` on the exit record: the changes the session still holds unmeasured when the run ends. A
session whose map never closes a round measures them in its last iterations that fit.

2.24: the cause ``inconclusive`` is narrower: a WIN reverted on a reading within ``inconclusive_bands`` noise bands
under its bar, where one more sample could reach the bar (before: any reading inside the noise of the kept tree's).
Its row's ``inconclusive`` carries ``bar_pct``.
"""
