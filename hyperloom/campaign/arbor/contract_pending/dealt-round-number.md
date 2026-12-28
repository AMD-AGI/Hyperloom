intent: Number a dealt round by the session's own count, not by the map's round: a map round dealt a second time had the first deal's number, and its second base was refused, which ended the launch.
author: named in the engine's own repository

## history

a dealt round is kept under a number the session counts, and a dealing master's order names the map's round beside it.
A work order's ``round`` was the map's round, and everything of a dealt round is kept under that number: the base its
workers are prepared from, the dealt orders, the deliveries (``<session>/integrate/round-<n>/``), the master's record
of taking it in, the launcher's own record. A dealt round that left a direction open, an integration that kept
something and time for another deal then met in one map round, most easily where a job's hand-off time ended the first
deal: the master ordered the same round again, the launcher asked for that round's base, and it was refused, since the
master's tree had moved and workers prepared from a round's first base must not find a second. The launch ended 2. Now
the order of a master that deals (``arbor master --deal``, ``arbor run --split workers``) says in ``round`` the number
its dealt round is kept under: one more than the highest round the session holds anything of under ``integrate/`` (the
base its workers are prepared from, the master's record of taking it in, its integration's record), 1 for a session
that holds none. Either route leaves those: a launcher's verbs, and the one process's dealer. It gains ``map_round``,
the map's round, which ``round`` used to be. So a map round that is dealt again is a new round: its base is exported
from the master's tree as it stands, its workers are prepared from it afresh, and it deals what the map still holds
open. What a worker of the earlier round had not finished stays in its slot and is not taken up. Nothing else that
reads a round's number changes its reading: the launcher, the slots' verbs (``--round``), the deliveries and the
master's intake all take the order's ``round``. A campaign that deals every map round, each once, numbers its rounds as
the map does, as before; otherwise the two numbers may differ (a map round dealt again, a map round that is never
dealt, a first deal that is not of the map's first round). A worker's report and the round's own report carry ``round``
as their order's, so the dealt round's number, and a report has no ``map_round``. An order of a master that does not
deal is unchanged and has no ``map_round``. A round that was dealt and is not taken in keeps its number, since its
order still waits.

## guide

A host that deals a master's map itself reads the round's number from the order's ``round`` as before, and reads
``map_round`` where it wants the map's round: the two may differ (a map round dealt twice, one never dealt, a first
deal later than the map's first round). A reader of ``integrate/round-<n>/``, or of a report's ``round``, that took
the number for the map's round reads the order's ``map_round`` instead.
