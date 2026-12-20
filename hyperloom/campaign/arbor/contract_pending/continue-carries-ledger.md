intent: Let a direction that is dealt again go on from what its earlier workers learned: a dealt order's session can start with the ledger records earlier orders wrote on its directions.
author: named in the engine's own repository

## history

a dealt worker can start with the ledger records earlier workers wrote on its directions.
A dealt worker runs in a session of its own, so what it learns of a direction (the FACT and DEAD_END records of its
ledger) stays there: the master books a worker's stretch as one note, and where the direction is dealt again, in a
later round or in the next job after a deal that a job's end cut, the new worker starts with an empty ledger and
may walk into the dead ends the first one recorded. Now the slots' command has a fifth verb, ``carry``
(``python3 -m arbor slots carry --config C --round N --slot S --order-id ID``, ``arbor.slots_carried/3``), asked
after ``prepare`` and before the worker starts. It finds the earlier dealt orders of the session that held one of
the order's directions and lays their FACT and DEAD_END records into the order's own ledger
(``<session>/workers/<order id>/session/ledger.jsonl``), first in the file, by round and then by order. A laid record
is as it was written but for three things: its ``iteration`` is 0, it has no ``retracts`` (that names a KEEP of the
session it came from), and it has ``carried_from``: ``{order, session, iteration}``, the earlier order's id, its
session's path below the master's session, and the record's iteration there. A record the new worker writes under the
same id supersedes a carried one, as a later record always does. A record that was superseded where it was written
is not laid: the last record the earlier orders wrote under an id decides, so a dead end that was filed again as an
open question, or a fact withdrawn to an assumption, does not reach the next worker as if it stood. The answer says how many records were laid and from
which orders, and is kept beside the order as ``carried.json``; asked again before the worker starts it answers the
same and writes nothing twice. It is refused for an order the slot was not last prepared for, and for an order whose
worker has started. Arbor's launcher asks it for every order it deals when the launch is given ``--continue``
(``python3 -m arbor launch --split workers --continue``, and ``arbor run`` the same), and says in one line what a
worker starts with; a refusal is said and the worker starts without the records. The reference client takes the verb
(``host.slots("carry", config, round=, slot=, order_id=)``). What does not change: without the verb, and without the
flag, a dealt worker starts as before; a continued round is a new round in every record (its number, its base, its
orders, its deliveries); no workspace is touched, and no session but the new order's is written. A reader of a
ledger that exports its records skips one that has ``carried_from``: the session that wrote it exports it.

## guide

A host that deals a master's map itself asks ``slots("carry", ...)`` between ``prepare`` and the worker's start where
it wants a direction that is dealt again to go on from what its earlier workers recorded; nothing needs it. A reader
of a worker's ``ledger.jsonl`` meets records with ``carried_from`` and an ``iteration`` of 0: they were written by the
order and session the field names, and are counted there.
