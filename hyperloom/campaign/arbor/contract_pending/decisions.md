intent: Keep the choices an agent declares, one line each, beside what came of them: what a measuring turn worked around was said in passing and recorded nowhere a reader could list.
author: named in the engine's own repository

## history

a session keeps the choices its agents declare, beside what came of them. The account (@since(turn-account)) holds
all an agent said; most of it is narration, and a reader who asks one thing of every iteration (what did the server
turn work around?) should not have to read it all. An agent declares a choice with a line of its own in its text,
``CHOICE:`` and one JSON object with a ``kind`` and a ``chose``, and optionally ``subject``, ``over`` (``[{option,
why_not}]``), ``because``, ``evidence`` and ``expects``. An optional key is kept in the type the record's schema
gives it (one string of evidence is a list of one), or left out where it cannot be. The harness reads the lines from
the account's blocks, the main agent's, so every turn is read the same way, also one that handed the loop no text (a
turn that was cut, a bench turn the harness ended); once a pass, after its rows are saved, it writes
``decisions.jsonl``, one JSON object a decision (``arbor.decision/1``, arbor/decisions.py): ``at``, ``iteration``,
``turn``, ``kind``, what was declared, ``declared`` (true for the agent's own line) and ``outcome`` (the saved row's
``verdict``, ``cause`` and ``metric``). The kinds are ``workaround`` (what a measuring turn changed in how the
server starts or is waited for, or how the bench runs, beyond what it was given), ``pick`` (why this item now),
``deviate`` (a departure from an instruction, a plan or the map's order) and ``verdict``. In this version a server
turn and a bench turn owe a ``workaround``, which their prompts ask for in two lines (``"chose": "none"`` when
nothing was changed); one that declares none gets a line the harness writes, ``declared: false`` with ``why: "none
given"``, that it wrote a line that did not parse, or why it had no chance to (the harness ended the turn, or the
turn was cut). Only an iteration's verdict row has lines (a row that takes back an earlier KEEP is none), and a row
is known by its iteration and its own time (``row_ts``): an iteration run again after a restore in place is another
row, with lines of its own from the turns of its own window. A ``verdict`` line is the harness's and only points:
where the row says what the critic decided (its ``critic`` key, when this Arbor has it), the line says the decision
and names the row's key (``row``), and copies no reason, so the row is the one source. Nothing reads a line to
decide anything: no verdict, cause or outcome depends on one; a line that does not parse, or names a kind this
version lacks, is written nowhere and stays text in the account. A row's lines are written once: where a pass's rows
are saved, and at a command's end for a row no pass follows. A command that a SIGTERM ends books nothing in the
signal's handler, where its exit record is first written, and books once the pass it cut has unwound and the record
is written again: the cut pass's row has its lines when the command ends. A checkpoint keeps the file's length, as
it keeps the account's, and a fork cuts both back. The kinds are a closed list at a version, and a reader passes
over one it does not know. No row, event or other record changes with this version.

## guide

A session has `decisions.jsonl`: one line a choice an agent declared (`arbor.decision/1`: `kind`, `chose`,
`because`, `declared`, `outcome`). A server and a bench turn declare what they worked around, or `none`; a line with
`declared: false` is the harness's, for a turn that said nothing. Show them beside an iteration's row: a line
belongs to the row with its `iteration` and its `row_ts` (an iteration run again after a restore in place is another
row, and the first run's lines stay in the file). Pass over a kind you do not know. Nothing decides by them.
