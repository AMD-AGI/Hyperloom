intent: Ask the agent turn that chose its own work to declare its pick (which item, over which others, why now): why an iteration took the item it took was in no record.
author: named in the engine's own repository

## history

an iteration's agent turn that chose its own work declares its pick, and a turn's account line says what it was
asked. The kind ``pick`` (why this item now) is in the decisions' list since @since(decisions), and nothing asked
for one: why an iteration took the item it took was in no record. Now a turn owes what its prompt asked it to
state. A server turn and a bench turn are asked for a ``workaround``, as before. An iteration's agent turn that
chose its own work is asked for a ``pick``: the item's id as ``subject``, what it will do, what else it could have
taken (``over``), why now, and what it expects (``expects.gain_pct`` is kept as a number, also where the agent
wrote it as text). It is not asked where the harness named the work (a lane, a revisit, a due bundle, a chapter's
own turn), where the map leaves fewer than two open directions to choose among, or where a prompt profile's own
template has no place for the lines. What a turn was asked is on its account line: ``account.jsonl`` gains
``asked``, the kinds its prompt asked for, read from the prompt that was sent, so a turn started again is asked
once; a line without the key is read by the turn's label, as before. An iteration's agent turn that was asked for
no pick says why on its line (``not_asked``: ``chapter``, ``lane``, ``revisit`` or ``bundle`` where the harness
named the work, ``no choice`` or ``no map`` where there was nothing to choose among, ``template`` where the
campaign's own template has no place for the lines, ``not told`` where the harness could not tell), so a turn that
was not asked is told from a line an earlier Arbor wrote. Whether a pick is asked is the loop's to decide: where it
named the work, a form the prompt holds all the same (a host's note quotes it) asks for none, and the line keeps
the loop's reason. An iteration owes one pick, however many turns it took: where a turn's bound
(@since(turn-bound)) ends a proposing turn and the iteration goes on in the next, each of them is asked, and the
pick any of them declares is the iteration's. Where two of them each declare one, each has its line, in the order
the turns ended. Where none of them declares one, the harness writes one line, as for
a workaround (``declared: false``, with why), for the last turn that was asked; its ``subject`` is the map's ids
the row's change and findings cite. A declared ``pick`` whose ``subject`` is a map id and is none of those gets a
``deviate`` line of the harness's, which says what was worked; a change that cites more than was picked gets none.
Nothing reads a line to decide anything, as before: no verdict, cause or outcome depends on one. No row and no
event changes with this version. Of the records, the account's line gains ``asked`` and ``not_asked``, and
``decisions.jsonl`` holds lines of the kinds ``pick`` and ``deviate``, which its schema has had since
@since(decisions).

## guide

An iteration's agent turn that chose its own work is asked for a `pick` (which item, over which others, why now,
expecting what), and its line is in `decisions.jsonl` beside the iteration's outcome. The account's line says what a
turn was asked (`asked`), or why an agent turn was asked for no pick (`not_asked`). A pick the change names none of
gets a `deviate` line of the harness's. A reader of `decisions.jsonl` meets the kinds `pick` and `deviate` from
this version; a reader of `account.jsonl` two new keys. Nothing decides by them.
