intent: Keep what an agent said in each turn as a record of the session: its reasons were only in its transcript, outside the session, and an audit could not find them.
author: named in the engine's own repository

## history

a session keeps what its agents said. A turn's text was parsed for its tagged lines and dropped; what the lines do
not say stayed in the agent's own transcript, outside the session: why a critic upheld a result, what a server turn
worked around, why this item was taken now. A session now holds ``account.jsonl``, one JSON object a turn
(``arbor.account/1``, arbor/account.py), written when the turn ends, however it ends, in both modes and under the
lock rule the journal has: ``at`` and ``epoch`` (its end), ``started`` and ``seconds``, ``turn`` (its label:
``agent``, ``critic``, ``server``, ``bench``, a run skill's ``run:<skill>``, a trigger skill's), ``iteration`` (null
for a turn outside one), ``model``, ``starts`` (a turn started again because its model could not be reached is one
line), ``sessions`` (the agent's own session id of each start, which names its transcript), ``ended`` (``done``,
with ``by: "harness"`` when the harness ended the turn itself once its work was done, as it ends a bench turn whose
output is written; ``cut`` when a time bound or a stop ended it; ``error`` with ``error``), ``blocks`` (every text
block the agent said, in order and whole: ``{at, text}``, with ``sub: true`` for a block a sub-agent of the turn
said; a sub-agent's blocks are those the SDK's stream showed, and of one that runs in the background it does not
show every message), ``chars`` and ``tool_calls`` (the turn's own, counted). The record holds the agent's words and
nothing of its tools: no input, no result, no prompt; the model's reasoning is not in it either, and a thinking
block the agent's SDK shows is passed over. A credential-shaped value is taken out of a block before the line is
written, and ``redacted`` names
its kind. A turn that said more than two million characters keeps its first and its last block whole, and each other
block says its ``chars`` in place of its text (``left_out`` is their sum). Nothing chooses among the blocks: the
record is all the agent said, so that a reader who asks why finds the sentence without the transcript. A line that
cannot be written is said once and fails nothing. No row, event or other record changes with this version; a session
of an earlier Arbor has no such file, and a reader takes a missing line for not recorded.

## guide

A session has `account.jsonl`: one line a turn (`arbor.account/1`) with every text block the agent said in it, whole
and in order (`blocks`), the turn's label, iteration, model and how it ended (`done`, `cut`, `error`). It holds
nothing of the agent's tools. Read it to show why a turn did what it did; take a missing line for a turn of an older
Arbor. No row, event or other record changes.
