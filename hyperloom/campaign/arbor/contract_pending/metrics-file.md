intent: Give a session one file of metrics, by one standard: its numbers were in a dozen files in a dozen shapes, and what an agent's turns spent was recorded nowhere.
author: named in the engine's own repository

## history

a session has one file of metrics. What a run measured about itself was in a dozen files, each in its own shape, and
what an agent's turns spent was nowhere: it was read back out of transcripts, when anyone did. A session now holds
``metrics.jsonl``, one JSON object a line (``arbor.metric/1``, arbor/metrics.py): ``at`` and ``epoch`` (when it was
written), ``name``, ``kind``, ``value``, ``unit`` and ``labels``. It is appended by whatever part of Arbor learns a
number, in both modes, under the lock rule the journal has, and nothing else is told: Arbor talks to no collector,
and whatever uploads or plots the numbers reads the file. A ``scalar`` is a fact of the run that holds or changes
rarely (a version, a model's context window): it is written when it is learned and again when it changes, and the
last record of a name and its labels wins. A ``series`` is a value per event (a turn's tokens). The units are
``tokens``, ``s``, ``bytes``, ``count``, ``pct`` (0 to 100), ``text`` (a name: the value is a string) and the
workload's own, which the record's ``unit`` then says. The labels are a closed set: ``iteration``, ``role``,
``phase``, ``chapter``, ``stage``, ``source``, ``direction``, ``area``, ``gpu``, ``model``, ``round``, ``order``; a
metric takes the ones its registry entry names, and a new label is a version, as a new kind or unit is. The record's
shape, the kinds, the units, the labels, where the file is and this rule are the contract's, under the fingerprint.
The names are not: a published name keeps its meaning, its kind and its unit, and is never removed or reused, so a
metric that changes is a new name; names are added without a contract version, and a reader passes over a name it
does not know. A new kind or unit is a version, since a reader's code branches on those. The promise is held by a
check and not by care: ``arbor/metrics_published.json`` lists every name once published with its kind, unit and
``since`` (the ``arbor.host`` version that first wrote it), and the suite fails when a listed name is gone from the
registry or differs there, or a registered name is not listed. ``python3 -m arbor metrics --names`` prints the
registry of the Arbor that is asked, so a reader learns which names it writes without a page of another version;
``docs/metrics.md`` is that list for people. The names are not the contract's vocabulary, and a launcher skill does
not cite one. Arbor's own code writes no prompt, no path, no environment value and no cost in money into a record:
tokens only. That is a rule for whoever registers a metric, not a check of the file, which takes any short string as
a label. Emitting never fails a run: a record that cannot be written is counted, and said once on the command's own
output; the lock is the journal's and, like it, has no timeout. A checkpoint keeps the file's length with the
journal's, so a fork gets it cut back to its checkpoint. ``python3 -m arbor metrics --session D [--name N]
[--json]`` reads the file and changes nothing. The first names are an agent's, per turn of every role: the tokens it
sent and received (``agent.turn.input_tokens``, ``output_tokens``, ``cache_read_tokens``,
``cache_creation_tokens``), its model calls and its starts, its seconds on the loop's clock and waiting for the
model, the largest and the last context of its own calls (a sub-agent's tokens count to the turn that started it;
its context is another's and does not), the peak as a share of the model's window, and its compactions; and, as
scalars, the SDK's and the CLI's versions, each role's model and each model's window. A turn that was started more
than once (a model that could not be reached) is one record of each, summed over its starts. A turn outside an
iteration's own (a skill conflict's merge before any) carries no ``iteration``; a trigger skill's carries its
event's. A turn's tokens are its own agent session's: the knowledge reader's model calls, which
``knowledge:search``'s ``ask`` makes in the command and outside the turn's session, are not among them, and are in
the knowledge package's own query log until the knowledge metrics register (as tokens: no cost in money is copied);
nor are the calls the evolve policy's own orchestrator makes. A model the CLI's result names with a suffix in
brackets that its messages do not carry is one model, under the messages' name. ``python3 -m arbor metrics`` is a
new command, and ``interfaces.cli`` is 18 for it. What follows in the registry, without a version: the campaign's
verdicts and gains, the map's counts, each phase's seconds, the environment, and what ``server_starts.jsonl`` and a
row's ``model_wait_s`` say today. No row, event or record changes with this version, and ``arbor usage`` is as it
was.

## guide

A session has `metrics.jsonl`: one record a line (`arbor.metric/1`: `name`, `kind`, `value`, `unit`, `labels`),
appended as Arbor learns a number; `python3 -m arbor metrics` reads it and `--names` prints the registry. The first
metrics are an agent's turn: tokens, model calls, seconds, context peak, compactions. Names are added without a
contract version and a published name never changes: pass over a name you do not know. No row, event or record
changes.
