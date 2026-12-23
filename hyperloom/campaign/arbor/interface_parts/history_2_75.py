# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host contract's own words for its versions, from 2.75 on (``arbor.host``).

What each version added, as its change said it: a part of the contract's description, which begins in
``arbor/interface.py`` and goes on from module to module, each named for the first version of its range.
``python3 -m arbor.contract number`` writes a version's paragraph here at a release, into the module of
the version's range; nothing else writes this file, and nothing reads it but a person.

2.75: what a dealt worker kept, taken for the master. ``arbor slots`` gains a fourth verb, ``addition --round N
--slot S --order-id ID`` (``arbor.slots_addition/3``): it reads the slot's workspace, changes nothing in it, and
writes under the session ``workers/<order id>/addition.patch`` (the served files' diff from the slot's base) and
``workers/<order id>/addition.json``, the record the master's integration reads (``arbor.addition/3``, its paths
relative to the session: ``order``, ``round``, ``slot``, ``base``, ``head``, ``patch``, and the workspace's config at
both ends). The addition ends at the commit the worker last kept (its session's ``kept.json``), not at wherever
its workspace was left: a worker killed inside an iteration leaves an unjudged commit there, and ``left`` (the kept
commit and the workspace's) says so on the answer and the record. A worker that kept nothing gives ``addition``:
null and no file. Refused: a slot whose last worker is alive, an order the slot was not last prepared for, a round
with no base. Given again it answers the same. The dealt order is named by its id here, ``--order-id``, and by its
file for ``prepare``, ``--order``; each verb refuses the other's flag by name. The client's ``slots`` takes
``order_id=``. From this version ``prepare`` refuses to reset a slot whose last order's addition nobody took: the
reset would lose what that worker kept, with nothing to say so. ``addition`` notes the taking in the slot's record,
also when the worker kept nothing; ``prepare --drop-last`` (``drop_last=`` in the client) says the work is dropped,
so that losing it is a decision and not the order two commands were given in. The record is not drawn among the six of a round yet: the master that reads it (``arbor master
--delivered``) is to come, and until then ``arbor run --split workers`` takes an addition in its own process.

2.76: the master takes a dealt round in. A launcher that deals a round itself (``arbor slots``, ``arbor.roles deal``,
``arbor worker``) had no way to give the round back: only one process that ran the workers (``arbor run --split
workers``) folded their reports into the master's map and integrated what they kept. Now the launcher writes the
round's deliveries, ``<session>/integrate/round-<n>/delivered.json`` (``arbor.deliveries/3``, its schema beside the
roles'), whole and with one rename, once the round's workers have ended, and starts ``python3 -m arbor master --deal
--delivered <that file>``. The file names the round, why the launcher stopped dealing it (``ended``) and, in the order
the workers ended, one delivery for each order it dealt: the order's id, the worker's ``exit`` as the launcher saw it
(``reason`` and ``code``, the code null when the worker never started), its ``report`` and its ``addition``
(``workers/<order id>/session/worker_report.json`` and ``workers/<order id>/addition.json``, paths relative to the
session, null where there is none). The launcher interprets nothing. Before any pass the master takes the round in as
the one process does: each report is folded into its map and its stretch booked as a NOTE row, in the file's order;
what the round left open is closed by the round's rule; the additions are integrated by rank, each booked once; and
the round's report answers the master's order, so the master goes on to its passes and to the next order. Only
``ended: "drained"`` closes what the round left open; any other value (``deadline``, ``handoff``, ``no_slot``,
``stopped``, or one a later launcher adds) leaves those directions open, since nobody tried them.

A delivery is final, and the same file is always right. The master keeps its own record of the intake
(``<session>/integrate/round-<n>/intake.json``, never read by a launcher): the same command with the same file after a
kill takes up where it stopped and does nothing twice, a round already taken in is said to be and the master goes on,
and the same round with another file is refused. Refused too, as a start is (``refused.json``, exit 2), before the
session is touched: a file outside the session or not of the schema, a round that is not the waiting order's, an order
that was not dealt from it in this session, and a report or an addition that is not there or names another order. An
integration that does not fit before a job's hand-off time is not begun: the run ends ``handed_off`` and the exit
record carries ``intake``, ``{round, deliveries}``, which the client's ``end`` gives too; the next start's launcher
gives the same file again before it deals anything. At the campaign's own deadline nothing comes after, so the
integration is begun with the time that is left. The NOTE row of a worker's stretch is declared now (the row's
``worker``: ``{order, ended, session, keeps, addition}``, as a dealt round has booked it all along), and on a
delivered round it also carries ``dealt`` (``{round, order}``: the round and the master's order it was dealt from),
``exit`` for a worker that left no report, and ``left`` when its workspace was left at another tree than the one it
kept. An order that was dealt from the master's order and that the deliveries do not name is no refusal, since the
master issues one order a round and the launcher deals the rest; it is said, on one NOTE row with ``undelivered``
(``{round, orders}``): nothing of such an order is folded or integrated, and its directions stay open.

A worker that left no report settles nothing: its directions stay open and its row says how it ended. A round whose
orders all came back without a report counts, as an iteration that could not be measured does, when its dealing was
not cut short (``ended`` is ``drained`` or ``no_slot``) and its workers were not stopped from outside: three such
rounds in a row end the run ``aborted`` with a new cause, ``workers_unreported``, by ``environment`` when no worker of
them ever started and by ``harness`` otherwise. A round in which no slot could be made ready (``ended: "no_slot"``
with no order at all) counts the same way, by ``environment``. It is a round's cause (``attribution.round_causes``):
on ABORTED.md and the exit record, never on a row. Otherwise a node that cannot run a worker is dealt to for as long
as the campaign has time.

2.77: a forge call that only read says so. With the default forge a rewrite's S3 reads the result its S2's campaign
left: the command runs for a few seconds and forges nothing. Its row could not tell that from a forge that worked, and
``arbor usage`` counted it as one: a session with one campaign read ``forges.ran`` 2. The forge's report may now say
``read: true`` on a call that ran no campaign (the default adapter does), and the row's ``forge`` carries it. So a
turn can come to an earlier result by two roads, which the row tells apart: ``pinned`` (the lane's: no command ran,
the turn read a pinned result an earlier iteration's forge left; it cost nothing) and ``read`` (the forge's own word:
its command ran and only read a result it already had; a few seconds, no model use). In ``arbor usage`` the three sums
of ``forges`` are of the forges that ran a campaign: a call that only read is in none of ``ran``, ``seconds`` and
``usd``, as a pinned result read and a skipped forge are in none; its seconds stay on its own iteration's ``forge``,
which gains ``read``. The count now does what its words said. The iteration estimate uses the same fact: a row whose
forge says ``read`` is no sample of a forge's iteration whatever its length, and the ten-minute rule of 2.73 stays for
rows written before the forge could say so. A call that will only read takes no wave along, and a group's member whose
call would only read is left out of a wave: neither needs a card for hours.

2.78: a round starts with its floor left, not with the reserve alone. A master that deals its map started a round
whenever the integration's reserve was left, and an order was dealt in a round on the same rule. A worker's session is
new, so its first iteration starts whatever is left of its time: dealt with little over the reserve it ran into the
reserve, or ended at once and handed its directions back; a next worker got the same end, and after two such
hand-backs the round read as drained and the master closed the directions as tried and not settled, for lack of time
and not on evidence. The floor is the reserve and one worker iteration, once the workers of this session have measured
theirs (the estimate every check that an iteration fits uses, over the ordinary iterations of the session's workers).
With none measured the iteration is a guess of an hour, and a guess holds no round back: the floor is then the reserve
alone, as before, so a first round starts as it did. ``arbor master --deal`` starts no round under the floor and ends
the campaign ``done``, its detail naming the floor, the reserve and the iteration; the one process's dealer deals no
order under it. The rule is for whoever deals: a launcher that deals reads ``bounds.workers.floor_s`` from the plan
(``arbor check --split workers``) and deals no order with less left, as ``dealing.reserve.floor`` says.
``bounds.workers`` of the plan gains ``floor_s``, ``iteration_s`` and ``iteration_from`` (``measured`` or
``default``), and ``worker_s`` is now the time a worker gets in a round that starts now: the time left less the
reserve as before, and 0 when the time left is under ``floor_s``, where it was the few minutes over the reserve that
no worker could use. ``arbor check --split workers`` warns of a session whose time left is over its reserve and under
its floor, with the three numbers and the keys that change them. In the same minor the one process's dealer deals
nothing more in a round once a worker ended for its time (under a host its ``deadline``; alone its time budget, which
its report's detail says): the round then ends as one whose time is out, and what is open stays open, as a launcher's
round does. ``arbor slots plan`` is as it was: it reads no session.

2.79: ``python3 -m arbor run --split workers`` on a campaign's own config starts the default launcher. Since 2.59
the launcher has run a campaign's own config in the default split; a master that deals its map to workers in slots
still ran in one process, which read the ``workers`` block, dealt, took the additions and integrated. The launcher
deals the same rounds through the commands of 2.70, 2.75 and 2.76, and the two were run side by side on a node from
one seeded map: the first round was the same row for row, the later rounds of the same shape. The command is now
the same run as ``python3 -m arbor launch --split workers``, with the split from the flag or from ``ARBOR_SPLIT``,
and ``arbor check --split workers`` of a campaign's own config says ``runs_under: launcher``, where 2.72 said
``process``. What keeps the one process's dealer: ``ARBOR_STANDALONE=1``, for one release as at 2.59, and a job
script's own rolling (``ARBOR_ROLL=1``). A host's config, ``--split processes`` and ``--exit-at-handover`` are as
they were, and so are the command's exit codes. What a campaign that ran with the one process's dealer now meets:
the master and each worker are a host's run in which the campaign owns its KEEPs, so what 2.59 says of the default
split holds for each of them, and the config needs a time budget (``time_budget_minutes``, a number or ``"none"``);
the session gains the launcher's folder (``<session>/launcher/``: the config Arbor runs, the launcher's record, a
log for each command, its own record of each round), each round's deliveries and the master's intake record
(2.76), a record for each addition (2.75), and ``worker.dealt`` on a worker's NOTE row; a direction whose worker
ran and left no report is held for the rest of the round and stays open for the master's next map, where the
dealer dealt it again up to the deal's limit; after a kill inside a round the next launch gives the master the
deliveries not yet taken in, waits for the workers it had started, takes their deliveries and goes on dealing,
where the dealer dealt the round again from its start; a round whose deliveries the master refused ends every
start until the file is put right or the round is dropped (``arbor launch --drop-round N``); and with a job's
hand-off time a round is not carried across a hand-over. A launcher's round deals no order with less than the
round's floor left (2.78's ``bounds.workers.floor_s``), as the dealer does. A session the one process's dealer
started is taken over as 2.57 says, and a round that was in flight there is dealt again from its start, as that
dealer would have done. What crosses on neither path yet: a KEEP a worker made in an editable package (an addition
is the workspace's diff), and a pack's kernel lane, which is off with dealt workers (2.72).

2.80: the master reads the launcher's mark on a dropped order. When a person says a round's dealt work is dropped
(``arbor launch --drop-round N``), the launcher keeps the deliveries, deals the round again and leaves
``dropped.json`` in the folder of each order of the first deal. Those orders were dealt from the master's order and
are in no delivery, so the master's ``undelivered`` note named them with the words it has for an order that was dealt
and never handed in, which is the case someone should look at; a person's decision read as a fault. The mark is now a
record that crosses (``arbor.dropped/3``, docs/schema/roles/dropped.schema.json): ``order`` (the dealt order's id, as
every file of an order's folder that the master reads says whose it is), ``round``, ``by`` (null when the launcher was
given no name) and ``at``. The master reads it when it takes the round in. The note's ``undelivered`` gains
``dropped``, the ids among ``orders`` that a person dropped, always a list, and its words tell the two apart: a
dropped order's work was set aside by a decision and is not owed; the others were dealt and never handed in. A mark
that does not validate, or that names another order or another round, is passed over and its order is said as before:
the mark is a remark on a note, and no round is refused or stopped for it. A row written before this minor has no
``dropped``.

2.81: a forge's first estimate is its own bound and one ordinary iteration. With no forged iteration measured, an
iteration that carries a forge was estimated at a fixed 180 minutes (2.73). A campaign whose forge is bounded at two
hours and whose turns took twenty minutes had both of a group's reference stages passed with 176 minutes left before
its job's hand-off time, and the lane held the wave back for the next job: by the constant it did not fit, and by its
own bound it did. The estimate is now the forge's bound (the config's ``forge.minutes``, 120 by default) and one
ordinary iteration by the session's estimate (its measured ones, else the default hour). The default hour is added
here, where the round's floor of 2.78 leaves a guessed iteration out: a forged iteration holds a turn after its forge
whether one was measured or not, so the sum without it would be short; a round's floor only decides whether to start,
and a guess must not stop a first round. ``timing.iteration_estimate.forge_first_min`` stays 180: it is that sum with
the default bound and no ordinary iteration measured, the default's case and not what a given run uses. The guide's
words for the timing table say the rule, and the plan on ``arbor check`` has the number for a config and a session:
``bounds.kernel_lane`` gains ``forge_iteration_minutes``, the estimate of an iteration that carries a forge
(``wave_minutes`` beside it is the forge's bound alone). Once a forged iteration is measured the estimate is from the
forged iterations' own lengths, as before. Every check that asks whether a forge fits uses it: the lane's rule that a
forge waits for the next job while the increments run, a host's deadline and hand-off gate, and a standalone run's
budget. A rolling job's wall has its own estimator and is not changed. Two things a second wave on the same node
showed are in this minor too. The first estimate of a forged iteration is not a guess for the gate's purpose. 2.63's
rule is that a guessed estimate refuses no start where the campaign owns its KEEPs; this estimate's larger part is a
bound the config states, so whether the forge fits before the deadline or the hand-off time has a real answer, and it
is asked: a forge that does not fit does not start, with a forged iteration measured or not. 2.63 holds as written for
every other kind of iteration. (The estimate's basis is a word in the log's line only, where it now reads "the forge's
bound and a turn" and not "default"; no record or answer carries it.) And the check asks for a forge's iteration when
a stretch whose turn is a forge's starts with the next iteration: the stretch starts after the check, so the check saw
the campaign's own map and asked for an ordinary iteration, and a wave was started with 55 minutes left, which spent
two forges' cost and kept no kernel.

2.82: an editable package crosses between the master and a slot. A dealt worker's KEEP in an editable package (the
config's ``editable_packages``: a git tree of its own in each container, beside the workspace) stayed in its slot:
the round's base and a worker's addition carried the workspace alone, so a worker measured on a tree without the
master's earlier package KEEPs, and what it kept in a package reached nobody. The ``arbor slots`` verbs now carry
each package the master tracks. ``base``: the answer (``arbor.slots_base/3``) gains ``packages``, a list of
``{name, path, tree, commit, patch}``: the package's diff from its baseline in the master's session to the head the
master last kept, and ``tree``, the baseline's tree hash, which says what the patch is against. ``prepare``: in the
slot's own tree for the package it goes back to the first commit, removes untracked files, applies the base's patch
and commits; the worker starts the package there. ``addition``: the record (``arbor.addition/3``) and the answer
(``arbor.slots_addition/3``) gain ``packages``, a list of ``{name, path, tree, base, head, patch}``, one entry for
each package the worker changed, the patch (``workers/<order id>/addition-<name>.patch``) from the commit
``prepare`` left to the head the worker's ``kept.json`` names for that tree, never to wherever the tree was left
(``left`` on the entry says so, as 2.75 does for the workspace). The lists are always written from this version,
empty when no package is tracked or changed; a record without the key is one written before it and reads as none.
An addition is one unit, its workspace part and every package's: a worker that kept nothing in the workspace and
something in a package has an addition whose ``patch`` is null, which the record now allows. A reader matches a
package by its ``name``; ``path`` is where the container that wrote the entry holds it, and an explicit slot of the
``workers`` block may say where its own container holds one (``slots[].packages``: ``{name: path}``), which the
worker's config then names. ``prepare`` refuses, before anything in the slot is reset and naming the package: a
package the slot's container does not hold; one whose tree there is not the master's (the slot's first commit and
the master's baseline have different trees: another image or wheel), since the base's patch is against the
master's; and a package with a ``rebuild`` command whose libraries could be stale. ``prepare`` builds nothing.
Built libraries are in no commit, so where they could be stale (the base changes files they are built from, by the
package's ``sources`` of 2.50 or else by suffix; or the tree's libraries are not the ones it had at the slot's first
``prepare``, an earlier order's worker having built there) every library of the tree they are built into is removed
(2.51's ``built_into`` followed), and the worker's server builds them from the base's sources at its start, as a
package builds a library that is missing. A package's ``rebuild``, where a config has one, is a line the agent is
shown: nothing in Arbor runs it, here or anywhere, so nothing would build what was removed, and the slot is
refused for that order with the ways on (state the package's ``sources`` and ``built_into`` and drop ``rebuild``;
or run that package's work without dealt workers). Which packages are tracked is as before: none where the server
is the host's own process. The master does not integrate a package's change yet, and says so: an addition whose
``packages`` is not empty is not merged and not measured, its workspace part included. The round's integration
record (``arbor.integration/3``) gives it the ``outcome`` ``not_integrated``, a new value of that enum, with the
reason and a null ``metric``; the master's session gets a NOTE row whose ``integration`` is ``{order, outcome:
"not_integrated"}``; and the directions its worker closed are marked ``unsettled`` with the reason, so the next map
may deal them again. ``not_integrated`` is written by 2.82 alone: the minor that lets the master apply a package's
patch stops writing it, and the enum keeps the value, so a record or a row written in between still validates and
reads as what it was. From this version the master's intake checks each addition a delivery names against its
schema and refuses the delivery for one that is not its record, naming the field: a field a reader does not know
is refused, never half-integrated. The one process's dealer carries the workspace alone, as before.

2.83: the base carries a package's kept tree by its content. What 2.82 got wrong: its base was each package's diff
from the session's baseline, and ``prepare`` held a slot to the baseline's tree hash. A baseline is the
container's own. In a container the session was restored into, a package's kept changes are laid as files and the
tree's first commit there, the baseline, is the image plus those files: the diff from it is empty, its tree is not
the image's, and every fresh slot was refused as "not the master's". Nobody could reach it at 2.82, since a dealing
master gets a package KEEP only from an integration, which is the next minor; with that minor a dealt campaign that
goes from job to job would have stopped dealing after its first hand-over once one package KEEP existed. A tree
hash says a tree's content and is the same in every container, so the base now carries the tree the master last
kept. A base's package entry gains ``image`` (the id of the image the master's container runs; null where the
server is not in a container), ``kept_tree`` (the tree hash of ``commit``), ``archive`` (the absolute path of a
tar of the package's tracked files at ``commit``, ``<session>/integrate/packages/<name>-<kept_tree>.tar``) and
``files`` (their listing beside it: each file's mode and content hash, as ``git ls-tree -r`` prints it). The tar
is the package's tracked sources, not its libraries, and is written once for a kept tree: every round's base whose
kept tree it is names the same file. ``prepare`` puts the slot's tree for the package back at its first commit,
replaces its tracked files by the archive's, commits, and checks that the slot's tree is ``kept_tree``; a slot
where it is not is refused for the order. Before anything is reset it compares the slot's own listing at its
first commit with ``files``, which says what the base changes against the image and feeds the library rule and the
``rebuild`` refusal of 2.82 unchanged. ``prepare`` no longer compares ``tree`` with the slot's first commit. It
holds the slot to the master's ``image`` instead, refusing a slot whose container runs another (not checked where
either is null): the package's files are the master's by content whatever the image, and what is not in the tree
is not (the built libraries the slot starts from, the framework, the wheels), so a worker on another image is
another arm. ``tree``, ``commit`` and ``patch`` stay on the entry with the meaning 2.82 gave them, and stop being
useful where the session was restored: ``tree`` then holds the restored KEEPs and ``patch`` may be empty; a reader
takes ``kept_tree`` and the archive. A base written by 2.82, whose entries have no ``archive``, is prepared the
2.82 way. An addition's package entry gains ``base_tree``, the tree hash of the commit the worker started the
package at (``base``): it is the round's ``kept_tree`` for the package, in any container, and it is what the
master is to hold an entry to (against this round's base record, not against its own baseline as it stands, which
is another commit after a kill, a restore or a fork). The five fields are optional in the schemas and always
written from this version. The addition's patches, ``left``, the guard and the verbs' flags are as they were.

2.84: the master integrates a dealt worker's change to an editable package. Since 2.82 an addition carries each
package's patch, and the master did not apply it: such an addition was not measured at all. Now an addition is one
unit in the integration. Its workspace's patch and every package's are merged three-way, each in its own tree; if any
one does not apply, the whole addition is a ``conflict``, nothing of it stays in any tree, and the entry's
``conflict`` names the package (``tree``; absent when it was the workspace's). The A/B's arms are every tree the
server runs: the base arm has each package at the commit it stood on, the kept point, with the libraries built from
it, and the candidate arm has the addition's commits, whose libraries the package builds once at that arm's first
start (the round end's A/B has switched packages this way since it could; the integration's A/B now names both arms'
commits). A keep leaves what a KEEP's own pass leaves: a commit in the workspace and in each package's tree it
touched; the session's kept record moved to those commits, so a restore and the next round's base take the trees with
the keep; the session's captured package files (``landed_packages``) taken again at that keep, so the next container
has the change (a kill between the two leaves the trees and the kept record at the keep and the captured files one
keep behind; the same deliveries given again take the round up, and the keep's record and capture are done again
then); and the libraries built from the sources it changed removed, so the next server builds them from the kept
sources. If they cannot be removed the keep is not completed: the addition is taken off every tree again, its entry's
``outcome`` is null with the reason, and the run stops as it does when a tree cannot be put back (the record's
``restore_failed``), since any later server would load that package's earlier libraries. On a drop every tree and its
libraries are as they were. The integration record's entry gains ``packages`` for a merged addition: ``{name, path,
before, commit}`` for each tree. The base arm of the next addition is the tree with what was kept before it, libraries
included. What ``not_integrated`` means changes with this, and 2.82's sentence is corrected: 2.82 said the value was
written by that minor alone; it is written from 2.84 for an addition the master cannot integrate at all, which is the
same state (nothing of it was applied or measured, and nothing is at fault in a measurement) reached by fewer cases.
The entry then says which in a word a script can count, ``because``, with the ``package`` it is about, and the NOTE
row's ``integration`` carries the same two: ``no_builder``, the package has a ``rebuild`` command and the change
touches what its libraries are built from, which nothing in Arbor runs, so the candidate arm would be measured on the
kept libraries; ``other_tree``, the change starts from another tree than this round's kept tree for the package (the
entry's ``base_tree`` against the round's base record's ``kept_tree``, both tree hashes and the same in any
container): it was made against another base than this round's; ``untracked``, the master's config tracks no such
package, so the master's and the slot's configs disagree about which packages there are; ``unchecked``, the addition's
record has no ``base_tree`` or the round's base record no ``kept_tree`` (one written before 2.83), so nothing holds
the change to this round's base: a merge that applies is no proof of the base it was made against, and a kept patch is
not taken back by a later round. The row's ``integration`` is now among the session's row words, with its fields and
the rows that carry it; it has been on rows since the one process integrated, and only paragraphs named it. The reason
says what a person does next. An entry or a row written by 2.82 or 2.83 has neither word and reads as it did. What a
removal costs is the package's own build of what the server's launch imports of it, at that server's next start and
inside that start's bound. What is imported is the launch's to say, its environment as much as its flags: a launch
that imports nothing of the package builds nothing, and one that imports it builds what the import needs, whether or
not the campaign's flags use it. A package whose build needs longer than that bound makes the server look as if it did
not come up: give the start a longer one (``server_boot_s``; under a host the server phase's minutes). It has been
seen for launches that import one module of a package and several, the second as a candidate arm's first start in an
integration's A/B. A package that cannot build what is missing has not been met: the removal, here and when a slot is
prepared, and the A/B's arms assume it can. A campaign reads it in the A/B's results, each arm's ``boot_s``, and in
the summary's ``arms``, which names the library trees an arm built anew.

2.85: a model that refuses the agent, and a rate limit. A turn whose start cannot reach its model (no connection, a
5xx, an overloaded API) is started again within the turn for up to 15 minutes (``ARBOR_AGENT_CONNECT_WAIT_S``), and
any 4xx was not: three iterations whose agent's gateway answered 403 for a network rule were booked minutes apart with
the cause ``agent_failed``, and the run ended ``aborted``, ``broken``, as if the harness had failed, though the same
command would have gone on once the gateway let it in. Two things change. A 429 (a rate limit, as the CLI words it:
``API Error: 429``; a gateway's own text for one is not matched) is waited for as a 5xx is, on the same bound. And a
401 or a 403 before the turn's first word is the model refusing the agent: the turn is started again for up to 2
minutes (``ARBOR_AGENT_REFUSED_WAIT_S``, a bound of its own within the turn: 30, 60 and 30 s), and the iteration is
then not measured with the cause ``agent_unreachable``, by ``agent``, as an outage's is. With the bound at 0 nothing
is waited and the cause and the end are the same: 0 does not bring back the earlier behaviour. So three in a row end
the run ``unreachable``, resumable (exit 3 under a host and under ``arbor launch``, 0 under ``arbor run``), and
ABORTED.md says the model refused the agent, with the CLI's own line. A dossier's, a map's and a round end's turns are
their iteration's own, so one that is refused ends the same way; a trigger skill's turn, which is no iteration's,
waits the same bounds, and its failure is recorded and ends nothing, as before. ``agent_unreachable`` therefore means
the model was out of reach for the turn: no answer, or an answer that refuses. Arbor cannot tell a key that will never
work from a rule that lifts in an hour, so a key that stays refused reads as an outage: each run ends after about 6
minutes of waiting, a host that resumes it does so until its own limit, and Arbor's launcher starts the command again
at most its ``--restarts`` times (3). The refusal is read in the error's own words and the CLI's error results, never
in the CLI's stderr, which carries notices a healthy turn prints too; a 401 or 403 after the turn has said a word is a
failed turn as before (``agent_failed``). A row gains ``model_wait_s``: the seconds its iteration's agent turns waited
before starting again, for a model out of reach in either way (the connection's waits and the refusal's alike), on any
row, a measured one too; absent when none.

2.86: a guard's band against the root's own spread. A band guard holds one reading of the candidate against one of the
kept tree at a fixed ``band_pct``, and a broken guard is a REVERT that nothing reads again. On a metric whose readings
of one tree differ by more than that band, a change that does nothing is reverted by chance, and nothing said so: a
campaign read it as its changes regressing. The root baseline now reads each band guard's metric beside the gated one:
over its screens when the campaign asks for a measured bar (``bar``), each on a server of its own as the gate reads a
candidate, and otherwise over its replays on one server when there are two or more, which read tighter, so a band
under their spread is under the screens' too. ``<session>/noise.json`` gains ``guards``, ``{metric: {readings,
spread_pct, band_pct, under}}``, the spread being the bar's own measure, (max - min) / mean; ``under`` says the band is
narrower than the spread. For each guard that is under, the start says so in a WARNING at the root baseline, and the
plan's ``bounds.bar.measured`` gains ``guards_under``, ``{metric: {band_pct, spread_pct}}``, absent when none is,
judged against the guards as the campaign states them now, so a band raised since the screens leaves it. A cap
(``max_pct``) has no band and is not there. A guard the gate judges on the requests both runs completed reads tighter
than these raw readings, and the warning says so. No verdict changes: a guard's band is the pack's or the host's to
set, and Arbor does not move it. Without a measured bar there is no ``noise.json``; the warning is the record, with the
root baseline's note in the session.

2.87: a change left in a submodule's content ends the run, with a cause of its own. An editable package that is a git
clone may hold submodules, and no commit of the package holds a submodule's content: Arbor can neither keep a change
there nor take it out. Such an iteration first failed its commit and read as the harness's error; counted as no change
of the tree, it would read as an agent that changed nothing while its edit stayed in the tree, under every later
server, credited to whatever was measured next. Now, after the proposing turn, a submodule of an editable tree that
holds other content than Arbor recorded gives the iteration the cause ``change_uncarried``, by ``undetermined``:
nothing is committed, persisted or benched, the row says NO_CANDIDATE and carries ``submodules`` (``[{tree, submodule,
change, files}]``: ``change`` is ``edited`` when it already differed from its commit and differs otherwise now,
``new`` when it was its commit's; ``files``, up to eight of the files that differ), and the run ends at that
iteration, ``aborted``, its unmeasured streak held, as it does when a tree cannot be put back. The exit record is an
aborted run's as it is for any stop of this kind: ``broken``, not resumable, with its ``cause`` and ``by``. What the
turn left in the workspace and the trees themselves goes back with the kept tree. The stop has its own way back, so
the exit record's ``clearable`` is false and a ``clear`` message is refused: a person puts the submodule back as it
was and removes what was built from it; the next start sets the stop aside once no submodule holds other content than
recorded, and ends again at once while one does. A campaign that means to work in such a library gives it a checkout
of its own that no outer repository tracks as a submodule, named as an editable package; naming the tracked
submodule's directory as a package does not do it (each commit there moves the outer tree's pointer, and the outer
tree then reads as changed at every iteration), and tracking a submodule's content as a tree is not built. A restart
does not accept the content: while a run is stopped this way the start keeps the record it stopped with, in a new
container too. The look counts a submodule's tracked files and the untracked files a build does not leave (objects,
libraries, bytecode are passed over); a build's output of another kind reads as a change, and ABORTED.md names the
files so that the list can be extended. The blame is ``undetermined`` because the look is taken after the proposing
turn only: what that turn left and what a server's build or another turn left since the last look are found together
and read the same. It can say ``agent`` once a look before the turn tells them apart. The iteration's prompt tells the
agent that a submodule of an editable package is no place for a change. A person who changes a submodule's content on
purpose between two starts has it accepted only by making it the submodule's commit, or in a new container. A slot
whose worker ended on this cause still holds the content, and what a launcher does with that slot is not settled by
this minor. Under a host that owns the trees nothing of this runs.

2.88: a slot that does not hold a package's submodules as the master does is refused. A dealt worker's session is new
for each order while its slot's container stays. Content a worker left in a submodule of an editable package (2.87
ends that worker's run on it, and the content stays where it is) was taken by the next worker's start for content the
image shipped, and that worker was measured with it. A base's package entry (``arbor slots base``) gains
``submodules``: what the master's last start recorded of the submodules of the package's repository, ``{path from the
repository's top: fingerprint}`` for each whose own content differs from its commit, {} when none does, and null where
the master's record says nothing (its last start was before 2.87). A fingerprint is of content alone, so it is the
same in any container that holds the same. Before anything is reset, ``arbor slots prepare`` looks at the slot's own
tree for the package the same way and refuses the slot for the order when the two differ, in either direction:
content the master's tree does not hold (an earlier order's worker's, or another image's), or a submodule that is its
commit's where the master's holds what the image shipped. The refusal names the package, the submodule and up to eight
of the files that differ. A slot whose tree cannot be looked at is refused as well: it is not known to be clean.
Nothing puts a submodule back, since its content is in no commit and what the image shipped there would go with it:
the slot's container is started again from the master's image, or, where the master's tree was prepared in a way the
slot's was not (a preparation that commits the shipped state inside each submodule, say), the slot's tree is prepared
the same way. Arbor starts no container: a person does, or the site's own script, and the slot is refused at every
order until then. A launcher that deals does what it does with any refused ``prepare``: the order is not the round's,
and its directions are free for another slot; a round whose every slot is refused ends as a round with no slot does
(``no_slot``). With null nothing is compared. The look counts what 2.87's does, so a build's output of a kind it does not pass over refuses the slot from
its second order on, and the refusal's files say which. The field is optional in the schema and always written from
this version. The record a base carries is the master's last start's. A master's own tree is looked at again only
after a proposing turn of its own (2.87), and a master that deals and integrates runs none: what a server's build
leaves in a submodule appears in the master's tree and in the slots alike, and only the slots are looked at.

2.89: a bench that divided by another GPU count than the server ran on is not booked. A bench that reports per-GPU
figures divides by a GPU count it takes from its own settings (the AgentX bench: ``TP`` in the config's
``server_env``), and an iteration's bench reads the config's ``server_env``, never the workspace's live config, so a
change to the launch does not reach it. A launch moved from TP4 to TP8 was benched with a divisor of 4: twice its
throughput per GPU, a real loss booked as a gain. Nothing compared the two, and the one step that held both numbers
(the scope's refinement from the bench's output) replaced the launch's with the bench's. Now the tensor-parallel size
of record is the served launch's: the live process's own flags when the arm check read it, else the flags the launch
is built from, then the config's ``tp``. A bench whose output reports another (``tp``, or ``tensor_parallel_size``) is
not booked: the iteration is NOT_MEASURED with the new cause ``bench_divisor``, by ``harness``, before its correctness
check; it counts on the unmeasured streak and its change goes to the revisit, as the other causes do that say the
number is not this candidate's. The row carries ``divisor``, ``{served, bench, from}``: the two sizes, and where the
served one was read (``process`` or ``launch``). The row's ``scope.tp`` is the served size from now on, also on a row
that is booked; it was the bench's. The same reading is refused elsewhere: an A/B's arm whose bench says another size
than that arm's start recorded ends the A/B ``incomplete`` with the reason, at a round end and at an integration
alike, and its summary says ``cause: "bench_divisor"`` beside the reason, as the failed row in ``results.jsonl`` does,
so that a script can count it apart from a server that did not start, and a root baseline's replay is not taken, so
the root is not measured and says why. Such an A/B is not tried again: the config is what is off, so a round end
stops at the first with the reason, and an integration books the round's later additions unmeasured, saying
why, without booting them. Not checked: a bench that reports no size (absent or 0), a launch that names
none (the framework's default is not guessed at), a launch that names a data-parallel size other than 1 (its cards
are more than its tensor-parallel size, so a bench that reports them is right), and a host's own bench command,
whose report carries what ``bench_read`` maps. What follows for a campaign: with a bench that takes its count from the config, a change of the
tensor-parallel size cannot be measured until the bench's count follows the launch, by its setting or by a bench that
reads it from the server; and a config whose bench setting and launch disagree from the start measures nothing until
they agree, where before every figure was off by the same factor. Three such iterations in a row end the run by the
unmeasured streak, as any three unmeasured ones do: ABORTED.md names the cause and its last reason, which is the
sentence with the two sizes, so it is not read as a harness that broke. Where the config already shows the
disagreement, nothing needs to boot to say it: when the launch names a size and the bench script reads its GPU count
from ``NUM_GPUS`` or ``TP`` in the config's ``server_env`` (or from its own default when the config sets neither), a
start and ``arbor check`` give a warning that names the key to set (none for a launch that names a data-parallel size,
whose cards are not its tensor-parallel size). The script is read where the bench runs: in the config's container
when it answers, else on the host. The key is the campaign's own config's, set before the run: the agent cannot
set it. It is a warning and not a refusal, since it rests on reading the bench
script's own variables; the reading is what refuses. A bench that reports no size is said once in the log, with the
launch's. The cards themselves stay the campaign's for its whole life (``gpu_ids``): the live config does not move
them.

2.90: an invocation record says who ran the command, and a command that steers a run writes one. People run Arbor
themselves, through their own coding agents, from a scheduler's job and under a host; a record said how a command was
asked for and what started it, and of who asked only what a campaign's start said (``launch.launcher``), which under
the default launcher is the launcher itself for every command it starts. Every record now carries ``caller``
(arbor/caller.py): ``user`` (the login name), ``host`` (the machine, as the process sees it), ``cwd``, ``tty``
(whether its input is a terminal), ``agent`` (a coding agent whose shell it is, from the variables it sets, else
null), ``job`` (a scheduler's job id, else null), ``parents`` (the names of the processes above it, nearest first:
a shell, then what ran the shell) and ``named`` (what the caller says of itself, the environment's
``ARBOR_CALLER``, cut at 200 characters, else null). A process above is given by its command's name alone, never an
argument, and no environment value is recorded but a job's id and ``named``: a command line and an environment can
hold a key, and the record is copied to where campaigns are shared: ``user``, ``host`` and ``cwd`` travel with it,
and a site that shares a session's records outside itself drops them there. ``user`` is the account database's name
for the user id, not the environment's. A name in ``parents`` is the kernel's for the process, which a process can
set for itself; of a chain longer than eight, the five nearest and the three topmost are kept, with ``...`` between.
``caller`` is read with its neighbours: no
terminal is not an agent, since a job and a host have none either; under a host the processes above are the host's,
in a job the scheduler's, and inside a container ``host`` is the container's name. A null ``agent`` is not proof
that none ran the command: the list of agents is short, and ``parents`` names what did. A command that steers a run
and starts none now writes a record of its own, numbered with the others, once it has done what it was asked:
``send``, ``pause`` (and its ``--cancel`` when a pause was waiting), ``restore``, ``checkpoint create`` and
``checkpoint fork`` (in the fork's session: a fork reads its source and writes nothing there), ``review approve`` and
``review reject``, ``conflicts pick`` and ``conflicts merge``, and ``repin``. A steering record's ``from_payload``
counts its own payload alone, not that of a run whose callback or agent typed it. What it
did was already recorded (the message, ``review.json``, the pause, the journal's entries); who ran it, from where
and through what, was not. A steering command that is refused, or fails before it has changed anything, writes
none: the records are what was done, not every attempt. One failure after the act is recorded: a ``restore`` that
laid its checkpoint and then found the tree differ from it exits 1, and its record is there, since the workspace
is no longer what it was. A ``restore`` or a ``checkpoint fork`` that fails part-way is not recorded, though it may
have changed the workspace (a ``restore --force`` that reset it, and whose patch then did not apply): its failure
is in the command's own output alone. Writing one never fails the command: where the record cannot be written (a session on
storage the caller may not write to), the command acts as before and says that its record was not written.
``invocation.json`` stays the copy of the last command that starts work, as before: a steering command's record does
not replace it. A command that only reads (``status``, ``check``, ``usage``, a
``show``, a ``list``) writes none. A record's number is reserved by itself, apart from the command's name, so a
steering command and a run's own command that start at once never share one: an empty file ``.NNNN`` beside the
records holds each number, and a command that dies between the reservation and its record leaves the number unused. ``launch.launcher`` is unchanged, and reads the same
variables. The key is on every record from this version and absent on one written before; a reader takes a missing
``caller`` for "not recorded".

2.91: with a forge, a rewrite the kernel lane has started is not paced. ``kernel_lane_every`` (2.48) is the iterations
on increments between the lane's stretches, and with a forge (2.73) and a group (2.74) each round of a group was a
stretch that had to become due by it. A forged rewrite so waited three times: before its wave, before the read of what
the forge left, and before its tree stage once past S3. That is three cadences of increments between a reference stage
and a kernel in the tree, two of them with the forged kernel finished and unread. A forge is hours on the campaign's
cards, and what it leaves is worth nothing until it is read and served. Now, where a forge does the lane's S2 and S3
(``kernel_forge: auto``), a rewrite the lane has started is due at once while it gets on: its group's next round
follows the round before, and once the forge's stages are behind it its own stretch starts at once (past S3 it runs
until its items are judged, as since 2.68). The increments wait while a forged rewrite is on its way to the tree, and
with them the round end and the map's update; they run when no rewrite is ready, when a forge does not fit before a
host's time bound (2.74), and when a revisit is armed. It has a bound: a rewrite whose last two lane iterations
closed no item is paced by the cadence again until one closes, and a group's round opens at once only while a member
gets on. An item stays open when a turn declares no stage, when a pass is refused, and when a forged kernel fails its
gate, and each can repeat. The count is kept on the map's rewrite as ``lane_state.idle``; ``lane_state`` is the
harness's own, and no host reads it. A rewrite whose stage went back to the agent (two forges of it left nothing to judge,
2.73) is paced too, as without a forge: it designs a kernel over many turns. A rewrite's first turn is not paced, as
before: it is due in the round its plan was written. With a forge, ``kernel_lane_iterations`` is so the length of one
stretch before S3, not the lane's share of the run. Without a forge nothing changes. ``arbor check`` says it in data:
``bounds.kernel_lane`` gains ``started``, what holds for a rewrite the lane has started, wherever the lane is on:
``at_once`` with a forge, ``paced`` without one, where ``every`` paces every stretch that is not in progress (as it
does, with a forge, for a rewrite whose stage went back to the agent and for one that closed nothing in two turns).
A plan without the field is an earlier Arbor's. ``every`` and ``iterations`` keep their names and values. A start's
line on the lane, the plan's text and the map's brief say it too.

2.92: a kernel lane's rewrite whose served kernel is faster and under the bar is not killed. A lane's booked
stage (S5, and AB in an upstream lane) closes from the campaign's own verdicts: a booked KEEP that cites it passes it, and ``attempts`` REVERTs
closed it ``killed``, whatever they showed. A kernel that was correct, in the tree behind its switch, and read above
the kept tree's every time it was served, by less than the campaign's bar, so ended with the kernels that lost, and
nothing served it again; several changes of that size can add up to the bar, which is what the sub-floor bundle is
for (``subfloor_bundle_pct``). Three things change. A REVERT row gains ``under_bar``, ``{delta_pct, bar_pct,
band_pct}``, when the metric rule alone reverted a claim that needs the bar on a reading above the kept tree's with
no objection from the second axis: the reading, the bar and the noise band, all in %. It says that the reading was
above the kept tree's and under the bar, and no more: whether the change is faster beyond the noise is ``delta_pct``
against ``band_pct``. A row can hold both it and ``inconclusive`` (a reading close under the bar); a reading below
the kept tree's, a wrong answer and a guard give none. A booked
stage whose attempts are used up, every one of them such a row, closes ``below_floor`` and not ``killed``, with the
readings in its evidence (``under_bar``, and ``band_pct``, the widest band those rows named); if any attempt was
not one, it is ``killed`` as before. And the rewrite
then closes ``below_floor`` on the campaign's map (it was ``killed`` for every stage that did not pass), and
``<session>/kernel_lane/<rewrite id>.json`` says the same status. Where the campaign keeps a bundle it joins it:
an entry in ``<session>/subfloor.json`` under the rewrite's id, with the mean of its served readings as its
``speed_pct``, ``measured: true`` (the harness measured it; an agent's ``SUBFLOOR`` line is an estimate), and what
ships: its kernel in the tree behind the switch its tree stage kept, to be served with the switch on. It joins
only when that mean is outside the noise band (above ``band_pct``). A mean inside the band is not a gain the campaign
measured, and a bundle that added such readings up would be due on noise: the rewrite still closes ``below_floor``,
files no entry, and its ``why`` says that it stays out. A stage whose rows named no band is not shown to be outside
one, and stays out the same way; the gate names a band on every such row, so only a row it did not write gets
there. The bundle's own rules are unchanged: it is due when its open entries add up
to the knob, and the iteration that serves it names the ids it carries. Where the campaign keeps no bundle the
rewrite's ``why`` says that it ends there. A stage's ``below_floor`` from its own stop rule (a gap under the gate,
with nothing served) still closes the rewrite ``killed``, as it did: it has no served reading to bring.

A reading close under the bar is ``inconclusive`` too, and the gate queues its change for a second sample
while the lane's stage counts the REVERT at once, so a rewrite can join on a sample the gate says settles nothing.
Its entry follows the second sample when it comes: kept, the change is in the kept tree, the entry closes ``kept``
and the rewrite is ``done`` on the map; reverted, the two samples' mean replaces that reading, and the entry closes
``out`` when its mean is then inside the noise band or a reading is not above the kept tree's. Neither ``kept`` nor
``out`` counts toward the bundle being due.

``<session>/subfloor.json`` is declared with this minor, in the session's records; the file is as old as the knob.
It holds ``entries`` and ``served_at``, the iteration that last served the bundle. An entry: ``id`` (the
direction's), ``status`` (``open``, then ``served``; for a measured entry also ``kept`` or ``out``, with ``why``),
``iteration`` (when it joined), ``ts``, ``speed_pct``, ``mib_per_gpu`` and ``mem_pct`` (the memory it frees per GPU
and what that is priced at; 0 where memory is not counted), ``estimate_pct`` (speed plus memory, which is what the
bundle adds up), ``ships``, ``basis``, ``served_at`` once it was served, and ``measured: true`` on an entry the
harness filed, which an agent's does not have. A measured entry also holds ``iterations`` and ``readings`` (the
served attempts its ``speed_pct`` is the mean of, each in %) and ``band_pct``, the noise band they were taken
against.

What a reader meets: one that counts ``killed`` rewrites sees fewer, and ``below_floor`` is a new status for a
rewrite the lane closes, on the map and in ``<session>/kernel_lane/<rewrite id>.json``. The lane closed a rewrite
``done`` or ``killed`` until now; the value is one a direction already takes.

2.93: every start records the host it ran on and how it was tuned, in ``platform.json``: the CPU, SMT, sockets, NUMA
nodes and NPS, the cpufreq governor, boost and the kernel. Its ``wanted`` names each way the host is not configured as
a benchmark wants it, and the log says so. Nothing is refused on it: a campaign on a de-tuned node still measures
something, and the record is what makes the question answerable afterwards.

2.94: a kernel lane's booked stage that is stopped after it was served under the bar closes ``below_floor``. Since
2.92 a booked stage (S5, and AB in an upstream lane) whose attempts are used up, every one a reading above the kept
tree's and under the bar, closes ``below_floor`` and its rewrite joins the sub-floor bundle. A plan may give the
stage more attempts than one reading needs: when the first is too far under the bar for another to reach it, a turn
spends no second attempt and declares the stage stopped, and a stop closed the item ``killed`` whatever had been
served, and the rewrite with it. Now a stop of a booked stage, when every attempt before it was such a reading (at
least one), closes the item ``below_floor`` with the same evidence as after a last attempt (``under_bar``,
``band_pct``, and ``iterations``, the served attempts) plus ``stopped``, the stop's own iteration. The rewrite then
closes ``below_floor`` and joins the bundle by 2.92's rules, the noise band's included; with one reading its entry
says so. A stop with nothing served before it, or after an attempt that did not read above the kept tree's, closes
as it did: the stop rule's own status, ``killed`` unless the plan says another. The program's line for a booked
stage says what a served kernel under the bar comes to, and that a stop is how the stage is given up after one.

2.95: the knowledge search says where a call was made, and budgets each chapter by itself. The search's log
(``<session>/knowledge/queries.jsonl``, one call a line) is declared with this minor, in the session's records; the
file is as old as the search. A campaign that searched showed what the log could not say: a call carried its
iteration's number alone, and the dossier's chapters all run under one. Each line now names the ``chapter`` the call
was made from (a run skill's own, as ``map.measure``; an iteration's, as ``iterate``) and the ``turn`` (its label),
and a ``find`` and a ``get`` say the ``seconds`` they took, as an ``ask`` did. A call that failed before it returned
anything (a citation that names no page, a source that is not the campaign's) is a line too, with ``failed`` and
``error``: until now only the turn that made it knew. Such a line counts toward no budget, and is no call on the
row's ``used.knowledge``. The budget (``knowledge.budget``, by default 12 ``find``, 6 ``get`` and 4 ``ask``) was an
iteration's: it is now also a chapter's own within the iteration, so each of the dossier's chapters, which run as
one iteration, each in a turn of its own, has the budget to itself; one budget for all of them was spent by the first
chapter that searched, and the others were refused. An ordinary iteration has one chapter and is budgeted as before.
A refusal names the chapter. A line with no ``chapter`` (an earlier Arbor's, or a call made by hand in a session)
counts for a call that names none. A run skill may say that its turn owes a knowledge lookup
(``metadata.arbor.lookups: owed``; the dossier's measure skill does, since its page on kernel usage says what could
run instead). Where the campaign loads the search for that chapter, the skill's brief says so, with the chapter's
budget, and the skill's record (``<session>/runs/<skill>.json``, declared with this minor too) gains ``lookups``:
``{owed, calls, cited, state}``, the calls the search logged for the chapter, how many citations in the skill's files
name a page one of those calls returned, and ``paid`` (a call and such a citation) or ``unpaid``. An unpaid debt is
said in the record and in the turn's summary and stops nothing: a chapter's turn is long, and a kernel lane's rule,
where an unpaid lookup refuses the attempt, would run it again for one lookup. ``knowledge.lookups: "off"`` and
``skills_owed: false`` turn the debt off, as they do a lane's. A lane's stage is not on a call's line: the call is
made before its turn declares a stage, and the lane's record, where an attempt names its iteration, joins the two.
"""
