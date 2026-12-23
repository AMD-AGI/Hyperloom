# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host contract's own words for its versions, from 2.50 on (``arbor.host``).

What each version added, as its change said it: a part of the contract's description, which begins in
``arbor/interface.py`` and goes on from module to module, each named for the first version of its range.
``python3 -m arbor.contract number`` writes a version's paragraph here at a release, into the module of
the version's range; nothing else writes this file, and nothing reads it but a person.

2.50: a change that was never built (arbor/execute/builds.py), for a campaign in a container. An iteration that
changed the sources of an editable package's libraries while the server still loads the kept point's libraries
would bench the kept binary and credit a change that never ran. An entry of ``editable_packages`` may name those
sources, ``sources``: a list of path patterns inside the package; a value that is not a list of strings refuses
the start. With it, such an iteration is NOT MEASURED, with the new cause ``change_unbuilt``, by ``agent``: the
check runs after the iteration's bench and before its reading is judged, since a library that is built at first use
exists only then, so the bench is run and its reading is not booked. It counts toward the streak that ends a run,
and at the revisit the package's libraries are removed first, so the change is built and measured there. The
proposing turn is told which files they are, and to build what it changes. Without ``sources`` the sources are told
by their suffix, the reading is judged, and the row gains ``unbuilt``: which tree, and which changed files. A
package with no library before the bench and none after has nothing to compare and is not checked. Under a host
nothing of it runs.

2.51: a package whose libraries are built into another package's tree. An installed wheel can keep a package's
sources in one directory and what they are built into in another (a kernel library's sources beside the Python
package that holds its libraries), each an editable package of its own. A change to the sources then touched no
tree that holds a library: a restore left the libraries built from the reverted change in the other tree, and the
never-built check had nothing to compare. An entry of ``editable_packages`` may name that other package,
``built_into``: its ``name`` or ``path``, one of the config's editable packages; a value that names none, or the
package itself, refuses the start. With it a restore of a change to the sources takes back the libraries where
they are, the never-built check compares that tree's libraries, and the revisit of an unbuilt change removes them
there. A package's sources are kept and taken back only when the package is an editable package: one that is not
named is in no tree Arbor tracks. Under a host nothing of it runs.

2.52: a `use` skill owed in a kernel lane's first turn (arbor/owed.py). A skill's ``owed`` takes one more
condition, the word ``lane``: owed in the first agent turn of a kernel lane, which is each stretch a campaign gives
a planned rewrite (2.48) and the first turn of a lane's own session, and not at the start of a campaign's other
rounds, where ``first`` is owed. A row's ``skills_owed`` may then say ``why: "lane"``. The shipped ``kernels``
skill is owed this way, with ``unpaid: note``: a stretch's first turn that does not use it is noted on its row
and nothing is refused.

2.53: a pack asks for the kernel lane, and who a pack's lane applies to. The engine's default stays ``off``; the
shipped pack ``agentx`` now sets ``kernel_lane: turns`` in its policy. A pack's value reaches every run on the
pack, so it applies only to a run that can carry a lane out without having asked: a standalone campaign whose
master does not deal its map. Under a host, or with a master that deals its map to workers of their own, a pack's
``turns`` reads as ``off`` and the start says why in one line. The campaign's own config decides wherever it
states the knob (``"policy": {"kernel_lane": "turns" | "off"}``), in either mode; a start is refused only when
the config itself asks for ``turns`` with a dealing master (2.48 refused any ``turns``). The plan's
``bounds.kernel_lane`` gains ``asked_by`` (``config`` or ``pack``), and for a pack's lane that does not apply it
reads ``{"mode": "off", "asked_by": "pack", "why": ...}`` where it was null. With the lane on, a new map whose
only open work is a ready rewrite goes to the lane before a fresh start (2.48), which a standalone campaign on
``agentx`` now does by default.

2.54: who owns a run's KEEPs (arbor/component.py ``host_gates``). ``component.keeps`` is ``"host"``, the default,
or ``"campaign"``. Under ``"host"`` the host gates every KEEP again itself and merges it, as before. Under
``"campaign"`` the campaign's KEEPs are final and its tree is its own, as in a standalone run, and the host only
drives it: Arbor's default launcher is such a host. Seven things follow the key, and nothing else does. With
``"campaign"``: the master closes its own rounds (a standalone run's round-end A/B or reading, held to the host's
deadline and hand-off time; one that does not fit stays pending, and the run exits ``deadline`` or ``handed_off``); a
resume whose workspace is not the kept tree is refused; no KEEP snapshot is written, so ``Run.keeps`` finds none;
the user's ``~/.arbor/settings.env`` applies; each turn's default cap is a standalone run's (agent 240, server
60, bench 90, critic 20 minutes, the bench's never under ``bench_timeout`` plus 30), where a value in
``component.phase_minutes`` still wins; a pack's kernel lane (2.53) applies where the campaign owns its KEEPs
and the master does not deal; and a start is not refused on a guessed estimate (2.63). Everything about who drives
the run stays a host's: the deadline, the
heartbeat, the exit record and its codes, the review, the config's checks, and the two checks a host's run makes on
every KEEP (the short-prompt check, the full accuracy set). Arbor's own round-end A/B serves in a container: on
``"@host"`` such a campaign ends a round only with an A/B command of the launcher's. ``arbor check`` says who owns
them, ``makeup.gates.keeps``. A value that is neither refuses the start.

2.55: a host's run with no deadline, said in so many words. ``component.deadline`` may be ``"none"``: the host
gives the run no end. A block with neither ``deadline`` nor ``seconds`` is refused as before, so a host that forgot
the key gets no endless run, and ``"none"`` beside ``seconds`` is refused too. Such a run is bounded by a STOP, a
pause, the iteration limit and a job's hand-off time (2.41), and by nothing else: an iteration always fits, no phase
is cut by a deadline (each still has its cap), and ``deadline_near`` never fires. The records that carry the
deadline say null: the exit record's ``deadline``, ``component.json`` (``deadline`` and ``deadline_epoch``, with the
source ``none``) and the plan's ``bounds.deadline``, beside which ``bounds.no_deadline`` is true. A ``deadline``
message gives such a run one, which holds across a restart. A round's end whose A/B does not fit the scheduler's own
job, in a run with no bound of the host's, exits ``handed_off``: the campaign goes on in the next job.

2.56: the two checks on every KEEP of a host's run can be turned off. The config's ``keep_checks`` is ``false``
(neither runs) or an object that turns one off, ``{"short_prompts": false}`` or ``{"accuracy": false}``: the
short-prompt check (a second process of the kept tree, compared with the first), and the full accuracy set on every
KEEP whatever it changed, where GSM8K judges the workload. Both stay on by default under a host, whoever owns the
KEEPs (2.54); a KEEP that changes a numerics knob, or that its agent marks ``NUMERICS: yes``, is held to the full
set either way. Without the short-prompt check its per-iteration probe is not taken either, and a KEEP's
``keep.json`` and its row have no ``short_prompts``, where they always had one. Any other value refuses
the start, in either mode. ``arbor check`` says which run, ``makeup.gates.keep_checks``.

2.57: a session may change hands. "A session keeps its mode" refused every start whose config's mode differed
from the session's. It still does, with one exception: a session started standalone may be continued by a host's
run whose block says ``"keeps": "campaign"`` (2.54), and such a host's session by a standalone run, because the
campaign owned its KEEPs before and owns them after. A session a gating host started stays that host's. The
session's ``mode`` becomes the new one, ``session_start`` carries ``changed_from`` (the mode it was last run in),
the start says so in one line, and ``component.json`` records who owns the KEEPs (``keeps``). The map, the kept
tree, the rows and a pending round end carry over. The time does not convert by itself: ``arbor check``'s plan
gives ``bounds.spent_s``, the seconds a standalone session has spent of its budget (now written at a run's end
too), and ``bounds.changing_from``; a host that takes a session over gives a deadline for what is left, and a
standalone run that takes one over counts its budget from that start. Arbor's default launcher runs in
``<session>/launcher/`` (its config, its record and its logs), which is its own and no record of the contract.

2.58: what an iteration used. A row may carry ``used``: ``skills``, the skills the main agent used in the
iteration's own turns (the proposing turn, or a chapter's own turns), by the names the pack loads, each once, in
order of first use; and ``knowledge``, its calls of the knowledge search by verb (``find``, ``get``, ``ask``) and
those refused for the iteration's budget (``refused``), as the search's log has them when those turns end. Used is
what pays an owed skill: a Skill call that names it, or a read of one of its files; a sub-agent's calls do not
count. ``used`` is absent when nothing was used, and each of its keys when empty; a note's row and a round's rows
never carry it. ``arbor usage`` prints a session's iterations with what each used and the sums by verdict
(``queries.usage``; its answer validates as ``usage``), and writes nothing. It says what was used, not what it was worth: a comparison needs runs
with and without.

2.59: ``python3 -m arbor run`` on a campaign's own config starts the default launcher. A campaign's own config is
one without ``mode: component``. The launcher (2.34) writes the config Arbor runs and starts the master and then
each worker as a command of its own, as a host's run in which the campaign owns its KEEPs (2.54), so the command
and ``python3 -m arbor launch`` are the same run. What keeps the command's own path: a host's config, ``--split
processes``, ``--split workers`` (and ``ARBOR_SPLIT``), ``--exit-at-handover``, a job script's own rolling
(``ARBOR_ROLL=1``, refused under a host; the launcher's hand-off time and successor replace it, and it goes when
the one process does), and ``ARBOR_STANDALONE=1``, which runs a campaign's own config in one process as before,
for one release. A host that starts ``arbor run`` on its own config sees no change. The
command's exit codes are unchanged: where the two differ, a run whose model could not be reached (3 under a host,
0 in one process), ``arbor run`` gives 0 as before and ``arbor launch`` 3. A campaign under the launcher needs a
time budget, its deadline: a config with no ``time_budget_minutes`` is refused with what to add, and ``"none"``
says it has no deadline (2.55). A session begun in one process continues under the launcher (2.57), with what is
left of its budget as its deadline, kept in ``<session>/launcher/takeover.json``, the launcher's own file.
``arbor check`` says how ``arbor run`` would run a config: ``runs_under``, one of ``launcher``, ``process`` (the
command itself, with no launcher) or ``host``; the plan's ``bounds.runs_under`` says the same, and in a run's own
plan how it is run. A check of a campaign's own config warns when the launcher's start would refuse it, with the
launcher's words.

2.60: ``arbor usage`` says a kernel lane's stages. A lane iteration's row is a judged LEARN whatever its stage's
result, so the answer read "KEEP" down a lane that failed a stage twice. Each iteration of the answer gains
``stages``, the stage attempts made in it (``item``, ``stage``, what the agent ``declared`` and what the
``harness`` judged), and the answer gains ``by_stage``. They are joined by iteration from the lane's stage records
(``<session>/stages.json`` during a stretch, ``<session>/kernel_lane/*.json`` between stretches); no row and no
record changes. The answer's id stays ``arbor.usage/1`` and its schema file gains the keys.

2.61: a chapter's own iteration says so. A row gains ``chapter`` when the iteration was a chapter's own (the
dossier's ``map``, a round's end): its skills ran in turns of their own, and it is many times an ordinary
iteration's length. A run starts an iteration only if its estimate fits the time it has (a host's deadline and
hand-off time, a standalone run's budget, a rolling job's wall); the estimate was taken from every measured
iteration, so a run whose only iteration was a two-hour dossier ended there, ``deadline`` under a host and ``done``
without one, its map written and nothing started. The estimate is now from iterations of the next one's kind in
every mode (a map that waits to start makes the next one ordinary), and with none of that kind measured it is the
default: a guess, which ends no standalone run, and an hour against a host's deadline, as before any iteration.

2.62: the exit record says a map that waits. Its ``map`` gains ``pending``: the directions of a map that is
written and waits to start (the dossier's first map before an iteration works it; an update round's before it takes
effect). A run that ended between its dossier and its first iteration read ``open: 0`` and ``closed: 0``, a
finished campaign with nothing left, while its whole map was waiting; ``pending`` is 0 when none waits. A
standalone run that stops for its time budget still ends ``done``, and its ``detail`` now says which it was: the
budget is spent, or the next iteration does not fit it. Under a host the same stop is ``deadline``, as before.

2.63: a guessed estimate refuses no start where the campaign owns its KEEPs. With no iteration of the next one's
kind measured (2.61), the estimate is the default hour. Under a host's deadline that hour had to fit, so a campaign
under Arbor's launcher whose dossier left less than an hour exited ``deadline`` with its map written and nothing
started, where the same campaign as one process started its first iteration. Where the block says ``"keeps":
"campaign"`` such an iteration now starts while any time is left before the deadline or the hand-off time less
the margin; the bound still cuts its phases, and what it has kept by then is the campaign's. A measured estimate
refuses as before, and so does the default hour under a host that gates its KEEPs.

2.64: a node whose temporary directory is gone. A scheduler that preempts a job may take its /tmp away before the
job's grace ends. Arbor probed the directory before each agent turn, said it was unhealthy, and started the agent
anyway: three turns that could not start, each booked ``agent_failed`` by ``agent``, and the run ended as the
agent's doing, ``broken``, on a node that was simply being taken away. The probe's failure is now a cause of its
own, ``node_tmp``, by ``environment``: no turn is started, the iteration is booked NO_CANDIDATE with it, the streak
is left alone, and the run ends at that iteration, ``aborted`` with ``another_node``, so the same command goes on
from the session on another node. A checkpoint taken while /tmp was gone held no tree; its capture and a restore's
proof now fall back to a directory inside the session.

2.65: ``knowledge.lookups`` is checked. The key says whether a kernel lane owes its knowledge lookups, and only
``"owed"`` was read: any other value, a misspelt one included, turned them off without a word. A start now
refuses a value that is neither ``"owed"`` nor ``"off"``. ``"off"`` is new: a kernel lane inside a campaign owes
its lookups where the campaign's turns have the search (the stretch's first line says so), and ``"off"`` is how a
run turns that off; ``"skills_owed": false`` does too. A lane a person seeds owes them only with ``"owed"``, as
before.

2.66: ``clear``, a message. A run that ABORTED.md ended for a cause that is the agent's or the harness's (three
iterations in a row with no measurement, an owed skill left unpaid) waits for a person, and once the person had put
the cause right nothing but moving the file by hand let the run go on; ``arbor repin`` does it for a moved validator
only. The new kind takes ``reason`` (required: what was put right). Sent before a start, it acts at that start's
first pass boundary, before the stop is read: ABORTED.md is set aside under its time, the streak that ended the run
starts again, and a NOTE row carries ``cleared`` (the cause and whose it was, the reason, the message).

Which stops it takes: one whose cause is the agent's; one whose cause is the harness's; one whose cause is the
node's (``by`` ``environment``) when the start is on the node the stop was written on, for a person who has freed
that node, since a start on another node sets such a stop aside by itself before the inbox is read; and one that
names no cause, an ABORTED.md a person wrote, whose row then says ``cause`` null. Which it refuses, each answer
naming the way back: a run that nothing ended; a moved validator (``arbor repin`` pins it again, with its own
proof); an unreachable model (the same command goes on once the model answers); a stuck server (the stop is set
aside at a start once that server is gone and its cards are free). A launcher never sends it by itself.

2.67: ``clearable`` on the exit record of an ``aborted`` end. Whether a ``clear`` message (2.66) applies was a rule
over three of the record's fields (the reason, the cause, ``another_node``), which every host would have had to
write again. The record now says it: ``clearable`` is true when the message would be accepted and false when the
stop has its own way back, by the one function the message's handler asks (arbor/component.py ``clearable``), so
the record never says yes where the message is refused. It is absent on every other end. The client's ``ExitInfo``
and ``arbor status``'s ``end`` carry it, null where the record has none. With ``another_node`` true both ways
hold: the same command on another node, or ``clear`` on this one once it is put right.

2.68: a kernel lane's stretch on a rewrite past S3 has no limit. ``kernel_lane_iterations`` (2.48) bounded every
stretch but the one a map leaves as its only work. In an end-to-end run no rewrite reached its verdict under that
limit, four iterations at a time with eight on increments between, and each one that ran until its items were
judged did, in one stretch. So once a design of the rewrite has passed its S3 (the kernel correct, and fast
alone), its stretch goes on until its items are judged: the port behind a switch and the campaign's own A/B, which
say whether it pays. A stretch that passes S3 on the way goes on too. Before S3 the limit holds. The plan on
``arbor check`` says both in data: ``bounds.kernel_lane.iterations`` keeps its name and is the limit of a stretch
on a rewrite that has not passed S3, and the new ``bounds.kernel_lane.past_s3`` says what holds after it, the word
``until_judged``. No record changes: the stretch's lines and its notes say which it is ("up to N iterations", or
"until its items are judged").

2.69: what S4 holds a KEEP's switch to on compiles. A KEEP that lands a switch is served once more with the switch
on, and was refused when any file appeared in a JIT cache between that server's health and the end of its accuracy
check. A served tree's caches are keyed by its environment and its code, and its own kernels compile lazily under
a new key, so the rule refused KEEPs whose switch compiled nothing of its own. What refuses now: a file of a
kernel no cache held before the switch's served run (by the file's name, without its extensions and Triton's group
prefix), which is the switch's own path compiling while it serves. What no longer refuses, and where a host reads
it: the check's record (``switches`` on the KEEP's row and in ``keep.json``) carries ``jit`` (the new kernels'
files, which refuse), ``jit_tree`` (files of kernels a cache already held under another key: the tree's own,
compiled again) and ``jit_unnamed`` (files named only by a hash, which say nothing of whose they are), each of the
last two as ``{files, first}`` and absent when there is none. An unnamed compile is recorded and not charged: a
host that wants the rule as it was refuses a KEEP whose record has ``jit_tree`` or ``jit_unnamed`` itself.

2.70: what a launcher that deals asks of the slots. A campaign whose config has a ``workers`` block runs several
workers at once, each in a slot (a container, its cards, a port). Until now only ``arbor run --split workers`` could
run it, in one process that read the block itself. A launcher gets the same through one command with three verbs,
``python3 -m arbor slots plan|base|prepare --config C``, each printing one JSON object that carries its ``schema``:
``plan`` (``arbor.slots_plan/3``; reads only) gives the slots, the order size, and the integration's reserve;
``base --round N`` (``arbor.slots_base/3``) exports the master's tree for the round's workers under the session,
changes no workspace, and given again answers with the recorded base (refused when the master's tree has moved);
``prepare --round N --slot S --order F --deadline ISO|none`` (``arbor.slots_prepared/3``) resets the slot's workspace
to the round's base and writes the worker's config and its order, which the launcher starts as ``arbor worker --order
<order_file> --config <config>``. ``--deadline`` is required: the worker's own, the campaign's deadline or the job's
hand-off time less the reserve, or ``none``. ``prepare`` refuses a slot whose last worker is alive and an order that
already ran in the slot, and is safe given twice before a worker ran. A request a verb cannot carry out prints
``{"error", "key"}`` (``key``: the config key or the flag at fault) and exits 2; a config with no ``workers`` block is
one. The reserve is stated in the contract for the first time: ``workers.reserve_minutes`` when the config states it
(``reserve_from``: ``config``), else one A/B for each slot (``default``), and ``ab_from`` says what an A/B's time
rests on (``stated``, ``declared`` or ``default``, the last a guess of 150 minutes that nothing measures). A dealt
worker runs no kernel lane: its config says so, and ``plan`` says it in data (``kernel_lane``: ``off``). The client
gains ``slots(verb, config, ...)``, which returns the verb's answer or the ``{error, key}`` object (a refusal is an
answer; an unknown verb raises), and ``deal(order, out, ...)`` over ``python3 -m arbor.roles deal``, which returns
the deal line (``arbor.deal/3``) always: its ``order`` is null when nothing was dealt, and the line then still says
whether workers hold the rest or the round is over. The three answers are a command's answers to the launcher, not
records between a master and a worker; their schemas are beside the roles' (docs/schema/roles/). Every path an
answer gives is absolute.

2.71: the records' schemas are under the fingerprint. The fingerprint is over this document, which named each
record's schema file and not what the file allows: a field could be added to a record, or a value to one of its
lists, and nothing asked for a number. The records between a master and its workers (docs/schema/roles/) were held
only by the number in their names. ``schemas.shapes`` now gives, for every schema file of the host's records and of
the roles', the digest of its shape: the schema without its words (``title``, ``description``, ``$comment`` and
``examples`` at every depth; a field that bears one of those names stays). A change to what a record may hold moves
the fingerprint and takes a minor, with its paragraph here; a schema's words may be put right without one.
``shape(schema)`` gives a schema's shape, for a host that pins a record's. The CLI payload's schema is not among
them: it is generated from the commands' parsers. Nothing a host reads from a run has changed.

2.72: ``arbor check`` takes the split. A start whose master deals its map to workers in slots (``--split workers``,
or ``ARBOR_SPLIT``) was checked as a start in one loop: the check knew nothing of the slots, and a campaign whose time
is under the integration's reserve passed it, started, dealt no round and ended ``done`` at once. With ``--split
workers`` the plan's ``bounds`` gain ``workers``: the ``slots`` (each ``name`` and ``gpu_ids``, as
``arbor.slots_plan/3`` names them), the order ``size``, the reserve as ``dealing.reserve`` says it (``reserve_s``,
``reserve_from``, ``ab_s``, ``ab_from``), and ``worker_s``, a worker's time in seconds: the campaign's time left less
the reserve, null with no deadline. It is absent for any other split, and null for a block that does not plan. The
kernel lane is said once: ``bounds.kernel_lane`` reads ``mode: off`` with its ``why`` for a pack's lane under a
dealing master, which a check could not know before. Refused, as the start refuses: a config with no ``workers``
block, a block that does not plan (every fault named), and the config's own ``kernel_lane: turns`` with a dealing
master. Warned of, and not refused, since the start runs: a stated reserve under one A/B for each slot; and a
campaign whose time is under its reserve, with the two numbers and the keys that change it
(``workers.reserve_minutes``, the time budget). The run that ends at once says the same in its exit's detail.
``runs_under`` is ``process`` for ``--split workers``, as before.

2.73: a kernel lane's forge (arbor/forge.py). In a kernel lane the agent wrote every kernel itself. A forge is a
command that does the lane's S2 and S3: the harness runs it, it reports in the plan's own terms, and the stage is
judged from its report. S1, S4 and S5 are as they were. The policy knob ``kernel_forge`` (``off``, the default, or
``auto``) is in the pack's or the config's ``policy``, and the config's own wins. With ``auto``, in a kernel lane (a
session seeded as one, or a stretch), an iteration whose next open item is an S2 or an S3 has the forge do that
stage's work before the agent's turn. The config's ``forge: {command, minutes}`` says what runs and for how long, both
optional. ``minutes`` is the forge's own bound, 120 by default; the forge gets the lesser of it and what its phase
leaves. ``command`` is a template with ``{task}`` (a directory holding what the reference stage left), ``{workspace}``
(the forge's own directory, kept for the rewrite between attempts and stages), ``{item}`` (a JSON file: the lane's
item, with its stage and gate), ``{report}`` (where it writes its report), ``{stage}``, ``{card}``, ``{minutes}`` and
``{adapter}``; the default runs the published KernelForge through Arbor's adapter. A knob that is neither value, a
block that is not a map, a key that is neither of the two, minutes that are not a number above 0, and a command
without ``{report}`` refuse the start. The report the command writes at ``{report}`` is ``{"stage", "measured": {the
plan's gate's names}, "artifacts": [...], "summary"}``. Arbor pins a copy at ``<session>/forge/<item id>/report.json``
with its sha256 in ``<session>/forge/<item id>/record.json``, and the stage is judged from the pinned report's
``measured``, never from what the turn then declares; a pinned report that has changed judges nothing. The forge's own
directory is ``<session>/forge/<the rewrite's S1 item id>/``, in the session, so a next job finds it. The forge runs
on one of the campaign's cards, which it sees as card 0, and is stopped by SIGTERM where it runs, never harder.

In this minor the forge runs inside the iteration's ``agent`` phase: the heartbeat says ``phase: agent`` with the
forge's bound as the phase's, so a host that reads ``agent`` for two hours may be reading a forge. A forge a host's
time bound cuts is booked as that bound's cut (``deadline``, ``handoff``), as a turn is. The row of an iteration whose
next item was a forged stage's carries ``forge``: ``{item, status, why, seconds, report, sha256, pinned}``, ``status``
one of ``done``, ``failed``, ``timeout``, ``stuck`` and ``skipped``. Three causes are new, each with no agent turn and
no attempt of the stage: ``forge_failed`` (it ended without a report the stage can be judged by) and ``forge_timeout``
(it ran past its bound and was stopped), both by ``harness`` and on the unmeasured streak as its faults are; and
``forge_stuck`` (it did not act on its stop and keeps its card), by ``undetermined``, which ends the run as
``server_stuck`` does, and whose stop is cleared as that one's is: a ``clear`` message is refused (the exit record's
``clearable`` is false), and a start sets the stop aside once no forge of the session runs and the cards are free.
``skipped`` is no cause: the agent does the stage as it does without a forge, and ``why`` names the reason: the
default command's KernelForge does not import where the campaign's work runs; the reference stage left nothing the
forge can start from (no file, or with the default command not its task: one kernel file and ``driver.py``); or two
forges of the item left nothing to judge. The turn is told the same. With a forge that can run, a reference stage is
told so in its prompt and passes only with a task the forge can start from: a pass without one is refused, as a pass
without its artifacts is. It is held to the server of the session too, since a forge optimises against its reference:
beside the gate's measure it declares the same quantity read in situ (``<measure>_in_situ`` in ``measured``, from a
kernel trace of a short served run, cited), and the harness fails the stage when the two differ by more than the
gate's tolerance; a pass without the in-situ reading is refused, and so is one whose driver times fewer than two
cases. The in-situ reading stands in for the gate's ``reference``, which is the plan's figure from before: a figure
the driver is further from than the tolerance fails nothing and is noted on the attempt. A driver can reproduce the
plan's figure, which is from an earlier profile, and still time the region at twice what the server spends there. So
one item costs at most two bounds. A result a forge pinned that no attempt has judged (the turn after it failed) is
read by the next turn, ``pinned`` naming the iteration it is from, and nothing is forged again. A forged turn owes
none of the lane's skills and books as a finding. An iteration that carries a forge is a third kind for the iteration
estimate, beside a chapter's own and the others: 180 minutes with none measured
(``timing.iteration_estimate.forge_first_min``), then the forged iterations' own lengths (one under ten minutes, which
read a result it had, is no sample), so a host's deadline and hand-off checks, a budget and a rolling job's wall ask
whether a forge fits, and a forge's hours are no sample of an ordinary iteration. ``arbor check`` says the knob for a
lane inside a campaign: ``bounds.kernel_lane.forge`` (``off`` or ``auto``).

2.74: a wave. A forge (2.73) is hours on one card, and a campaign has several cards: forging one rewrite at a time
left the others idle, where the experimental forge policy forged every task at once. In a campaign's kernel lane
(``kernel_lane: turns``) with a forge, two ready rewrites or more that are not past S3 now form a group: up to one a
card, and no more than ``kernel_lane_iterations``. The group takes its stages before the tree (S1, S2, S3) together, a
round at a time: a round gives each member one turn, a stretch of one iteration, the next member's due at once, and
the campaign's increments run between rounds as they do between stretches. The first forged turn of a round forges
every member whose next item is a forged stage, in one wave, a card each (in a round the turns that are not a forge's
go first, and a member that passed its reference stage earlier in the same round is forged with the others); each
later turn reads its pinned result (the row's ``forge.pinned``) and forges nothing. With the default forge a rewrite's
S3 reads the result its S2 left, so a group costs one wave. Past S3 a rewrite takes the lane alone until its items are
judged (2.68), and so does one whose stage went back to the agent; a single ready rewrite, and a lane without a forge,
run as before. A session seeded as one lane is one rewrite.

What a host and a reader see. The row's ``forge`` gains ``wave``, ``{item: status}`` for the items forged with the
row's own (a status is the forge's own, ``done``, ``failed``, ``timeout`` or ``stuck``, or ``deferred``: not started
in this wave, for want of a card or because another stage of its rewrite was in it; it is forged at its own turn,
which costs none of its two), and ``cost``, what the forge said of its own model use: ``usd``, ``calls``,
``input_tokens`` and ``output_tokens``, each where the forge says it. Any other key in ``cost`` is the forge's own and
no part of the contract, and ``arbor usage`` reads ``usd`` alone. ``wave_cost`` is ``{item: cost}`` for the wave's
other items whose forge said one: a forge's cost is booked on the row of the iteration that spent it, never on a turn
that reads its result, which may be read twice. What a wave's failure books: a member whose forge failed or ran past
its bound in a wave has that said once, in ``forge.wave`` on the row of the turn that ran the wave. It has no row of
its own for it and nothing on the unmeasured streak, so one broken wave is one fault and cannot end a campaign by
three rows. At its own turn that member has no pinned result, so it is forged again, with whichever members' turns are
still to come and have none either, and the wave's failure counts as one of the two after which the agent does the
stage itself (2.73). A forge of a wave that does not stop ends the run as the row's own does (``forge_stuck``). A wave
takes only the campaign's own ``gpu_ids``, under a host its lease, after the server Arbor started for the iteration
before is stopped, as a single forge does: what a host serves on other cards is not touched, and no other card is
read. The MAP_ROUND rows that mark a stretch say ``its turn of the group's round``. ``bounds.kernel_lane`` on ``arbor
check`` gains, with a forge, ``group`` (how many rewrites take those stages together) and ``wave_minutes`` (a forge's
bound, during which the group's cards are the forge's and nothing is served). ``arbor usage`` gains each iteration's
``forge`` and the sum ``forges`` (``{ran, seconds, usd}``): a forge uses no tool of the agent's, so ``used`` counts
nothing for it.

Two rules beside it. A forge that does not fit before the host's time bound waits: when the lane's next turn is a
forge, the estimate of a forge's iteration ends after the bound (the deadline or the hand-off time), an ordinary
iteration's does not, and the campaign has an increment open, no stretch is begun and the increments run; the turn is
due again at the next start. Started all the same, the run would end ``handed_off`` with hours unused at every wave.
And with a forge the lane's lookup before a design is owed at the reference stage (S1), where the forge's task is
written, and not at S2, which the agent no longer builds.
"""
