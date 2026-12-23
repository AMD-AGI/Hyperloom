# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host contract's own words for its versions, from 2.25 on (``arbor.host``).

What each version added, as its change said it: a part of the contract's description, which begins in
``arbor/interface.py`` and goes on from module to module, each named for the first version of its range.
``python3 -m arbor.contract number`` writes a version's paragraph here at a release, into the module of
the version's range; nothing else writes this file, and nothing reads it but a person.

2.25: ``launch`` on the invocation record of a command that starts a campaign (arbor/makeup.py): who launched it
(a host, a coding agent, a scheduler's job, a terminal) and the makeup it started with; the makeup reads how a pack
states its skills from the pack schema, and a session that already holds a map says ``seeded``.

2.26: the command ``pack`` (``python3 -m arbor pack check|table|stamp|diff``): a pack against its definition, with no
GPU and no session (arbor/pack/); ``interfaces.cli`` 14.

2.27: a pack may extend another (``extends: <base>`` in pack.yaml, part of ``arbor.pack/3``): it holds what differs
from a pack beside it, and is loaded, checked, pinned and recorded as resolved over that base. Whoever copies a
pack's directory takes its base's too. The makeup's ``pack`` says which (``extends``); a config may name the pack's
own directory for a script only its base holds; ``pack show`` prints a pack as it is loaded; ``interfaces.cli`` 15.

2.28: the records between the master and its workers have their schemas (docs/schema/roles/): the work order,
the worker report and the role exit, which carry their ids, and a share, the line ``arbor.roles deal`` prints and the
integration's record, which carry none. ``records`` names each one's ``schema_file`` and lists the integration's
record. No record's content changes.

2.29: a detached bench that outlives its turn is waited for: the pack's bench, and a host's ``bench_command`` with
``component.bench_read`` (a host's command without it still ends with its turn). A bench turn that ended while its
bench still ran (``iter_N/bench.pid``) with no ``bench_output.json`` written was booked at once, on the agent's
``METRIC:`` line or as an output not found. The harness now waits inside the bench phase, books what the bench wrote,
and stops it. A wait that reaches the phase's cap or the deadline is booked as a bench turn cut there (cause
``bench_failed`` or ``deadline``). A turn with no cap waits ``bench_timeout`` plus 30 min from its start, never under
the pack's declared bench length plus ``timing.declared_bench_margin_min``. So the bench phase of such an iteration
lasts longer; no record, event or exit code changes.

2.30: a set map that waits for a profile stops the run. After ``map_profile_wait_iters`` passes (a policy key,
default 8) without a profile of what is served that counts, the run ends ``done`` with the map's STOP file, which
starts ``map-stop:`` and names the missing profile; a held first map ran on without a map before. The way out is a
profile, or ``profile_before_map`` false with its reason. A map handed to a fork (``arbor fork --directions``) is a set
map too: the fork's first iterations wait for a profile of what the fork serves, where they worked the map at once.
A profile counts only if its stamp records the image and the tree it measured, and its capture's tree was read.

2.31: ``component.critic`` (component 7): what becomes of a KEEP whose critic could not review it. ``required``,
the default: it does not land (NOT_MEASURED, by ``agent``, and the change waits for the revisit), as in a standalone
run. ``advisory``: the gate's verdict stands, for a host that gates every KEEP again. Before this, a host's run always
behaved as ``advisory``: a host that wants that says so.

2.32: parallel mode is retired. ``lanes.other.parallel`` stays as a key and says so: there is no
``python3 -m arbor.parallel``. Several lanes at once are a launcher's workers (``arbor run --split workers``).

2.33: a host's run may serve in a container. ``docker_container`` under a host is ``"@host"``, as before, or a
container's name: the workspace and the server are then in it, and Arbor reaches them with docker as a standalone
run does (the launch, the stop, the bench, the KEEP snapshot's tables). Before this, any name but ``"@host"`` was
refused. ``component.bench_command`` is refused with a named container: the host's command runs on the host.

2.34: the command ``launch`` (``python3 -m arbor launch --config C``), the default launcher (arbor/launcher/): it runs
a campaign as a host's run, the master and then a worker for each order, in turn, through the reference client alone;
``interfaces.cli`` 16. The client reads ``role_exit.json`` (``Run.role_exit``, ``role_exit``: a ``RoleExit``), and
adds ``next``, the command a launcher starts after it: ``worker`` after a master that ordered, ``master`` after a
worker that reported.

2.35: the review gate's record is the contract's. ``review.json`` carries ``schema`` (``arbor.review/1``) and
``arbor``, and has its schema file: ``status`` is pending, approved, rejected, host (the host reviewed) or skipped (a
switch turned the gate off), with ``requested_at_iso``, ``decided_at_iso``, ``by``, ``note`` and ``changed``.
``REVIEW.md`` beside it is the document a person reads. The client reads both (``Run.review``, ``review``: a
``Review``, with ``pending`` and ``document``), so a launcher can show a pending review and send the decision as the
``review`` message.

2.36: ``plan`` on ``arbor check`` (arbor/plan.py): what the campaign does before its first iteration, as data: the
turns in order with what each writes and whether it needs a GPU, what is served and profiled, the limits, and what
cannot be known yet. It is what a new session's ``REVIEW.md`` opens with, for a host that shows the campaign on a
page of its own, or reviews it itself and so never has that document written.

2.37: the config key ``server_boot_s``: how long a standalone run waits for a server Arbor starts itself (the root
baseline, the control, the cold-cache restart, the switch check, the accuracy check's server, the relaunch after a
bench), 600 seconds by default and at most 3600. A host's run waits its server phase's time, as before. A value out
of range refuses the start in either mode.

2.38: a standalone start may be refused for its workspace, not only for its config: a session that starts again in
another container on a workspace that does not hold the tree it kept (arbor/execute/kept.py ``foreign``), which
``arbor restore`` puts back. No new field: the outcome ``refused`` says what to fix. ``arbor check`` says it for a
clean workspace only. A host's run is unchanged.

2.39: the config key ``knowledge``, with ``packages``: a launcher's own knowledge packages, entries in the shape of
Arbor's registry (arbor/knowledge/sources.json). One whose id the registry has replaces that entry, a new one is
added, and ``sources`` and ``exclude`` narrow the result. A malformed package, or one whose folder is not there,
refuses the start. The makeup of ``arbor check`` lists the campaign's sources, each with where it came ``from``.

2.40: a standalone campaign whose launcher sets no round-end hook runs Arbor's own same-node A/B (arbor/ab.py) at a
round end, for a config that names a workspace and a bench script; ``"round_ab": false`` in the config, or
``ARBOR_ROUND_AB=0``, turns it off. The plan on ``arbor check`` says how long each takes (``bounds.round_ab_minutes``).
A host's run is unchanged: it has no round ends.

2.41: a host's hand-off time, for a campaign that goes from job to job. ``component.handoff`` is a second time bound
beside the deadline, in the forms the deadline takes: no iteration starts that would end after the earlier of the
two, a phase is cut at it, and a run it stops ends ``handed_off`` (a hand-over, exit 75), which is no longer a
standalone run's alone. The deadline stays the campaign's end, and a ``deadline`` message moves the deadline only. A
hand-off time already past at the start is refused. The exit record says ``handoff`` when the start gave one. A row
whose iteration the hand-off time cut has the cause ``handoff`` (``attribution.causes``): it reads as ``deadline``
does, and the campaign goes on. The host's next job checks the session's latest checkpoint, restores it, and starts
the same command with its own hand-off time: the checkpoint's manifest (``checkpoints/NNNN.json``) is a record of the
contract, with its schema, and the client has ``checkpoint``, ``restore`` and ``ExitInfo.handoff``. Arbor does not
start the next job under a host. A host that never sets the key sees none of this.

2.42: the config key ``bar``: a bar measured on the node, in place of the pack's ``threshold_rel`` and ``noise_band_pct``
(arbor/noise.py). The root baseline is measured several times, each on a server of its own, and the bar is a
multiple of their spread, never under a minimum; ``<session>/noise.json`` holds it, and every load applies it. The plan
on ``arbor check`` says what is asked and what was measured (``bounds.bar``). A host's own bar stays.

2.43: the dossier at a restore. The dossier lives in Arbor's checkout, not in the session, so a host's next job in
another checkout holds another one. ``arbor restore --json`` and ``checkpoints/restores.jsonl`` say what became of it,
``dossier_state``: ``same``, ``written`` (the checkout had none), ``kept`` (the checkout's differs and was left) or
``replaced``; absent when the checkpoint holds no dossier. ``arbor restore --dossier checkpoint`` puts the
checkpoint's dossier in the place of one that differs and moves that one aside (``<name>.before-restore-<time>``),
never deletes, and forces nothing else; the default, ``keep``, is as before. It writes into the checkout: a host
passes it only for the campaign it is continuing, on a checkout no other campaign reads that dossier from. A restore
that finds the workspace already at the checkpoint now does the dossier's step too. The client has ``restore(...,
dossier=)`` and ``Restored.dossier``; a host that does not pass the flag stops at ``kept``.

2.44: a ``use`` skill that is owed (arbor/owed.py). A skill's own metadata may say when the agent of its chapters
must use it (``owed``: the round's first turn, after an outcome a number of times in a row, every Nth turn) and what
a turn that did not costs (``unpaid``). The make-up on ``arbor check`` lists them, ``makeup.skills.owed``: each
``skill``, its ``chapters``, ``when`` (the conditions as written) and ``unpaid``; and ``makeup.skills.owed_off`` says
whether the config turns them off for this run, with the new key ``"skills_owed": false`` (its only value; any other
refuses the start). This minor lists and checks; it holds no turn to them.

2.45: an owed skill is held in the turn. A turn that owes a skill is told so in its prompt; one that ends without
having used it is held, in the same turn, at most twice. A skill owed before a read of the campaign's code
(``before: read``) is due at the turn's first such read: each call that reads the code is refused with the reason
until the skill is used, at most three times a skill. A row gains ``skills_owed``: each skill the turn owed, why
(``why``, a closed list) and ``state``: ``used``, ``unpaid`` or ``unchecked``. A proposing turn that leaves a skill
unpaid has its change discarded: NO_CANDIDATE, the new cause ``skill_unpaid``, by ``agent``, and three in a row end
the run as the agent's other faults do. A skill that says ``unpaid: note`` never produces the cause: the row says
``unpaid`` and the campaign goes on. ``unchecked`` means Arbor could neither hold the turn nor see its calls (an
agent backend or SDK without hooks, a skill the turn did not load): it has no cause and the iteration is judged as
usual, so a host does not read it as a paid debt. ``"skills_owed": false`` (2.44) turns all of it off.

2.46: Arbor's own round end measures less at a closed map: one more reading of the kept tree, whose mean with the
KEEP's own becomes the bar, where 2.40 ran the full A/B; the A/B stays for a reached target. The baseline, the
target and the scale stay at a reading. ``"round_ab": "full"`` asks for the A/B at both. The plan on ``arbor check``
gains ``bounds.round_reading_minutes``. A launcher's hook runs at every round end, as before.

2.47: the config key ``knowledge.opt_in``. A registry entry may be ``opt_in`` (a private repository, or pages most
campaigns should not carry): a campaign gets it only when its config names it, in ``knowledge.opt_in`` (and then only
if it applies to ``knowledge.target``), in ``knowledge.sources``, or as a package of its own, so such a source stays
out of the make-up, the sync and the search of every campaign that does not ask for it. A git source's url may be
``${NAME}``, filled from the environment where the sync runs, for an address that stays out of Arbor's tree; a
launcher's package whose variable is not set refuses the start, as one whose folder is not there does, and a registry
entry's leaves that source out with a line in the log. A host that names no opt-in entry sees no change.

2.48: a kernel lane inside a campaign (arbor/stretch.py). The policy knob ``kernel_lane`` (``off``, the default, or
``turns``), with ``kernel_lane_iterations`` (4) and ``kernel_lane_every`` (8), in the pack's or the config's
``policy``: after every ``kernel_lane_every`` iterations on increments, up to ``kernel_lane_iterations`` go to a
planned rewrite whose kernel plan is in the dossier, each judged by the plan's own stage gates; a rewrite the map
left as its only open work gets them without a limit, before any fresh start. For that stretch the session's
``directions.json`` is the rewrite's lane, with the campaign's map parked inside it (``parked``), and it is the
campaign's again afterwards; the exit record's ``map`` counts the campaign's map throughout. What the lane found
stays in ``<session>/kernel_lane/<rewrite id>.json``, and a MAP_ROUND row with the phase ``kernel-lane`` marks a
stretch's start and its end, and a new map whose only open work went to the lane first. The plan on ``arbor check`` says it, ``bounds.kernel_lane``:
its share and the staged work the map holds ready. A start with ``turns`` and a master that deals its map to workers
of their own is refused. With the knob off, and under a host that hands Arbor a plan, nothing changes.

2.49: an iteration's bench runs alone (arbor/measure/company.py), for a campaign in a container. Before a bench the
harness stops the campaign's own processes that are not the server it measures; one that does not stop while a card
outside the lease is in use means the bench does not start. While it waits for a detached bench it looks again, and
company of the campaign's own stops the bench. Either way the iteration is NOT MEASURED with the new cause
``bench_shared``, by ``agent``: the reading would not be of the change. It counts toward the streak that ends a
run, and the change is revisited. Another tenant's work on the node's other cards cannot be stopped: the reading is
booked, and the row gains ``company``, which cards held how much, before the bench, during it, or both. Under a
host nothing of it runs: the node's other cards are the host's.
"""
