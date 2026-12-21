# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Component mode: the mode's constants (every one but BLOCK_KEYS).

A part of ``arbor.component`` (``arbor/component.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import re


_DEADLINE_REASON = "deadline"
#: The host, as a config's keys and values name it.
_HOST = "host"
_HOUR_MIN = 60
_MINUTE_S = 60
_QUARTER_HOUR_MIN = 15
_HALF_HOUR_MIN = 30
_HALF_MINUTE_S = 30
#: The word for an iteration: an estimate's kind, and the state's attribute of that name.
_ITERATION = "iteration"
_KIB = 1024
_MIB = _KIB * _KIB
_SIGTERM = "sigterm"
_ABORTED = "aborted"
#: A campaign's attribute that holds its config: a function here takes either.
_CONFIG_ATTR = "config"
_SESSION_FILE = "session.json"
_ABORTED_FILE = "ABORTED.md"
_REPLACE = "replace"
_MINUTE_S_FLOAT = 60.0
_AGENT_PHASE = "agent"
_OUTSIDE_FILE = "outside.json"
_TWO_MINUTES_S = 120
#: No end: a cap that is none.
_NO_END = float("inf")

STANDALONE = "standalone"
COMPONENT = "component"
MODES = (STANDALONE, COMPONENT)

# Where a host's run serves as Arbor's own process (arbor/execute/workspace.py's HOST): the host runs Arbor
# where the workspace is, and Arbor never calls docker. Any other ``docker_container`` names the container the
# workspace and the server live in, which Arbor reaches with docker as a standalone run does (``arbor.host`` 2.33).
HOST = "@host"

EXIT_REFUSED = 2
# The not-measured streak stopped the run while the model could not be reached (a gateway
# outage): non-zero, so the host resumes it, as it does a crash, instead of retiring it.
EXIT_UNREACHABLE = 3
# ABORTED.md's first line when the model could not be reached; any other abort is a broken
# harness (`aborted`, exit 0), which a restart would not mend.
UNREACHABLE_HEAD = "# Model unreachable"
# The phase watchdog ended a run whose phase ran past its cap plus PHASE_GRACE_S (``stuck``;
# sysexits' EX_SOFTWARE): a crash to a host, which starts it again, a bounded number of times.
EXIT_STUCK = 70
# Another driver holds the session (``lease_held``): start the same command again once it has ended. The campaign
# goes on in the next job (``handed_off``). A rolling chain that is misconfigured, or asked of a copy of Arbor
# that does not carry it (``roll_config``).
EXIT_LEASE_HELD = 73
EXIT_HANDOFF = 75
EXIT_ROLL_CONFIG = 78

#: <session>/: the Arbor time a standalone session has spent (``spent_s``), which a resume counts against its
#: time budget (arbor/master/ writes it).
CLOCK_FILE = "clock.json"
#: What the detail of a standalone run that ended for its time budget says (arbor/master/): such a run ends
#: ``done``, as one that finished does, so a reader that must tell the two apart reads these words.
BUDGET_SAID = "the time budget"
STATE_FILE = "component.json"  # {mode, host, first_start, deadline_epoch, ...}
# Why the run ended, in both modes (arbor.host 2.3), and under a host the same record by the name hosts read before.
EXIT_RECORD = "exit.json"
EXIT_FILE = "component_exit.json"
# Why a start never started (exit 2): {schema, reasons, ts, arbor}; under a host its alias too.
REFUSED_RECORD = "refused.json"
REFUSED_FILE = "component_refused.json"
# A run's end records: a start clears them before it writes its own.
END_RECORDS = (EXIT_RECORD, EXIT_FILE, REFUSED_RECORD, REFUSED_FILE)
HEARTBEAT_FILE = "heartbeat.json"
# iter_N/claim.json: the intent and change the iteration declared, written at its commit, so a SIGTERM before its
# verdict books what it was (``Run.terminated``).
CLAIM_FILE = "claim.json"
SERVER_DIR = "server"  # <session>/server/server.pid and server.log
PID_NAME = "server.pid"
LOG_NAME = "server.log"

OUTBOX = "keeps"  # <session>/<component.outbox>/NNNN/, one per KEEP
LATEST = "LATEST"  # the newest snapshot's number, "0007"
KEEP_FILE = "keep.json"
# A table bigger than this is listed in keep.json, not copied (a host uploads tables/).
TABLE_MAX_BYTES = 512 * _MIB
# The host's notes put into the agent's prompt at most this much; the rest stays in the file.
NOTES_MAX_BYTES = 20 * _KIB
NOTES_RULE = (
    "The host has already measured and merged the following; never redo a change it "
    "lists, and do not copy it into your workspace."
)

# "ordered" and "reported": the master's and a worker's commands (arbor master, arbor worker; arbor/roles.py) handed
# over: a work order is ready, a worker has reported. Component interface 2. "retraction_conflict": a KEEP the
# agent found invalid that could not be reverted (arbor/records/retraction.py). Component interface 3.
# "paused": `arbor pause` stopped the run at a pass boundary, its checkpoint written (arbor/checkpoints/); the
# process exits 76. Component interface 5.
# "handed_off": the host's hand-off time (``component.handoff``) is what stopped the next iteration: this job hands
# the session over, and the host's next job continues it. The process exits 75, as a rolling job's does.
REASONS = (
    _DEADLINE_REASON,
    "map_exhausted",
    "done",
    _SIGTERM,
    "mapped",
    _ABORTED,
    "unreachable",
    "review_rejected",
    "ordered",
    "reported",
    "retraction_conflict",
    "paused",
    "handed_off",
)
#: The exit reason of a run its host's hand-off time stopped, and the name of that bound (``bound_of``).
HANDED_OFF, HANDOFF, DEADLINE = "handed_off", "handoff", _DEADLINE_REASON
#: ``component.deadline``'s value for a run its host gives no deadline, said in so many words: a block with
#: neither ``deadline`` nor ``seconds`` is still refused, so a host that forgot the key gets no endless run.
#: Nothing then bounds the run but a STOP, a pause, the iteration limit and a job's hand-off time.
NO_DEADLINE = "none"

# The host sets the GPU masks; Arbor never sets or passes them (design §2).
MASK_KEYS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")

# component.interface: the host contract the host speaks, "2" (any 2.N) or "2.N" (2.N or later), as
# `python3 -m arbor interface --json` names it (arbor.host/2.N). One this Arbor does not serve, or a value that is not a
# version, is a warning at the start of the session (arbor/interface.py ``declared_mismatch``), never a refusal.

# component.bench_read: where the host's client puts each metric, {"file": <under {out}>, "keys": {metric: dotted
# path}}. With it the harness reads the metrics itself after each replay of bench_command (a fixed block the bench
# agent runs as given), and a missing file or path makes the iteration NOT_MEASURED; without it the agent reads them.

# component.base_launch: the host's frozen base launch, {"path": <its record>, "digest": ...}, which
# Arbor's launch must equal before it starts (arbor/base_launch.py). component.entrypoint: the
# server's command, from that record, in place of the framework's own (arbor/frameworks/base.py).

# component.review: who reviews the campaign before it runs. "host": the host does, before it
# starts this run (MB pauses after its dossier pass, holding no lease), so the review gate
# (arbor/cli/review.py) passes at once and records that the host reviewed.
REVIEW_BY = (_HOST,)

# component.critic: what becomes of a KEEP whose critic could not review it (its turn failed or ran past its cap, or
# its answer held no verdict). "required", the default: the KEEP does not land. It is NOT MEASURED and waits for the
# revisit, as in a standalone run. "advisory": the gate's verdict stands, for a host that gates every KEEP again
# itself and would rather not lose a measured one to its own phase cap.
CRITIC = ("required", "advisory")

# component.keeps: who owns the run's KEEPs. "host", the default: the host gates every KEEP again itself and
# merges it, so Arbor writes each KEEP's snapshot for it to import, closes no round of its own, leaves the tree's
# identity to the host, and runs on the host's environment alone. "campaign": the campaign's KEEPs are final and
# its tree is its own, as in a standalone run; the host only drives it (Arbor's default launcher). ``host_gates``
# is what the code asks, at the sites ``KEEPS_SITES`` names; never the key, and never ``is_component`` for this.
KEEPS_HOST, KEEPS_CAMPAIGN = _HOST, "campaign"
#: The host name Arbor's own launcher gives itself (arbor/launcher ``HOST_NAME``; a test holds the two equal):
#: a refusal that meets one of its sessions says which command continues it.
LAUNCHER_HOST = "arbor-launcher"
KEEPS = (KEEPS_HOST, KEEPS_CAMPAIGN)
#: What follows who owns the KEEPs, and where each is decided: a behaviour of this kind is added here on purpose
#: (a test holds each site to ``host_gates``).
KEEPS_SITES: dict[str, tuple[str, ...]] = {
    "the round's end": (
        "arbor/launcher/rounds.py",
        "arbor/master/passes.py",
        "arbor/master/__init__.py",
        "arbor/policy/claude_loop/propose.py",
    ),
    "the kept tree's check at a resume": ("arbor/execute/kept.py",),
    "a KEEP's snapshot": ("arbor/policy/claude_loop/judge.py", "arbor/records/retraction.py"),
    "the user's settings.env": ("arbor/pack/loader.py",),
    "each turn's default cap": ("arbor/component_parts/phases.py",),
    "a pack's kernel lane": ("arbor/stretch/modes.py",),
    "a start on a guessed estimate": ("arbor/component.py",),
}

# The config's `keep_checks` (top level, not the block): the two checks a host's run makes on every KEEP, each on
# unless the config turns it off. ``short_prompts``: a second process of the kept tree, probed and compared with
# the first (arbor/measure/short_prompts.py). ``accuracy``: the full accuracy set on every KEEP, whatever it
# changed, where GSM8K judges the workload (arbor/measure/accuracy.py). ``false`` turns both off; an object
# names each (``{"short_prompts": false}``). A standalone run makes neither, as before.
KEEP_CHECKS_KEY = "keep_checks"
KEEP_CHECKS = ("short_prompts", "accuracy")

# component.stop_at: where a run ends of itself. "map" is the host's dossier pass: the
# dossier and its map, then exit 0 with "mapped", before any iteration works
# the map; the host splits it among several Arbors (python3 -m arbor.directions split).
STOP_AT = ("map",)

# component.root: the commit the host gave the worktree (a sha, 7 to 40 hex digits). MB's
# worktree carries its experiment repository's history, so the first commit is not it;
# without the key, the first commit is the base (workspace.base_commit).
_SHA = re.compile(r"^[0-9a-fA-F]{7,40}$")

# Each phase's cap, in minutes (``component.phase_minutes`` overrides): an agent
# turn with no bound at all can hang for hours.
PHASE_MINUTES = {
    "agent": 90,
    "server": 45,
    "bench": _HOUR_MIN,
    "critic": _QUARTER_HOUR_MIN,
    "correctness": _HALF_HOUR_MIN,
    "short_prompts": 10,
}

# Standalone, an agent turn has a cap too (a search over network storage, or a wait loop, can run without end). A
# backstop against a hang, not a budget: a dossier's measure turn can run long. The config's `phase_minutes` sets
# one (0: none); the bench's is never shorter than the config's bench_timeout plus 30 min: the bench runs detached
# beside the turn, and the harness's wait for one that outlives its turn is inside this cap (with no cap, that
# wait has its own bound: bench_wait_seconds).
STANDALONE_TURN_MINUTES = {"agent": 240, "server": _HOUR_MIN, "bench": 90, "critic": 20}
# A pack may declare how long its bench runs (``measurement.bench_minutes``; -1: no cap). The bench turn's default cap
# is never under it plus this margin, in either mode: a replay as long as the cap, with its warmup, would outrun it,
# and every bench would be NOT MEASURED. A cap the host or config sets itself still wins.
DECLARED_MARGIN_MIN = _QUARTER_HOUR_MIN
# Standalone, a server Arbor starts itself (the root baseline, the control, the cold-cache restart, the switch
# check, the accuracy check's, the relaunch after a bench) waits this long for health, or the config's
# `server_boot_s`. A model whose load, graph capture and KV offload pool take longer fails every such start at this
# default, and the change is blamed. Standalone, a server that died in its first seconds is still waited out to the
# end (only in component mode does the server's PID file tell Arbor it died), so the key is bounded.
SERVER_BOOT_S = 600
SERVER_BOOT_MAX_S = 3600
# The config's `agent_turn_minutes`: how long one turn of the proposing agent runs before the harness ends it and
# starts the next turn of the same iteration. Off without the key. A note sent to a session waits for the agent's
# next prompt, and a proposing turn can run for hours: with the key, that wait has this bound. The bound counts
# from the turn's first message from its model (claude_loop ``_turns_within``): a wait for a model out of reach is
# not the turn's, and ends as without the key. No shorter than
# this: a turn that is ended has to read its prompt and the tree again before it goes on.
AGENT_TURN_MIN_MINUTES = 10

# Every phase ends this long before the deadline, and an iteration starts only
# if it ends by then: time to stop our own server (up to two minutes, never
# SIGKILL) and write the exit record before the host's own deadline.
DEADLINE_MARGIN_S = 180

HEARTBEAT_S = 300
# The phase watchdog (arbor.host 2.4): a phase that runs this long past its cap is stuck, not slow. The grace is the
# time the harness's own cut-off may take to unwind: a turn cancelled, a server stopped, the tree restored.
PHASE_GRACE_S = 900
# How often the heartbeat's thread looks at the phase's deadline.
WATCH_S = _MINUTE_S
# Once the watchdog fires, the process is gone this soon, whatever the stuck code holds.
STUCK_EXIT_S = _HALF_MINUTE_S
# iter_N/stuck.json: the phase the watchdog found stuck, which the next start's booking of the iteration cites.
STUCK_FILE = "stuck.json"

# SIGTERM: MB grants 30 s before SIGKILL. The driver is gone by then whatever
# the code it interrupted does, and waits this long for our server's group.
SIGTERM_EXIT_S = 25
SIGTERM_SERVER_WAIT_S = 15
