# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: what the loop's functions hand each other: an iteration, a turn, the bench and the judge as values.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from arbor.lifecycle import owed as _owed
from arbor.state import CampaignState

from arbor.policy.claude_loop.values import _DEFAULT_THRESHOLD_REL


# ── What the booking functions take ─────────────────────────────────────────


@dataclass(frozen=True)
class _Pass:
    """The iteration at hand, for the functions that book it: the campaign's state, its config, the container it
    serves in, the session's directory and the iteration's number. Made once the five are known, and made again
    where ``state`` is bound to another object (``run_iteration`` loads it again after its first step), so no value
    holds a state the iteration no longer writes to."""

    state: CampaignState
    config: dict
    container: str
    session_dir_p: Path
    iteration: int


@dataclass(frozen=True)
class _Said:
    """What a caller says of an iteration that ended before the gate, for ``_settle``: the change and the reason,
    which every caller says; the claim's class ("B" when none is named) and the ledger records the iteration wrote;
    ``tell``, what a REVERT's result carries beside its decision; and ``stop``, ABORTED.md's message when the outcome
    ends the run (the reason without one)."""

    change: str
    reason: str
    claim_class: str = "B"
    findings: list | None = None
    tell: dict | None = None
    stop: str | None = None


@dataclass(frozen=True)
class _Proposed:
    """What the iteration's turn proposed, where a function takes the two together: the change it named and the
    class it claimed for it."""

    change: str
    claim_class: str


@dataclass(frozen=True)
class _Symptom:
    """A serving failure as the classifier is told of it (arbor/outcome.py): the phase it was seen in, its symptom,
    and whether the server still answers (``liveness``)."""

    phase: str
    symptom: str
    liveness: str


@dataclass(frozen=True)
class _Seen:
    """What was seen of a server lost under load, which a caller says whole or not at all: ``load``, the failure
    came under load, so a control runs the pack's correctness check too; ``lost``, the lost server's evidence
    (``_server_lost``); ``measurement``, the pack's measurement block, for the signals a kept tree's own serves are
    read for."""

    load: bool
    lost: dict | None
    measurement: dict | None


@dataclass(frozen=True)
class _Results:
    """What an iteration's measurement left, as a lost server is asked about it (``_server_lost``): the bench's
    output, the correctness check's result (None where none ran), and the metric's key in the bench's output."""

    bench_output: dict
    correctness: dict | None
    metric_key: str


@dataclass(frozen=True)
class _Rejected:
    """A rejected iteration as the dead end written for it names it (``_synthesize_dead_end``): its number, its
    change, the reason it was reverted, the gate's result (arbor/measure/gate.py), and the class the change
    claimed."""

    iteration: int
    change: str
    reason: str
    gate: Any
    claim_class: str


# ── What the turn's functions take ──────────────────────────────────────────


@dataclass(frozen=True)
class _Asks:
    """What an agent turn asks beside its prompt, its working directory, its tools and its label (``_run_claude``):
    the ``skills`` it may use and the ``plugins`` that hold a family's; ``dirs``, the directories it may write in
    beside its working directory; ``owed``, what the turn owes (``_Owes``), which the turn fills; ``uses``, the
    iteration's record of the skills its own turns used (arbor/records/usage.py ``Turns``); and ``not_asked``, why the turn
    is asked for no pick (``_not_asked``), None where it is asked or the pick is no question of this turn's."""

    skills: list[str] | None = None
    plugins: list[str] | None = None
    dirs: list[str] | None = None
    owed: _Owes | None = None
    uses: Any = None
    not_asked: str | None = None


#: A turn that asks nothing beside its prompt, its working directory, its tools and its label.
_ASKS_NOTHING = _Asks()


@dataclass(frozen=True)
class _SetUp:
    """What one start of a turn through the agent SDK is set up with (``_set_up_turn``), for the rest of that
    start (``_run_claude_once``): the SDK's ``options``; the turn's ``tag``, which every process the turn starts
    carries when the SDK takes ``env`` (``tagged``); ``box``, the container the turn reaches, with its processes
    as they were listed ``before`` the turn, both None for a kept turn and a campaign without a container;
    ``pinned``, the agents' model when the config pins one, else None; and ``stderr_lines``, the CLI's lines on
    its stderr, which the options' callback fills as the turn runs, up to a bound."""

    options: Any
    tag: str
    tagged: bool
    box: str | None
    before: dict | None
    pinned: str | None
    stderr_lines: list[str]


@dataclass(frozen=True)
class _Reads:
    """What each message of a turn's stream is read with (``_read_message``): the turn's ``label``; what the turn
    ``asks`` (``_Asks``: its skills, its dues, its record of uses); ``pinned``, the agents' model when the config
    pins one, else None; the turn's ``meter`` (arbor/records/turn_metrics.py), None for a bare start; and its ``reach``
    (``_Reach``), None for a turn under no bound of its own."""

    label: str
    asks: _Asks
    pinned: str | None
    meter: Any
    reach: Any


@dataclass
class _Stream:
    """What the stream of one start of a turn has left so far (``_read_message``): ``text_parts``, the text blocks
    of the assistant's messages, which are the turn's output; ``sdk_errors``, the CLI's own error results and the
    words of its synthetic model, each cut short; ``not_agents``, the count of text blocks in messages that are
    not an assistant's; and ``warned``, the models that are not the pinned one and were said so already."""

    text_parts: list[str] = field(default_factory=list)
    sdk_errors: list[str] = field(default_factory=list)
    not_agents: int = 0
    warned: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class _Watch:
    """The bench turn's watch, which a caller says whole or not at all (``_run_phase``): ``done``, the bench's
    output file, at whose writing the harness ends the turn (``_until_done``); ``floor_minutes``, the length the
    pack declares for its bench, which the turn's bound is never under (component.turn_seconds); ``bench_dir``,
    the iteration's directory where the bench is detached, so that a bench that outlives its turn is waited
    for there, else None; and ``company``, asked during that wait whether the campaign's own work shares the
    node, else None."""

    done: Path
    floor_minutes: float | None
    bench_dir: Path | None
    company: Any


@dataclass(frozen=True)
class _Turn:
    """The proposing turn's context, for the functions that say what the turn works on and what it owes, and for
    the judge (``_finalize_iteration``), which takes it too and does not read the map: the campaign; ``at``, the
    iteration at hand, whose state is the one this iteration writes to (the value is made after ``run_iteration``
    has loaded the state again, and holds no state beside the pass's); the Arbor checkout; and the map, None where
    the campaign has none."""

    campaign: Any
    at: _Pass
    arbor_root: str | Path
    map_doc: dict | None


# ── What the iteration's stages take ────────────────────────────────────────


@dataclass(frozen=True)
class _Iter:
    """The iteration as ``run_iteration`` was handed it and sets it up once (``_iter_set_up``), for its stages
    (``_iter_cleanup`` and those after it), each of which reads what it needs of it. What it was handed: the
    config's path, the Arbor checkout, the session's directory as a text, and the iteration's number. What it sets
    up: the session's directory as a path (``session_dir_p``); the campaign with its ``config``, and of that the
    ``container``, the ``workspace`` and the server's ``port``; the iteration's own directory (``iter_dir``); when
    it started, by the wall clock (``iter_start_ts``) and by the clock that does not step (``iter_start_mono``);
    its ``scope`` as captured at its start, which is the kept tree's (arbor/measure/scope.py); and the cards the
    config leases (``gpu_ids``), None where it names none. It holds no state: the state is loaded again in Step 1,
    and the pass (``_Pass``) names the one the iteration writes to."""

    config_path: str
    arbor_root: str
    session_dir: str
    iteration: int
    session_dir_p: Path
    campaign: Any
    config: dict
    container: str
    workspace: str
    port: Any
    iter_dir: Path
    iter_start_ts: float
    iter_start_mono: float
    scope: dict | None
    gpu_ids: list[int] | None


@dataclass(frozen=True)
class _Begun:
    """What Step 1 leaves (``_iter_begin``), for the proposing turn's prompt (``_iter_prompt``): ``at``, the
    iteration at hand with the state loaded again after ``cmd_begin``, which is the one this iteration writes to
    from there on; the map as it stands then (``map_doc``), None where the campaign has none; and the ``program``
    as rendered."""

    at: _Pass
    map_doc: dict | None
    program: str


@dataclass(frozen=True)
class _Prompted:
    """What the proposing turn is prompted with and runs under, made before it (``_iter_prompt``), for the turn
    (``_iter_turn``) and the Steps after it: the turn's ``context`` (``_Turn``); its ``chapter``, None where the
    campaign has none, and that chapter's skills (``turn_skills``); ``turn_start``, where each repository stood
    before the turn, to which what the turn commits by itself is folded back; the turn's ``prompt`` and the
    ``program``, each with a revisit's brief in front where the iteration is one; ``not_asked``, why the turn is
    asked for no pick (``_not_asked``), read from the prompt before the brief; the lifecycle's ``scene``; the
    ``plugins`` that hold a family's skills; ``uses``, the iteration's record of the skills its own turns use
    (arbor/records/usage.py ``Turns``); and ``note_fire``, the function that fires a delivered note's trigger."""

    context: _Turn
    chapter: str | None
    turn_skills: list[str] | None
    turn_start: dict[str, str]
    prompt: str
    program: str
    not_asked: str | None
    scene: Any
    plugins: list[str]
    uses: Any
    note_fire: Any


@dataclass(frozen=True)
class _Edited:
    """What the proposing turn left (``_iter_turn``), for the Steps after it: ``prompted``, what the turn was
    prompted with (its context, where the repositories stood before it, the record of what its turns use, its
    chapter); whether it was a chapter's own turn (``chapter_turn``); what the forge's step left (``forged``), {}
    where it did nothing or a chapter's turn ran; what the proposing turn ``owes``, None for nothing and for a
    chapter's turn, and what each of a chapter's own turns owes (``chapter_owes``); what the turn said
    (``agent_output``); and the ``change`` it named and the class it claimed for it (``claim_class``), which
    ``_iter_claim`` gives again as "B" where a probe past its budget is held to the bar."""

    prompted: _Prompted
    chapter_turn: bool
    forged: dict
    owes: _Owes | None
    chapter_owes: list[_Owes]
    agent_output: str
    change: str
    claim_class: str


@dataclass(frozen=True)
class _Served:
    """The server as Step 4 leaves it, healthy, for the bench (``_iter_serve``): ``arm``, the live server's
    comparison with the arm's claim (arbor/measure/armcheck.py), None where the pack turned the check off; read
    again where the server was started again for a cold cache (``_iter_cold_cache``)."""

    arm: dict | None


@dataclass(frozen=True)
class _BenchSetUp:
    """What the iteration's bench is set up with (``_iter_bench_prompt``), read before its prompt is built: the
    pack's ``bench_script``; ``comp``, the server runs on this host (component mode), and so does the bench;
    ``session_mount``, the container's path of the session's parent directory; ``bench_output_path``, the path of
    the bench's output file as the bench is told it, under that mount in a container; and ``metric_key``, the
    metric's key in the bench's output."""

    bench_script: str
    comp: bool
    session_mount: str
    bench_output_path: str
    metric_key: str


@dataclass(frozen=True)
class _BenchParts:
    """The parts the bench turn's prompt is put together from (``_iter_bench_words``), as the bench's start and wait
    left them (``_iter_bench_detach``): ``head``, where the server's log is read, with the component's rules on
    this host; ``bench_line``, what the bench is; ``run_block``, step 1, the bench's commands or the detached
    start of the script that holds them; ``bench_wait``, the harness's wait script the turn runs, and
    ``waits_for``, what that wait ends on; ``watch``, the command that shows progress; ``restart``, how the server
    is started again and waited for; ``bench_repeats``, the number of replays; whether step 1 is ``detached``;
    ``reads_after``, the host's command alone is detached and the turn reads its result once it has ended; and
    ``host_bench``, the host's own bench command, None where the pack's bench runs."""

    head: str
    bench_line: str
    run_block: str
    bench_wait: Path
    waits_for: str
    watch: str
    restart: str
    bench_repeats: int
    detached: bool
    reads_after: bool
    host_bench: str | None


@dataclass(frozen=True)
class _BenchRun:
    """How the iteration's bench is run and read (``_iter_bench_prompt``), for its turn (``_iter_bench_turn``) and
    the reading of what it left (``_iter_bench_checks``): the turn's ``prompt``; what the bench was set up with
    (``setup``); the pack's ``measurement`` block, as the prompt was built from it; whether the bench is
    ``detached``, so that the harness waits for one that outlives its turn; and ``host_bench``, the host's own
    bench command, None where the pack's bench runs."""

    prompt: str
    setup: _BenchSetUp
    measurement: dict
    detached: bool
    host_bench: str | None


@dataclass(frozen=True)
class _Benched:
    """What the bench left (``_iter_bench_checks``), for the correctness check and the judge
    (``_iter_correctness``): the bench's output as the harness read it (``bench_output``); ``arm``, the live
    server's comparison with the arm's claim as read after the bench, None where no check runs; ``relaunched``, the
    harness started the server again for the checks after the bench, so that read stands for what the bench
    measured; and ``scope``, the iteration's scope with the size the server ran at, where the bench ended well and
    both are known (``_iter_divisor``), else as it was captured."""

    bench_output: dict
    arm: dict | None
    relaunched: bool
    scope: dict | None


# ── What the judge's functions take ─────────────────────────────────────────


@dataclass(frozen=True)
class _Work:
    """Where the iteration worked and what its turn said, for the judge (``_finalize_iteration``) and the switch
    check at a KEEP (``_check_switches``): the workspace it changed, the iteration's own directory, the proposing
    turn's output, and when the iteration started, 0.0 where not said (what was written outside the tree since then
    is this iteration's)."""

    workspace: str
    iter_dir: Path
    agent_output: str
    iter_start_ts: float = 0.0


@dataclass(frozen=True)
class _Measured:
    """What the iteration's measurement left, for the judge (``_finalize_iteration``): the bench's output and the
    correctness check's result; ``arm``, the live server's comparison with the arm's claim
    (arbor/measure/armcheck.py), None where no server ran or the pack turned the check off; ``scope``, the
    iteration's image and operating point (arbor/measure/scope.py), stamped on the dead ends it records; and
    ``served_healthy``, the harness saw this iteration's server answer its health check (the full path), so a server
    that answers nothing after a failure hung or died under the change (``_server_lost``)."""

    bench_output: dict
    correctness: dict
    arm: dict | None = None
    scope: dict | None = None
    served_healthy: bool = False


@dataclass(frozen=True)
class _Judged:
    """What the judge was handed (``_finalize_iteration``), for its stages (``_judge_evidence`` and those after it),
    each of which reads what it needs of it: the proposing ``turn``'s context, what the turn ``proposed``, where the
    iteration did its ``work``, and what was ``measured``."""

    turn: _Turn
    proposed: _Proposed
    work: _Work
    measured: _Measured


@dataclass(frozen=True)
class _Gathered:
    """The evidence, everything the judge works out before the gate is asked (``_judge_evidence``): ``scope``, the
    iteration's image and operating point as the bench refined it, with the bundle when one is declared; whether
    the validators stand as they were pinned (``integrity_ok``), what that check said (``integrity_reason``) and
    each pinned file that ``moved``; ``git_diff``, the iteration's diff with the other editable trees';
    ``out_of_tree_block``, the block that lists what it wrote outside the tree, "" for nothing; whether a server
    ``served``; ``pair``, the arm's settings before and after its commit, None where they were not read; the
    ``bundle`` the turn declared, None where it declared none, and ``claimed_bundle``, the same where the pack
    allows bundles, else None; ``finding_ids``, the ledger records the turn wrote; ``arm_mode``, the policy's arm
    check; ``stability``, the evidence of a FIX-STABILITY claim, None for another class; the pack's
    ``measurement_block``; ``match``, the readings on the requests both runs completed, and ``guard_check``, what
    the host's guards say, None where the bench did not end well; whether a lost server was ``asked`` for and what
    it showed (``lost``); the ``node``'s evidence; and ``first_sample``, the first reading of a change this
    iteration measures a second time, None where it is no second sample."""

    scope: dict | None
    integrity_ok: bool
    integrity_reason: str
    moved: dict[str, tuple[str, str]]
    git_diff: str
    out_of_tree_block: str
    served: bool
    pair: tuple[dict, dict] | None
    bundle: dict | None
    claimed_bundle: dict | None
    finding_ids: list
    arm_mode: str
    stability: dict | None
    measurement_block: dict
    match: dict | None
    guard_check: dict | None
    asked: bool
    lost: dict | None
    node: dict
    first_sample: dict | None


@dataclass(frozen=True)
class _Ruling:
    """The verdict as it stands at a stage of the judge: the ``decision`` and its ``reason``; ``gate``, the gate's
    result (arbor/measure/gate.py), the same object all along; ``out``, the outcome the row's cause was read from;
    ``accuracy``, the accuracy check's result, None where none ran; ``restored``, whether a control put the kept
    tree back already; and ``finding_ids``, the ledger records that stand for the iteration. A check that changes
    the verdict gives a new value."""

    decision: str
    reason: str
    gate: Any
    out: Any
    accuracy: dict | None
    restored: bool
    finding_ids: list


@dataclass(frozen=True)
class _Shown:
    """What the critic is shown of the iteration (``_build_critic_prompt``): the diff, the bench's output and the
    correctness check's result; the proposing turn's output, "" where there is none; ``out_of_tree_block``, the
    block that lists what the iteration wrote outside the tree, and ``arm_block``, the arm check's block
    (arbor/measure/armcheck.py), each "" where there is none; ``bundle``, the bundle the turn declared
    (arbor/measure/bundles.py), None where it declared none; and ``accuracy``, the accuracy check's result
    (arbor/measure/accuracy.py), None where none ran."""

    git_diff: str
    bench_output: dict
    correctness: dict
    agent_output: str = ""
    out_of_tree_block: str = ""
    arm_block: str = ""
    bundle: dict | None = None
    accuracy: dict | None = None


@dataclass(frozen=True)
class _Gated:
    """What the harness decided before the critic is asked (``_build_critic_prompt``): whether the validators stand
    as they were pinned, and what that check said; ``threshold``, the gate's relative threshold for a class-B claim;
    the class the change claimed, and the change; the gate's decision and its reason; and ``constraints``, the pack's
    rules, which say what each class may claim, None where none are given."""

    integrity_ok: bool
    integrity_reason: str
    threshold: float = _DEFAULT_THRESHOLD_REL
    claim_class: str = "B"
    change: str = ""
    gate_decision: str = ""
    gate_reason: str = ""
    constraints: list[str] | None = None


@dataclass(frozen=True)
class _CriticForm:
    """The form of the critic's prompt (``_build_critic_prompt``): ``template``, the file its instructions are read
    from, None for the built-in one; and ``paths``, the iteration's directory and the session's (``iteration``,
    ``session``), which the prompt names so that the critic reads the records there instead of searching for them,
    None where it names neither."""

    template: Path | None = None
    paths: dict | None = None


#: The built-in template, and no directory named for the records.
_BUILT_IN_FORM = _CriticForm()


# ── What the host's bench steps take ────────────────────────────────────────


@dataclass(frozen=True)
class _BenchPlace:
    """Where the host's bench runs and writes (``_host_bench_steps``): the server's port; the iteration's directory,
    under which each replay gets a directory of its own; and the path of the bench's output file."""

    port: Any
    iter_dir: Any
    bench_output_path: str


@dataclass(frozen=True)
class _BenchMetric:
    """What the host's bench is read for (``_host_bench_steps``): the metric's key in the bench's output; the number
    of replays, whose mean is booked when there are several; and ``secondary_key``, the pack's second metric,
    recorded beside the first when the client gives it, None where the pack names none."""

    metric_key: str
    repeats: int
    secondary_key: str | None = None


@dataclass(frozen=True)
class _HostRun:
    """How the host's bench command is run and read (``_host_bench_steps``): ``read``, what the harness takes from
    the client's report by path (``component.bench_read``), None where the agent reads the metric itself;
    ``detached``, the replays go into a script the agent starts detached and reads after (without ``read``); and
    ``unset``, the line that takes the variables holding a credential out of that script's environment
    (arbor/secret_env.py ``unset_words``), "" for none."""

    read: dict | None = None
    detached: bool = False
    unset: str = ""


#: The host's command run in the agent's own shell, the agent reading the metric itself.
_HOST_RUN_PLAIN = _HostRun()


@dataclass
class _Owes:
    """What one agent turn owes (``owed.owes``), and what the turn did about it: the main agent's ``Skill`` and
    ``Read`` calls as its hooks saw them, and how often its end was held.

    ``checked`` is false when nothing could see the calls (an agent backend or SDK without hooks, a stubbed turn):
    the turn is then judged as it always was, and its row says ``unchecked``. ``missing``: the owed skills the turn
    did not load. It cannot use those, so it is not held for them, and they are ``unchecked`` too.

    A skill owed before the turn reads the campaign's code (an entry ``at: read``) is owed once the turn makes a
    call that reads it (``reads``), whether that call had to wait or the skill was used before it: ``issued`` holds
    the Skill and Read calls as the agent made them, which is what lets a read pass, and ``denials`` how often a
    read was refused for each skill. A turn that read no code owes such a skill nothing, and its row does not name
    it.

    ``refuses`` is false for a chapter's own turn (the dossier's, the map's): what it leaves unpaid is recorded and
    carried to the next turn, and nothing of the turn is discarded.

    One object holds an iteration's proposing turns. Where the harness ends a turn at the config's
    ``agent_turn_minutes`` the next one starts cold, and its gate starts afresh (``next_turn``)."""

    entries: list[dict]
    calls: list[dict] = field(default_factory=list)
    holds: int = 0
    checked: bool = False
    unchecked_why: str = ""
    missing: set = field(default_factory=set)
    issued: list[dict] = field(default_factory=list)
    reads: set = field(default_factory=set)
    denials: dict = field(default_factory=dict)
    refuses: bool = True

    def due(self, entry: dict) -> bool:
        """Whether the turn owes this skill by now: from its start, or since it made a call that reads the code."""
        return entry.get("at") != _owed.AT_READ or entry["skill"] in self.reads

    def left(self) -> list[dict]:
        """The owed skills the turn could use and has not used, so far."""
        return [
            e for e in self.entries if self.due(e) and e["skill"] not in self.missing and not _owed.pays(e, self.calls)
        ]

    def costs(self, entry: dict) -> bool:
        """Whether leaving this skill unused refuses the turn's change."""
        return self.refuses and entry.get("unpaid", _owed.REFUSE) == _owed.REFUSE

    def refused(self) -> list[dict]:
        """The skills left unused whose skill says that refuses the turn's change; none when nothing was checked."""
        if not self.checked:
            return []
        return [e for e in self.left() if self.costs(e)]

    def next_turn(self) -> None:
        """The iteration goes on in a next turn, after the harness ended one at the config's ``agent_turn_minutes``
        (``_turns_within``). That turn starts cold: it has the tree and what is written down, not the content of a
        skill the ended turn called. So its gate starts afresh: what the ended turn issued lets no read of this
        turn pass, and a read is refused ``OWED_DENIALS`` times again. The iteration's account stays: its calls
        and its holds, which the row and the turn's end go by, and the reads that make a skill owed."""
        self.issued, self.denials = [], {}

    def record(self) -> list[dict]:
        """The row's ``skills_owed``: each owed skill, why it was owed, and ``used``, ``unpaid`` or ``unchecked``.
        A skill owed at the first read of the code is named when the turn read the code (``used`` when it had used
        the skill first), or when nothing could see the turn's reads."""
        out = []
        for e in self.entries:
            if self.checked and not self.due(e):
                continue
            if not self.checked or e["skill"] in self.missing:
                state = _owed.UNCHECKED
            else:
                state = _owed.USED if _owed.pays(e, self.calls) else _owed.UNPAID_STATE
            out.append({"skill": e["skill"], "why": e["why"], "state": state})
        return out
