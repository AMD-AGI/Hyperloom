# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""EnablementRound: per-round enablement state, nested in SharedState."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from hyperloom.inference_optimizer.grid_server_args import dedupe_extra_server_args

#: Observations of this KEEP replace the previous KEEP's, including when a probe
#: could not run.
_KEEP_OBSERVED_FIELDS = (
    "environment_closure",
    "installed_versions_at_keep",
)

#: What ``last_refused_source_changes`` holds for what ``--no-source-changes`` refuses when the specialist
#: delivers it, ahead of its round: a targeted build it asked for, a proposal naming a file of the session.
_REFUSED_BUILD = "a targeted build"
_REFUSED_SESSION_FILE = "a proposal that names a session file"
_REFUSED_ON_DELIVERY = (_REFUSED_BUILD, _REFUSED_SESSION_FILE)
#: The round statuses the lane rearms on: the round moved the lane forward.
_GROUND_STATUSES = frozenset({"kept", "advanced"})


@dataclass
class EnablementRound:
    """State scoped to a single enablement repair attempt."""

    # Eval-origin enablement carriers: set when the first baseline runs but its accuracy eval fails, so the enablement
    # pump/gate can reconstruct the trigger and re-run the same eval contract.
    origin: str = ""
    accuracy_floor: float = 0.0
    probe_config_path: str = ""
    baseline_eval_kind: str = ""
    # Set on an eval-origin KEEP: the patch passed the gate but a genuine baseline must revalidate accuracy before the
    # run is considered enabled.
    validation_pending: bool = False
    # ``launch_log``: captured launch/traceback text when baseline cannot launch.
    launch_log: str = ""
    launch_observation_path: str = ""
    succeeded: bool = False
    # Task id of the most recently completed enablement specialist round.
    last_specialist_task_id: str = ""
    # Authoritative per-round record: list of {"patches": [...], "artifacts": [...]} dicts, one entry per accepted
    # round in order. kept_patches and kept_artifacts are derived from this list and kept for downstream
    # compatibility.
    kept_rounds: list = field(default_factory=list)
    # Flat ordered deduped patch paths derived from kept_rounds; re-applied as a base before the next round's patch.
    kept_patches: list = field(default_factory=list)
    # Framework source tree the kept patches were applied against.
    framework_root: str = ""
    # Ordered, deduped allowlisted env-setup shell commands prior rounds ran; re-run idempotently by integrate_patch
    # before applying patches and booting.
    setup_commands: list = field(default_factory=list)
    # Path to the materialized config produced by the KEEP'd candidate bench.
    accepted_config_path: str = ""
    # Env/arg layers the KEEP'd bench ran with; replayed by the revalidation baseline.
    accepted_config: dict = field(default_factory=dict)
    # Task identity for the current revalidation baseline task.
    revalidation_task_id: str = ""
    # Monotonically increasing counter for fresh revalidation idempotency keys.
    revalidation_generation: int = 0
    active_runtime: dict = field(default_factory=dict)
    attempt_runtimes: list = field(default_factory=list)
    kept_stack_action: dict = field(default_factory=dict)
    # Off-loop targeted-build state.
    build_manifest: list = field(default_factory=list)
    last_build_failure: dict = field(default_factory=dict)
    # Why the last round's patches were all dropped for absent targets; injected into the next round's mandate so it
    # stops writing diffs that cannot apply.
    last_grounding_drop_reason: list = field(default_factory=list)
    # Sanitized setup commands the last round proposed that are not package/tool
    # installation; injected into the next round's mandate so it stops
    # re-authoring a command the replay refuses to run.
    last_setup_refusals: list = field(default_factory=list)
    # Env names the last round's patch read and nothing set, seen on a round
    # whose bench came out inert; injected into the next round's mandate as a
    # lead on why the patched path never ran, not as a finding about the code.
    last_inert_round_env_reads: list = field(default_factory=list)
    # Serialized ApplyFeedback records from the last round's failed ``git apply``
    # (stderr, reject hunks, target source window), injected into the next
    # round's mandate so it re-grounds instead of resubmitting the same diff.
    last_apply_feedback: list = field(default_factory=list)
    # What the last round delivered that ``--no-source-changes`` refuses (patches, a runtime, a build request, a
    # proposal naming a session file). The lane stops on it: another round would author a change that is refused
    # again.
    last_refused_source_changes: list = field(default_factory=list)
    # Whether the last round's kept patches targeted more than one source tree;
    # injected into the next mandate so the specialist splits them per round.
    patches_span_multiple_roots: bool = False
    # Flat ordered deduped artifact dicts derived from kept_rounds (last-wins per
    # target); used for the specialist mandate note.
    kept_artifacts: list = field(default_factory=list)
    # Append-only, one row per ATTEMPTED setup execution. Parallel to
    # setup_commands, which stays a deduped command list: a command that ran
    # twice, or ran and failed, has no representation there at all.
    setup_executions: list = field(default_factory=list)
    # Version assertions observed AT the KEEP, after every mutation that reaches
    # the launched image.
    installed_versions_at_keep: dict = field(default_factory=dict)
    # {interpreter_tag, interpreter, distributions} of the accepted runtime.
    environment_closure: dict = field(default_factory=dict)
    # The same observation, read once before the stack's first setup command.
    # Never replaced.
    environment_closure_baseline: dict = field(default_factory=dict)

    def record_closure_baseline(self, closure: Mapping[str, Any]) -> bool:
        """Record the closure observed before any setup command ran; return whether this call recorded it.

        Refused once a setup execution is on the ledger: a reading taken after an
        install already names the changed versions as the starting point, and a
        diff against it would report nothing changed.
        """
        if self.environment_closure_baseline or self.setup_executions or not closure:
            return False
        self.environment_closure_baseline = dict(closure)
        return True

    def record_accepted_config(self, config: Mapping[str, Any]) -> None:
        """Record the configuration the accepted launch runs with.

        ``extra_server_args`` is deduped here rather than at each writer: the
        server hard-errors on a repeated flag.
        """
        cfg = dict(config)
        if cfg.get("extra_server_args"):
            cfg["extra_server_args"] = dedupe_extra_server_args(str(cfg["extra_server_args"]))
        self.accepted_config = cfg

    def record_round_defects(self, result: Mapping[str, Any]) -> None:
        """Record the structural defects of the round just settled, for the next mandate.

        Written from a clean round too, so no defect outlives its own round.
        """
        self.last_grounding_drop_reason = [str(d) for d in (result.get("patches_dropped_by_grounding") or [])[:8]]
        self.last_apply_feedback = [fb for fb in (result.get("retry_feedback") or [])[:5] if isinstance(fb, dict)]
        self.last_setup_refusals = [str(c) for c in (result.get("setup_commands_refused") or [])[:8]]
        self.last_inert_round_env_reads = [str(n) for n in (result.get("inert_round_env_reads") or [])[:8]]
        self.patches_span_multiple_roots = bool(result.get("patches_span_multiple_roots"))
        refused = [str(c) for c in (result.get("source_changes") or [])[:8]]
        # What was refused when the specialist delivered it came ahead of this result of the same round: only a
        # round that bought ground answers it.
        if str(result.get("status") or "") not in _GROUND_STATUSES:
            refused += [c for c in self._refused_on_delivery() if c not in refused]
        self.last_refused_source_changes = refused

    def note_refused_build_request(self) -> None:
        """Record that this round's specialist asked for a targeted build ``--no-source-changes`` refuses."""
        self._note_refused_on_delivery(_REFUSED_BUILD)

    def note_refused_session_file_proposal(self) -> None:
        """Record that this round's specialist proposed a setting naming a session file, dropped at admission."""
        self._note_refused_on_delivery(_REFUSED_SESSION_FILE)

    def _refused_on_delivery(self) -> list[str]:
        """What is held of this round's refusals at delivery; the gate's own findings are a settled round's."""
        return [c for c in self.last_refused_source_changes if c in _REFUSED_ON_DELIVERY]

    def _note_refused_on_delivery(self, what: str) -> None:
        self.last_refused_source_changes = [*(c for c in self._refused_on_delivery() if c != what), what]

    def record_launch_observation(self, *, log: str, observation_path: str) -> None:
        """Record the boot the next enablement round authors against.

        Text and path are written together because integrate_patch grades a
        round against this observation; a path left from an earlier boot would
        grade it against someone else's wall.
        """
        self.launch_log = log
        self.launch_observation_path = observation_path

    @property
    def accepts_rounds(self) -> bool:
        """Whether a result can still advance the lane: it has neither succeeded nor opened its revalidation."""
        return not self.succeeded and not self.validation_pending

    @property
    def accepted_extra_envs(self) -> dict[str, str]:
        """The env overrides every launch re-applies on top of the base config."""
        return dict((self.accepted_config or {}).get("extra_envs") or {})

    @property
    def accepted_extra_server_args(self) -> str:
        """The server args every launch re-applies on top of the base config."""
        return str((self.accepted_config or {}).get("extra_server_args") or "").strip()

    def stack_setup_commands(self, commands: Iterable[str]) -> None:
        """Append the commands not yet on the stack, in the order they ran."""
        self.setup_commands = list(dict.fromkeys([*self.setup_commands, *commands]))

    def push_kept_round(self, *, task_id: str, patches: Iterable[str], artifacts: Iterable[dict]) -> None:
        """Append one accepted round and re-derive the flat projections from every round.

        Artifacts dedupe last-wins per target so a later round supersedes an
        earlier fix to the same file. The round's ``task_id`` is stored with it:
        it names the round's archive directory.
        """
        self.kept_rounds = [
            *self.kept_rounds,
            {"task_id": task_id, "patches": list(patches), "artifacts": [dict(a) for a in artifacts]},
        ]
        self.kept_patches = list(dict.fromkeys(p for rnd in self.kept_rounds for p in rnd["patches"]))
        self.kept_artifacts = list({a["target"]: a for rnd in self.kept_rounds for a in rnd["artifacts"]}.values())

    def record_keep(self, result: Mapping[str, Any]) -> None:
        """Persist a KEEP's observations.

        ``result`` is the integrate result, which reports each record as
        ``enablement_<field>``.
        """
        for name in _KEEP_OBSERVED_FIELDS:
            setattr(self, name, result.get(f"enablement_{name}") or {})

    def stack_files(self) -> set[str]:
        """Every file the accepted stack still reads: its patches and the sources of its artifacts."""
        return {*(str(p) for p in self.kept_patches), *(str(a["source"]) for a in self.kept_artifacts)}

    def last_execution_seq(self) -> int:
        """Return the highest ``seq`` already in the durable setup ledger."""
        return max((row["seq"] for row in self.setup_executions), default=0)

    def append_setup_execution(self, row: dict[str, Any]) -> None:
        """Append one execution row to the append-only ledger."""
        self.setup_executions.append(row)

    def mark_setup_round(self, round_task_id: str, disposition: str, *, accepted: bool) -> None:
        """Record a round's outcome onto its ledger rows, its membership and its presence.

        A round with no task id of its own claims no rows: leaving them
        ``unreported`` states that no lane observed them.

        Presence is per occurrence and succession is a separate fact: an entry *is*
        an entry of the accepted round, while another occurrence of the same digest
        merely reproduces its effect. Keying both off the command string would let a
        failed occurrence be certified by a later successful one.

        Only one round terminates the lane, so an accepted round takes presence away
        from whichever earlier round held it: leaving it standing would let a stale
        row answer for a command the validated launch never ran.
        """
        if not round_task_id:
            return
        rows = [dict(row) for row in self.setup_executions]
        for row in rows:
            own = row["round_task_id"] == round_task_id
            if own:
                row["round_disposition"] = disposition
            if own or accepted:
                # Membership, not effect: a round whose every reached command failed
                # is still the round the lane accepted.
                row["at_accepted_round"] = own and accepted
                row["present_at_final_launch"] = own and accepted and row["outcome"] == "applied"
        if accepted:
            replayed = {row["cmd_digest"] for row in rows if row["present_at_final_launch"]}
            for row in rows:
                row["replayed_at_final_launch"] = row["cmd_digest"] in replayed
        self.setup_executions = rows

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EnablementRound":
        """Construct from a raw mapping; unknown keys dropped, missing keys default."""
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in known}
        return cls(**filtered)
