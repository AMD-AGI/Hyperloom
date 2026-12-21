# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Arbor's components, and the suite of each: the code a component is, and the test files that hold it.

Each test file belongs to one component, the one it is about. The suite marks each test with its component's name
(conftest.py, ``pytest_collection_modifyitems``), so one suite, or a few, runs alone:

    python3 -m pytest arbor/tests evals/tests -m measure
    python3 -m pytest arbor/tests evals/tests -m "gate or ab or objective"

``test_components.py`` holds the map to the tree: every module of ``arbor/`` and every test file is in exactly one
component. ``scripts/dev/components.py`` prints the table per component: its code, its tests, their time and what
they cover.

A test file that drives the whole loop on stubs is the loop's (``loop``), even when it reads a row another component
wrote: its failure says the run broke, and the component suites say where.

The ``gpu`` marker is separate: a test that needs a GPU node is skipped unless it is asked for (``gpu/``).
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Component:
    """One component: what it decides, the code it is (globs under the repository's root), and its test files
    (names under ``arbor/tests/``, or a path from the root for one elsewhere)."""

    what: str
    sources: tuple[str, ...]
    tests: tuple[str, ...]


COMPONENTS: dict[str, Component] = {
    "loop": Component(
        "the run: its start, its passes, its end; the master and the worker; the phases, the watchdog, the exit "
        "record and the journal",
        (
            "arbor/__init__.py",
            "arbor/__main__.py",
            "arbor/records/__init__.py",
            "arbor/driver.py",
            "arbor/master/*",
            "arbor/launcher/worker.py",
            "arbor/roles.py",
            "arbor/component.py",
            "arbor/component_parts/*.py",
            "arbor/lifecycle/__init__.py",
            "arbor/cli/dry_run.py",
            "arbor/rawline.py",
        ),
        (
            "test_change_hands.py",
            "test_clock.py",
            "test_component_keeps.py",
            "test_component_mode.py",
            "test_component_robustness.py",
            "test_document.py",
            "test_ends.py",
            "test_events_fired.py",
            "test_harness_bounds.py",
            "test_harness_claims_e2e.py",
            "test_host_reads_text.py",
            "test_integration.py",
            "test_iteration_crashes.py",
            "test_iteration_exits.py",
            "test_iteration_safety.py",
            "test_lifecycle.py",
            "test_liveness.py",
            "test_loop_probes.py",
            "test_loop_units.py",
            "test_master_units.py",
            "test_no_deadline.py",
            "test_pass_admission.py",
            "run_real_loop.py",
            "test_rawline.py",
            "test_role_schemas.py",
            "test_roles.py",
            "test_sigterm.py",
            "test_start_stages.py",
            "test_switch.py",
            "arbor/tests/gpu/test_gpu_iteration.py",
        ),
    ),
    "launcher": Component(
        "the default host: commands run in turn, restarts, rolls; the CLI's check, makeup, plan and payload",
        (
            "arbor/launcher/*",
            "arbor/cli/*",
            "arbor/base_launch.py",
            "arbor/cli/caller.py",
            "arbor/cli/check.py",
            "arbor/lifecycle/makeup.py",
            "arbor/cli/plan.py",
        ),
        (
            "test_base_launch.py",
            "test_caller.py",
            "test_check_as_launched.py",
            "test_check_split.py",
            "test_check_status.py",
            "test_iterate.py",
            "test_launcher.py",
            "test_launcher_round.py",
            "test_launcher_units.py",
            "test_makeup.py",
            "test_payload.py",
            "test_plan.py",
            "test_trace_mark.py",
        ),
    ),
    "rounds": Component(
        "rounds of workers: slots, the dealer, the round's A/B hook and verdict, intake, the rolling hand-off",
        (
            "arbor/launcher/rounds.py",
            "arbor/launcher/dealer.py",
            "arbor/slots/*",
            "arbor/launcher/intake.py",
            "arbor/cluster/*",
        ),
        (
            "test_chunk_lib.py",
            "test_dealer.py",
            "test_delivered.py",
            "test_handoff.py",
            "test_handoff_time.py",
            "test_intake.py",
            "test_rounds.py",
            "test_rounds_builtin.py",
            "test_slots.py",
            "test_slots_carry.py",
            "test_slots_command.py",
            "test_slots_packages.py",
            "test_without_cluster.py",
        ),
    ),
    "integrate": Component(
        "the workspace and its trees: commits, reverts, the kept tree, builds, packages, merging workers' changes, "
        "retractions",
        (
            "arbor/launcher/integrate.py",
            "arbor/records/retraction.py",
            "arbor/execute/__init__.py",
            "arbor/execute/workspace.py",
            "arbor/execute/trees.py",
            "arbor/execute/kept.py",
            "arbor/execute/builds.py",
            "arbor/execute/packages.py",
            "arbor/execute/outside.py",
            "arbor/execute/flag_keeps.py",
        ),
        (
            "test_builds.py",
            "test_integrate.py",
            "test_integrate_merge.py",
            "test_integrate_units.py",
            "test_kept.py",
            "test_kept_walk.py",
            "test_landed_patch.py",
            "test_outside.py",
            "test_packages.py",
            "test_retraction.py",
            "test_trees.py",
            "test_trees_excludes.py",
            "test_workspace.py",
        ),
    ),
    "ab": Component(
        "the same-node A/B of two trees, its arms and flag sets, the measured noise bar and the cross-node scale",
        (
            "arbor/ab.py",
            "arbor/measure/noise.py",
            "arbor/measure/rebaseline.py",
            "arbor/execute/arms.py",
            "arbor/execute/flagsets.py",
        ),
        (
            "test_ab.py",
            "test_ab_arms.py",
            "test_ab_judge.py",
            "test_arms.py",
            "test_flagsets.py",
            "test_noise.py",
            "test_rebaseline.py",
        ),
    ),
    "measure": Component(
        "taking a reading: the bench and correctness runs, the server's checks (arm, company, guards, scope, "
        "integrity, accuracy, switches, stability) and the validator's pin",
        (
            "arbor/measure/*",
            "arbor/execute/bench.py",
            "arbor/execute/preflight.py",
            "arbor/benchmarks.py",
            "arbor/measure/host_platform.py",
            "arbor/cli/repin.py",
        ),
        (
            "test_accuracy_gate.py",
            "test_aiter_tables.py",
            "test_armcheck.py",
            "test_bench_read.py",
            "test_bench_run.py",
            "test_benchmark_plugin.py",
            "test_bundles.py",
            "test_cold_cache.py",
            "test_company.py",
            "test_correctness_check.py",
            "test_guards.py",
            "test_integrity.py",
            "test_keep_checks.py",
            "test_live.py",
            "test_live_flags.py",
            "test_matched.py",
            "test_host_platform.py",
            "test_per_gpu.py",
            "test_power_bench_env.py",
            "test_power_guard.py",
            "test_repin.py",
            "test_root_accuracy.py",
            "test_scope.py",
            "test_server_boot.py",
            "test_server_lost.py",
            "test_short_prompts.py",
            "test_stability.py",
            "test_switches.py",
            "test_weight_precision.py",
            "arbor/tests/gpu/test_gpu_smoke.py",
            "arbor/tests/gpu/test_gpu_rocm_smi.py",
            "test_gpu_tier_on_host.py",
        ),
    ),
    "gate": Component(
        "the verdict on a reading: keep, revert or not measured, by intent; what each ending is called and whose "
        "fault it is",
        ("arbor/measure/gate.py", "arbor/measure/intents.py", "arbor/outcome.py"),
        (
            "test_gate_bounds.py",
            "test_gate_classes.py",
            "test_intent_declaration.py",
            "test_intent_matrix.py",
            "test_intents.py",
            "test_matched_gate.py",
            "test_measure.py",
            "test_outcome.py",
            "test_secondary_bar_suspect.py",
        ),
    ),
    "objective": Component(
        "what is optimized and the bar: the objective, the sub-floor bundles",
        ("arbor/objective.py", "arbor/directions/subfloor.py"),
        ("test_objective.py", "test_objective_bar.py", "test_subfloor.py"),
    ),
    "state": Component(
        "the session's record: session.json and its rules, the ledger, usage, status, the metrics file and what a "
        "turn writes to it, what the session's rows write to it, the account of what the agents said and the "
        "choices they declared",
        (
            "arbor/state.py",
            "arbor/knowledge/ledger.py",
            "arbor/records/usage.py",
            "arbor/cli/status.py",
            "arbor/metrics.py",
            "arbor/records/turn_metrics.py",
            "arbor/records/row_metrics.py",
            "arbor/records/account.py",
            "arbor/records/decisions.py",
        ),
        (
            "test_account.py",
            "test_barren.py",
            "test_decisions.py",
            "test_ledger.py",
            "test_ledger_file.py",
            "test_metrics.py",
            "test_probe_outcome.py",
            "test_row_metrics.py",
            "test_state.py",
            "test_state_record.py",
            "test_turn_metrics.py",
            "test_usage.py",
        ),
    ),
    "checkpoints": Component(
        "checkpoints, restore, pause, fork, the session's lock, resume, and the queue of changes to measure again",
        ("arbor/checkpoints/*", "arbor/directions/revisit.py"),
        (
            "test_checkpoint_crashes.py",
            "test_checkpoints.py",
            "test_checkpoints_units.py",
            "test_resume_shared.py",
            "test_revisit.py",
        ),
    ),
    "inbox": Component(
        "what a host may tell a running session, and the triggers, callbacks and plugins a session's events reach",
        ("arbor/records/inbox.py", "arbor/triggers.py", "arbor/plugins.py"),
        ("test_inbox.py", "test_inbox_process.py", "test_triggers.py", "test_plugins.py"),
    ),
    "directions": Component(
        "the map: directions, map rounds, lanes, the map from a profile, the profile gate, the knob catalogue",
        ("arbor/directions/*", "arbor/directions/mapgen.py", "arbor/profile_gate.py", "arbor/measure/knobs.py"),
        (
            "test_direction_ops.py",
            "test_directions.py",
            "test_directions_length.py",
            "test_directions_provenance.py",
            "test_directions_split.py",
            "test_knobs_json.py",
            "test_lane_brief.py",
            "test_lane_plan.py",
            "test_map_pending.py",
            "test_mapgen.py",
            "test_profile_gate.py",
            "test_profile_gate_strict.py",
            "test_seeded_baseline.py",
            "test_upstream_survey.py",
        ),
    ),
    "review": Component(
        "the review gate: a new session waits for a person's approval",
        ("arbor/cli/review.py",),
        ("test_review_gate.py", "test_review_roadmap.py"),
    ),
    "skills": Component(
        "skills: the session's plugins, owed skills, conflicts, chapters, prompts, and the skills' own scripts",
        (
            "arbor/skills.py",
            "arbor/skillcheck.py",
            "arbor/lifecycle/owed.py",
            "arbor/lifecycle/conflicts.py",
            "arbor/chapters.py",
            "arbor/policy/prompts.py",
        ),
        (
            "test_aiter_new_kernels.py",
            "test_architecture_skill.py",
            "test_chapters.py",
            "test_ci_gap.py",
            "test_conflicts.py",
            "test_dossier_rules.py",
            "test_image_drift.py",
            "test_kbench.py",
            "test_kernel_tasks.py",
            "test_owed_pack_finding.py",
            "test_owed_skills.py",
            "test_owed_turn.py",
            "test_skill_families.py",
            "test_skills.py",
            "test_skills_this_tree.py",
            "test_upstream_prs.py",
        ),
    ),
    "agent": Component(
        "the agent's turns: the iteration policy, its caps, the processes a turn leaves, the waits a turn runs, "
        "the agent's connection and credentials",
        (
            "arbor/policy/__init__.py",
            "arbor/policy/claude_loop/*",
            "arbor/policy/waits.py",
            "arbor/execute/turns.py",
            "arbor/execute/watch.py",
            "arbor/secret_env.py",
        ),
        (
            "test_agent_bench_turn.py",
            "test_agent_booking.py",
            "test_agent_change.py",
            "test_agent_connect_retry.py",
            "test_agent_evidence.py",
            "test_agent_records.py",
            "test_agent_server_probes.py",
            "test_agent_serving.py",
            "test_agent_turn.py",
            "test_agent_turn_helpers.py",
            "test_pick_prompt.py",
            "test_request_accounting.py",
            "test_secret_env.py",
            "test_turn_bound.py",
            "test_turn_caps.py",
            "test_turn_leftovers.py",
            "test_turn_processes.py",
            "test_turns.py",
            "test_turns_docker.py",
            "test_verdict_lines.py",
            "test_waits.py",
            "test_watch.py",
            "arbor/tests/gpu/test_gpu_extended.py",
            "arbor/tests/gpu/test_gpu_server_ends.py",
            "arbor/tests/gpu/test_gpu_control.py",
            "arbor/tests/gpu/test_gpu_spec.py",
            "test_spec_reader.py",
        ),
    ),
    "pack": Component(
        "packs: loading, schema, extends, the rendered program, and the frameworks a pack serves with",
        ("arbor/pack/*", "arbor/frameworks/*"),
        (
            "test_agentx_bench.py",
            "test_agentx_clients.py",
            "test_agentx_correctness.py",
            "test_frameworks.py",
            "test_frameworks_parity.py",
            "test_pack.py",
            "test_pack_diff.py",
            "test_pack_eval_paths.py",
            "test_model_line_packs.py",
            "test_pack_extends.py",
            "test_pack_plugin.py",
            "test_pack_schema.py",
            "test_pack_units.py",
            "test_plan_pack.py",
            "test_render_history.py",
            "test_serving_knowledge_template.py",
            "test_serving_template.py",
            "test_serving_template_steps.py",
            "arbor/tests/gpu/test_gpu_agentx.py",
        ),
    ),
    "kb": Component(
        "knowledge and records: the knowledge cache and search, the dossier, collecting a session for the KB",
        ("arbor/knowledge/*", "arbor/collect/*", "arbor/dossier/*"),
        (
            "test_collect.py",
            "test_collect_entry.py",
            "test_collect_kb.py",
            "test_collect_knowledge.py",
            "test_collect_records.py",
            "test_dossier_fixes.py",
            "test_dossier_plugin.py",
            "test_kb.py",
            "test_kb_live.py",
            "test_knowledge.py",
            "test_knowledge_ask.py",
            "test_knowledge_golden.py",
            "test_knowledge_kernel_citations.py",
            "test_knowledge_owed.py",
            "test_knowledge_packages.py",
            "test_log_contract.py",
        ),
    ),
    "kernel": Component(
        "the kernel lane: stages, stretches, forges and their waves",
        (
            "arbor/stages/*",
            "arbor/stretch/*",
            "arbor/forge.py",
            "arbor/forge_adapters/*",
            "arbor/policy/kf_loop.py",
            "arbor/policy/evolve_asm/*",
        ),
        (
            "test_forge.py",
            "test_forge_adapter.py",
            "test_forge_adapter_kernel_agents.py",
            "test_forge_default_adapter.py",
            "test_forge_lane.py",
            "test_kernel_units.py",
            "test_kernelforge_package.py",
            "test_kf_loop.py",
            "test_stage_bounds.py",
            "test_stages.py",
            "test_stretch.py",
            "test_wave.py",
        ),
    ),
    "aklr": Component(
        "the AKLR native worker: automated kernel-level integration",
        ("arbor/policy/aklr_worker/*.py",),
        ("test_aklr_worker.py",),
    ),
    "host": Component(
        "the host contract and its client: the interface, its pages and changes, the commands a launcher hands Arbor",
        ("arbor/interface*.py", "arbor/host/*.py", "arbor/measure/commands.py", "arbor/contract.py"),
        (
            "test_commands.py",
            "test_component_job.py",
            "test_contract.py",
            "test_declared_interface.py",
            "test_host.py",
            "test_host_end.py",
            "test_interface.py",
            "test_interface_changes.py",
            "test_interface_guide.py",
            "test_interface_states.py",
            "test_journal_seq.py",
            "test_schema_shapes.py",
        ),
    ),
    "reporting": Component(
        "what people read: the dashboard, the outcome page, the profiler's reports",
        ("arbor/dashboard/*", "arbor/outcome_page.py", "arbor/profiling/*"),
        (
            "test_campaign_dashboard.py",
            "test_dashboard.py",
            "test_dashboard_collect.py",
            "test_outcome_page.py",
            "test_profiling.py",
            "test_reporting_units.py",
        ),
    ),
    "infra": Component(
        "the repository's own rules: the checks, the version, the terms guard, the settings file, the module names, "
        "the release branch",
        ("arbor/oss_guard.py", "arbor/version.py"),
        (
            "test_arbor_site.py",
            "test_checks_report.py",
            "test_components.py",
            "test_components_gpu_gate.py",
            "test_dev_checks.py",
            "test_fake_agent.py",
            "test_hyperloom_cut.py",
            "test_infra_units.py",
            "test_module_names.py",
            "test_oss_terms.py",
            "test_release_branch.py",
            "test_settings_file.py",
            "test_standins_reach.py",
            "test_suite_env.py",
            "test_version.py",
            "test_wsl_clock.py",
        ),
    ),
    "evals": Component(
        "the trace evals: capture, redaction, collect, metrics, report",
        ("evals/*.py",),
        ("evals/tests/test_evals_units.py", "evals/tests/test_pipeline.py", "evals/tests/test_redaction.py"),
    ),
}

#: The marker of a test that needs a GPU node (``gpu/``): skipped unless asked for.
GPU = "gpu"

#: Test files the public repository does not get (export-ignore in the root .gitattributes): an internal pack's own
#: tests, and the tests of the internal GPU workflow's gate. Their component names them all the same; on the public
#: cut they are not there, and the map's check allows that for these alone (test_components.py).
INTERNAL_TESTS = (
    "arbor/tests/test_components_gpu_gate.py",
    "arbor/tests/test_plan_pack.py",
    "arbor/tests/test_correctness_check.py",
    "arbor/tests/test_pack_eval_paths.py",
)

#: And the terms guard's test on its data, which stays on the internal tree with it (arbor/oss_guard.py).
INTERNAL_TESTS += ("arbor/tests/test_oss_terms.py",)
#: And the test of the cut Hyperloom carries, whose tool and attribute lines stay on the internal tree too.
INTERNAL_TESTS += ("arbor/tests/test_hyperloom_cut.py",)

#: Source globs the public repository does not get (export-ignore in the root .gitattributes): an internal kernel
#: orchestrator. On the public cut they match nothing, and the map's check allows that for these alone
#: (test_components.py).
INTERNAL_SOURCES = ("arbor/policy/evolve_asm/*",)

ROOT = Path(__file__).resolve().parents[2]
TESTS = "arbor/tests/"


def test_path(name: str) -> str:
    """A component's test file, as a path from the repository's root."""
    return name if "/" in name else TESTS + name


def of_test(path) -> str | None:
    """The component a test file belongs to, by its path; None for one in no component."""
    path = Path(path)
    if path.is_absolute():
        try:
            path = path.resolve().relative_to(ROOT)
        except ValueError:
            return None
    return _BY_TEST.get(path.as_posix())


def of_source(rel: str) -> str | None:
    """The component a module belongs to (``rel``: its path from the root); the most particular glob wins, so
    ``arbor/measure/gate.py`` is the gate's though ``arbor/measure/*`` is the measure's."""
    best: tuple[int, str] | None = None
    for name, comp in COMPONENTS.items():
        for glob in comp.sources:
            if fnmatch.fnmatchcase(rel, glob) and (best is None or len(glob) > best[0]):
                best = (len(glob), name)
    return best[1] if best else None


_BY_TEST = {test_path(t): name for name, comp in COMPONENTS.items() for t in comp.tests}
