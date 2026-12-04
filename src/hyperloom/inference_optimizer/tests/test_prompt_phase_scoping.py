# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Phase scoping of the orchestration system prompt."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from hyperloom.inference_optimizer.session.paths import asset_system_prompts_dir
from hyperloom.inference_optimizer.protocol.action_surfaces import ACTION_CATALOGUE, COORDINATOR_INTERNAL_ACTIONS
from hyperloom.orchestrator.phases import machine_state as _ps
from hyperloom.orchestrator.phases import phase_predicates, phase_transitions
from hyperloom.orchestrator.prompts.prompt_builder import (
    _filter_rules_fragment,
    build_orchestration_prompt,
    default_enabled_actions,
    PromptAssets,
    PromptCycle,
    SessionContext,
)


@pytest.fixture(scope="module")
def registry() -> dict:
    return ACTION_CATALOGUE


def _build(registry: dict, phase: str) -> str:
    return build_orchestration_prompt(
        action_registry=registry,
        enabled_actions=default_enabled_actions(no_kernel=False),
        session=SessionContext(
            framework="sglang",
            framework_agent_phase_enabled=True,
            objective_kind="gain_pct",
            objective_value=15.0,
            max_minutes=480,
        ),
        cycle=PromptCycle(phase=phase),
        assets=PromptAssets(rules_fragment_path=asset_system_prompts_dir() / "orchestration.md"),
    )


def test_the_cycle_directive_replaces_the_default_arc(registry):
    def prompt(directive: str) -> str:
        return build_orchestration_prompt(
            action_registry=registry,
            enabled_actions=default_enabled_actions(no_kernel=False),
            cycle=PromptCycle(macro_cycle=2, cycle_directive=directive, phase="FRAMEWORK_AGENT"),
            assets=PromptAssets(rules_fragment_path=asset_system_prompts_dir() / "orchestration.md"),
        )

    assert "Default arc" in prompt("")
    directed = prompt("go deep on MoE dispatch")
    assert "go deep on MoE dispatch" in directed
    assert "Default arc" not in directed


def _session_context_section(prompt: str) -> str:
    return prompt.split("## 2. SESSION CONTEXT", 1)[1].split("\n## 3.", 1)[0]


def test_session_context_names_the_pinned_server_flags_only_when_set():
    from hyperloom.inference_optimizer.cli import OrchestrationPromptContext, _build_orchestration_prompt
    from hyperloom.orchestrator.state.objective import build_objective

    def prompt(pinned: str, unset: str = "") -> str:
        return _build_orchestration_prompt(
            OrchestrationPromptContext(
                no_kernel=False,
                framework="sglang",
                objective=build_objective({"MAX_HOURS": 1}),
                max_minutes=60,
                operator_pinned_args=pinned,
                operator_pinned_unset=unset,
            ),
            phase="FRAMEWORK_AGENT",
        )

    pinned = _session_context_section(prompt("--max-model-len 131072 --enable-prefix-caching"))
    assert "- operator_pinned_args: --max-model-len 131072 --enable-prefix-caching" in pinned
    assert "must not change, remove, negate or replace them away" in pinned
    assert "`pinned_arg_changed`" in pinned

    unpinned = _session_context_section(prompt(""))
    assert "pinned" not in unpinned
    assert unpinned == "\n".join(line for line in pinned.split("\n") if "pinned" not in line)

    unset = _session_context_section(prompt("", "--max-num-seqs"))
    assert "- operator_pinned_unset: --max-num-seqs" in unset
    assert "a variant must not set them" in unset
    assert "operator_pinned_args" not in unset


# Phase-scoped modules render only where the behaviour exists
def test_the_stop_step_asks_for_report_only_where_the_phase_admits_it(registry):
    """Outside CLOSE a delegated ``report`` is refused at admission, so the prompt must not ask for one."""
    for phase in _ps.PHASE_NAMES:
        asks = "delegate `report` once" in _build(registry, phase)
        assert asks == ("report" in _ps.allowed_actions_for(phase)), phase


def test_every_action_an_agent_queues_is_taught_as_a_delegate(registry):
    """``delegate`` is the one verb that queues an action, so no phase's prompt may name another."""
    for phase in ("", *_ps.PHASE_NAMES):
        prompt = _build(registry, phase)
        emits = [line.strip() for line in prompt.splitlines() if line.strip().startswith("EMIT:")]
        assert "EMIT: delegate{action_name='baseline', params?={...}}" in emits, phase
        assert all(emit.startswith(("EMIT: delegate{", "EMIT: REQUEST{", "EMIT: (no emit")) for emit in emits), phase


def test_the_report_catalogue_entry_names_the_only_phase_that_admits_it(registry):
    """The catalogue entry renders in every phase, so it must not invite a ``report`` the phase refuses."""
    assert [phase for phase in _ps.PHASE_NAMES if "report" in _ps.allowed_actions_for(phase)] == [_ps.PHASE_CLOSE]
    assert "only in CLOSE" in registry["report"].description


def test_an_action_the_coordinator_dispatches_has_no_proposal_template(registry):
    """No phase admits a proposal for it, so its catalogue entry must not show how to send one."""
    prompt = _build(registry, "")
    assert "- **roofline**" in prompt
    for name in COORDINATOR_INTERNAL_ACTIONS:
        assert all(name not in _ps.allowed_actions_for(phase) for phase in _ps.PHASE_NAMES)
        assert f"action_name='{name}'" not in prompt
    lines = prompt.splitlines()
    entry = next(i for i, line in enumerate(lines) if line.startswith("- **roofline**"))
    assert lines[entry + 2].strip().startswith("EMIT: (no emit")


@pytest.mark.parametrize(
    ("marker", "phases"),
    [
        ("## 6. KERNEL-OPT REQUEST REFERENCE", {_ps.PHASE_KERNEL_AGENT}),
        ("### IDEA GENERATION", {_ps.PHASE_FRAMEWORK_AGENT}),
        ("RULE F1", {_ps.PHASE_PRELUDE, _ps.PHASE_ENABLEMENT}),
    ],
    ids=["kernel_request_reference", "idea_generation", "rule_f1"],
)
def test_each_builder_scoped_section_renders_in_exactly_its_phases(registry, marker, phases):
    """Each section guides work only these phases do; the sets are literal so that a changed scope fails here."""
    assert {phase for phase in _ps.PHASE_NAMES if marker in _build(registry, phase)} == phases


def test_scoping_never_hides_a_block_from_every_phase(registry):
    """A scope naming no real phase would drop its block from every prompt the model can receive."""
    scoped = set().union(*(_build(registry, phase).splitlines() for phase in _ps.PHASE_NAMES))
    assert [line for line in _build(registry, "").splitlines() if line not in scoped] == []


@pytest.mark.parametrize("phase", _ps.PHASE_NAMES)
def test_every_phase_is_told_the_output_protocol(registry, phase):
    """Replies are parsed by one protocol in every phase, so no phase may scope it out."""
    assert "### Output protocol" in _build(registry, phase)


def test_scoped_builds_are_strictly_smaller(registry):
    """Every phase pays less than the unscoped superset."""
    unscoped = len(_build(registry, "").splitlines())
    for phase in _ps.PHASE_NAMES:
        assert len(_build(registry, phase).splitlines()) < unscoped, f"{phase} did not shrink"


# Rules-fragment tag filtering
FRAGMENT = """\
> maintainer note, stripped

### Common block

always here

<!-- phase: EXPLORE, FRAMEWORK_AGENT -->
### Scoped block

only for explore

### Trailing common block

also always here
"""


def test_filter_keeps_untagged_blocks_in_every_phase():
    for phase in ("", "PRELUDE", "EXPLORE", "CLOSE"):
        out = _filter_rules_fragment(FRAGMENT, phase=phase)
        assert "### Common block" in out
        assert "### Trailing common block" in out


def test_filter_drops_tagged_block_outside_its_phases():
    out = _filter_rules_fragment(FRAGMENT, phase="CLOSE")
    assert "### Scoped block" not in out
    assert "only for explore" not in out


def test_filter_keeps_tagged_block_inside_its_phases():
    for phase in ("EXPLORE", "FRAMEWORK_AGENT", ""):
        out = _filter_rules_fragment(FRAGMENT, phase=phase)
        assert "### Scoped block" in out
        assert "only for explore" in out


def test_filter_strips_tag_comments_and_leading_blockquote():
    out = _filter_rules_fragment(FRAGMENT, phase="EXPLORE")
    assert "<!-- phase:" not in out
    assert "maintainer note" not in out


def test_phase_argument_is_case_insensitive(registry):
    assert _build(registry, "kernel_agent") == _build(registry, _ps.PHASE_KERNEL_AGENT)


# Coordinator re-scopes the override at the phase seam
def _machine_with_stub_coordinator(session_dir, *, user_supplied: bool = False):
    """Build a MachinePhase over a real Coordinator with a controlled rebuild function."""
    from hyperloom.orchestrator.collaborator import OrchestrationPrompt
    from hyperloom.orchestrator.phases.machine import MachinePhase

    from .conftest import make_coordinator

    rebuild_calls: list[dict] = []

    def _rebuild(**kwargs) -> str:
        rebuild_calls.append(kwargs)
        return f"PROMPT[phase={kwargs.get('phase')}]"

    coord = make_coordinator(session_dir)
    coord.shared_state.session_id = "t"
    coord.shared_state.macro_cycle = 3
    coord.shared_state.orchestration_memory = {"next_cycle_directive": "keep pushing MoE dispatch", "for_cycle": 2}
    coord.orch_prompt = OrchestrationPrompt(
        overrides={"orchestration": "ORIGINAL"},
        is_user_supplied=user_supplied,
        rebuild=_rebuild,
    )
    return MachinePhase(coord), coord, rebuild_calls


def test_phase_seam_rescopes_the_override_and_keeps_the_cycle_directive(tmp_path):
    handler, coord, calls = _machine_with_stub_coordinator(tmp_path)

    assert handler._reseed_orch_prompt_for_phase("kernel_agent") is True
    assert coord.orch_prompt.overrides["orchestration"] == "PROMPT[phase=KERNEL_AGENT]"
    assert len(calls) == 1
    assert calls[0]["macro_cycle"] == 3
    assert calls[0]["cycle_directive"] == "keep pushing MoE dispatch"
    assert calls[0]["phase"] == "KERNEL_AGENT"


def test_phase_seam_never_clobbers_a_user_supplied_prompt(tmp_path):
    handler, coord, calls = _machine_with_stub_coordinator(tmp_path, user_supplied=True)

    assert handler._reseed_orch_prompt_for_phase("EXPLORE") is False
    assert coord.orch_prompt.overrides["orchestration"] == "ORIGINAL"
    assert calls == []


def test_phase_seam_ignores_a_blank_phase(tmp_path):
    handler, coord, calls = _machine_with_stub_coordinator(tmp_path)

    assert handler._reseed_orch_prompt_for_phase("") is False
    assert coord.orch_prompt.overrides["orchestration"] == "ORIGINAL"
    assert calls == []


def test_phase_seam_snapshots_the_scope_it_installed(tmp_path):
    """Each scope the model actually ran under must leave its own artefact."""
    handler, _coord, _calls = _machine_with_stub_coordinator(tmp_path)

    assert handler._reseed_orch_prompt_for_phase("EXPLORE") is True

    snapshot = tmp_path / "agents" / "orchestration" / "system_prompt.c3.EXPLORE.snapshot.md"
    assert snapshot.read_text(encoding="utf-8") == "PROMPT[phase=EXPLORE]"


@pytest.mark.asyncio
async def test_the_reseeded_override_is_what_the_orchestration_turn_loads(tmp_path):
    handler, coord, _calls = _machine_with_stub_coordinator(tmp_path)

    assert handler._reseed_orch_prompt_for_phase("EXPLORE") is True

    assert coord.orch_prompt.get("orchestration") == "PROMPT[phase=EXPLORE]"


@pytest.mark.parametrize(
    ("saturated", "target_reached_at"),
    [(False, ""), (True, ""), (False, "2026-01-01T00:00:00+00:00"), (False, " ")],
    ids=["open", "all_directions_saturated", "target_reached", "blank_target_reached"],
)
def test_reloop_line_and_transition_agree_at_the_cycle_limits(saturated, target_reached_at):
    s = _render_state(_ps.PHASE_CYCLE_END)
    s.saturated_directions = {"kv_cache": {"saturated": saturated}}
    s.target_reached_at = target_reached_at
    s.cycle_end_settled_cycle = s.macro_cycle
    transition = phase_transitions.compute_next_phase(s)
    loops_back = bool(transition) and transition[0] == _ps.PHASE_FRAMEWORK_AGENT

    reloop, _ = phase_transitions.cycle_reloop_decision(s)

    assert reloop is loops_back
    assert f"cycle_reloop_feasible={'true' if reloop else 'false'}" in phase_transitions.phase_status_summary(s)


def test_phase_seam_snapshot_never_overwrites_the_boot_file(tmp_path):
    """The unsuffixed file stays the boot scope so existing readers keep working."""
    boot = tmp_path / "agents" / "orchestration" / "system_prompt.c3.snapshot.md"
    boot.parent.mkdir(parents=True, exist_ok=True)
    boot.write_text("BOOT", encoding="utf-8")
    handler, _coord, _calls = _machine_with_stub_coordinator(tmp_path)

    handler._reseed_orch_prompt_for_phase("CLOSE")

    assert boot.read_text(encoding="utf-8") == "BOOT"


def test_phase_seam_survives_an_unwritable_session_dir(tmp_path):
    """A failed snapshot must not abort the phase transition."""
    blocker = tmp_path / "agents"
    blocker.write_text("not a directory", encoding="utf-8")
    handler, coord, _calls = _machine_with_stub_coordinator(tmp_path)

    assert handler._reseed_orch_prompt_for_phase("CYCLE_END") is True
    assert coord.orch_prompt.overrides["orchestration"] == "PROMPT[phase=CYCLE_END]"


# Snapshot paths: one artefact per scope the model ran under
def test_prompt_snapshot_path_is_phase_suffixed(tmp_path):
    from hyperloom.inference_optimizer.session.session_paths import agent_prompt_snapshot

    assert agent_prompt_snapshot(tmp_path, "orchestration", macro_cycle=0).name == "system_prompt.c0.snapshot.md"
    scoped = agent_prompt_snapshot(tmp_path, "orchestration", macro_cycle=0, phase="explore")
    assert scoped.name == "system_prompt.c0.EXPLORE.snapshot.md"
    # A blank phase must not produce a stray dot in the stem.
    assert (
        agent_prompt_snapshot(tmp_path, "orchestration", macro_cycle=0, phase="  ").name
        == "system_prompt.c0.snapshot.md"
    )


def test_boot_snapshot_records_the_phase_it_was_scoped_to(tmp_path):
    """The boot prompt is already phase-scoped, so it needs its own suffixed copy."""
    from hyperloom.inference_optimizer.cli.bootstrap import _snapshot_system_prompts

    _snapshot_system_prompts(
        tmp_path,
        prompts={"orchestration": "BOOT PROMPT"},
        orchestration_phase="PRELUDE",
        macro_cycle=0,
    )

    agents = tmp_path / "agents"
    assert (agents / "orchestration" / "system_prompt.c0.snapshot.md").read_text(encoding="utf-8") == "BOOT PROMPT"
    assert (agents / "orchestration" / "system_prompt.c0.PRELUDE.snapshot.md").read_text(
        encoding="utf-8",
    ) == "BOOT PROMPT"


def test_boot_snapshot_without_a_phase_keeps_the_legacy_layout(tmp_path):
    from hyperloom.inference_optimizer.cli.bootstrap import _snapshot_system_prompts

    _snapshot_system_prompts(tmp_path, prompts={"orchestration": "BOOT"}, macro_cycle=0)

    orch = tmp_path / "agents" / "orchestration"
    assert (orch / "system_prompt.c0.snapshot.md").read_text(encoding="utf-8") == "BOOT"
    assert list(orch.glob("system_prompt.c0.*.snapshot.md")) == []


# Reloop feasibility must reach the phases where the defer/advance call is made.


def _render_state(phase: str, max_minutes: float = 120.0):
    """Build a minimal SharedState parked in ``phase`` with a live clock."""
    from hyperloom.orchestrator.state.shared_state import SharedState

    s = SharedState()
    s.phase = phase
    s.max_minutes = max_minutes
    s.start_ts = datetime.now(timezone.utc).isoformat()
    return s


def _reloop_line(phase: str) -> str | None:
    out = phase_transitions.phase_status_summary(_render_state(phase))
    return next((line for line in out.splitlines() if line.startswith("reloop")), None)


def test_reloop_line_reaches_every_mid_chain_phase():
    for phase in (_ps.PHASE_FRAMEWORK_AGENT, _ps.PHASE_FRAMEWORK_AGENT, _ps.PHASE_KERNEL_AGENT, _ps.PHASE_CYCLE_END):
        line = _reloop_line(phase)
        assert line is not None, f"reloop line missing for {phase}"
        # The field name is the prompt/doc contract; models grep for it verbatim.
        assert "cycle_reloop_feasible=" in line
        assert "threshold_sec=" in line
        assert "session_remaining_sec=" in line


def test_reloop_line_absent_in_wind_down_phases():
    for phase in (_ps.PHASE_PRELUDE, _ps.PHASE_CLOSE):
        assert _reloop_line(phase) is None, f"reloop line leaked into {phase}"


def test_reloop_is_a_projection_before_cycle_end():
    assert "(projected)" in (_reloop_line(_ps.PHASE_FRAMEWORK_AGENT) or "")
    assert "(projected)" not in (_reloop_line(_ps.PHASE_CYCLE_END) or "")


def test_reloop_feasibility_matches_the_transition_decision():
    s = _render_state(_ps.PHASE_CYCLE_END)
    reloop, _ = phase_transitions._reloop_decision(phase_predicates.workflow_predicate_inputs(s))
    expected = "true" if reloop else "false"
    assert f"cycle_reloop_feasible={expected}" in (_reloop_line(_ps.PHASE_CYCLE_END) or "")


def test_reloop_infeasible_when_the_target_phase_is_disabled():
    s = _render_state(_ps.PHASE_CYCLE_END)
    s.framework_agent_phase_enabled = False
    line = next(line for line in phase_transitions.phase_status_summary(s).splitlines() if line.startswith("reloop"))
    assert "cycle_reloop_feasible=false" in line


def test_the_payload_contract_lists_only_required_keys():
    """Required keys and value constraints are different claims."""
    from hyperloom.orchestrator.roles.mcp_emit_intent import (
        PAYLOAD_REQUIRED,
        payload_contract,
    )

    rendered = payload_contract()

    assert "alert:{severity,summary}" in rendered
    assert "severity ∈" not in rendered
    assert "scope" not in rendered
    for intent_type, required in PAYLOAD_REQUIRED.items():
        assert f"{intent_type.value}:{{{','.join(required)}}}" in rendered


def test_the_payload_constraints_are_rendered_separately():
    """State the closed value sets and the optional dials as what they are."""
    from hyperloom.orchestrator.roles.mcp_emit_intent import payload_constraints

    rendered = payload_constraints()

    assert "alert.severity ∈ low|medium|high" in rendered
    assert "prune_branch.scope ∈ family|queued" in rendered
    assert "extend_lease.reason is optional" in rendered


def test_both_provider_descriptions_carry_the_constraints():
    """Claude's tool description and Codex's output block say the same thing."""
    from hyperloom.orchestrator.roles.codex import build_output_instructions
    from hyperloom.orchestrator.roles.mcp_emit_intent import (
        build_emit_intent_tool_input_schema,
        payload_constraints,
    )

    constraints = payload_constraints()
    claude_description = build_emit_intent_tool_input_schema()["properties"]["payload"]["description"]
    codex_block = build_output_instructions()

    assert constraints in claude_description
    assert constraints in codex_block


def test_an_unknown_transport_is_refused_not_rendered_empty(registry):
    """A transport nobody declares must not quietly delete the output protocol."""
    from hyperloom.orchestrator.prompts.transport import TRANSPORTS

    with pytest.raises(ValueError, match="carrier-pigeon"):
        build_orchestration_prompt(
            action_registry=registry,
            enabled_actions=default_enabled_actions(no_kernel=False),
            session=SessionContext(
                framework="sglang",
                framework_agent_phase_enabled=True,
                objective_kind="gain_pct",
                objective_value=15.0,
                max_minutes=480,
                transport="carrier-pigeon",
            ),
            assets=PromptAssets(rules_fragment_path=asset_system_prompts_dir() / "orchestration.md"),
        )

    assert "carrier-pigeon" not in TRANSPORTS


@pytest.mark.parametrize("transport", ["", "tools", "structured_output"])
def test_every_declared_transport_still_renders(registry, transport):
    """The declared transports, and the unscoped default, keep working."""
    prompt = build_orchestration_prompt(
        action_registry=registry,
        enabled_actions=default_enabled_actions(no_kernel=False),
        session=SessionContext(
            framework="sglang",
            framework_agent_phase_enabled=True,
            objective_kind="gain_pct",
            objective_value=15.0,
            max_minutes=480,
            transport=transport,
        ),
        assets=PromptAssets(rules_fragment_path=asset_system_prompts_dir() / "orchestration.md"),
    )

    assert "Output protocol" in prompt


@pytest.mark.parametrize("no_source_changes", [True, False])
def test_the_phase_contract_states_launch_configuration_only_exactly_under_the_flag(registry, no_source_changes):
    prompt = build_orchestration_prompt(
        action_registry=registry,
        enabled_actions=default_enabled_actions(no_kernel=True),
        session=SessionContext(framework="vllm", no_source_changes=no_source_changes, max_minutes=480),
        cycle=PromptCycle(phase="FRAMEWORK_AGENT"),
        assets=PromptAssets(rules_fragment_path=asset_system_prompts_dir() / "orchestration.md"),
    )
    assert ("LAUNCH CONFIGURATION ONLY (--no-source-changes)" in prompt) is no_source_changes
    assert ("This overrides the **Config vs" in prompt) is no_source_changes
