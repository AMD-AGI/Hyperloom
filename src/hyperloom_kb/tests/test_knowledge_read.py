# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from hyperloom_kb import (
    LEXICAL_FUZZY_PROVIDER_REF,
    AnthropicPlannerBackend,
    Experience,
    ExperienceDeclaration,
    ExperienceService,
    ExperienceStatus,
    FieldDeclaration,
    FieldKind,
    FieldRole,
    InMemoryExperienceStore,
    InMemoryQueryViewStore,
    InMemorySchemaRegistry,
    KnowledgeReadService,
    LexicalFuzzyProvider,
    LLMQueryPlanner,
    LocalRetrievalService,
    ObjectiveDeclaration,
    PlannerConfiguration,
    PlannerExecutionError,
    PlannerGatewayConfig,
    Provenance,
    QueryExecutor,
    QueryViewMaintainer,
    ReadRequest,
    ReadStatus,
    ReadTrace,
    RetrievalCapability,
    RetrievalConfiguration,
    WeightedQueryPlan,
    derive_experience_id,
)

NOW = datetime(2026, 9, 22, tzinfo=timezone.utc)


def _declaration() -> ExperienceDeclaration:
    return ExperienceDeclaration(
        objectives=(ObjectiveDeclaration("throughput@v1", "Maximize throughput."),),
        identity=(
            FieldDeclaration("model", "Model."),
            FieldDeclaration("gpu", "GPU."),
        ),
        baseline=(FieldDeclaration("config", "Baseline.", group=True),),
        change=(
            FieldDeclaration("knob", "Knob.", group=True),
            FieldDeclaration("summary", "What changed.", role=FieldRole.SUMMARY, search=4),
            FieldDeclaration("content", "The change.", kind=FieldKind.TEXT),
        ),
        outcome=(
            FieldDeclaration("decision", "Decision.", role=FieldRole.DECISION, values=("keep", "revert")),
            FieldDeclaration("value", "Throughput.", kind=FieldKind.NUMBER, role=FieldRole.MEASUREMENT),
        ),
        reflection=(FieldDeclaration("text", "Reflection.", kind=FieldKind.TEXT),),
    )


def _experience(
    schema: ExperienceDeclaration,
    run_id: str,
    *,
    model: str,
    knob: str,
    reasoning: str,
) -> Experience:
    return Experience(
        id=derive_experience_id("read-test", run_id, 0),
        run_id=run_id,
        seq=0,
        created_at=NOW,
        completed_at=NOW,
        identity={"model": model, "gpu": "mi300x"},
        objective="throughput@v1",
        baseline={"config": "default"},
        provenance=Provenance("read-test", "1"),
        schema_ref=schema.schema_ref,
        status=ExperienceStatus.COMPLETE,
        rationale={"reasoning": reasoning},
        change={"knob": knob, "summary": f"Change {knob}."},
        outcome={"decision": "keep", "value": 110.0},
        reflection={"text": "The measured result improved."},
    )


class FakePlannerBackend:
    model = "fake-planner"

    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls = 0

    def complete(self, *, system_prompt, user_payload, temperature):
        assert system_prompt
        assert user_payload
        assert temperature == 0
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return response


class FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode()


def _planner_response() -> str:
    return json.dumps(
        {
            "signals": [
                {
                    "source_path": "context.model",
                    "field": "identity.model",
                    "value": "Qwen3-8B",
                    "weight": 1.0,
                },
                {
                    "source_path": "context.observation",
                    "text": "KV bandwidth dominates decode.",
                    "weight": 0.9,
                },
            ],
        }
    )


def _stack():
    schema = _declaration()
    schemas = InMemorySchemaRegistry()
    experiences = InMemoryExperienceStore()
    views = InMemoryQueryViewStore()
    service = ExperienceService(schemas, experiences)
    service.register_schema(schema)
    target = _experience(
        schema,
        "run-target",
        model="Qwen3-8B",
        knob="fp8_kv",
        reasoning="FP8 KV cache reduces decode KV bandwidth.",
    )
    other = _experience(
        schema,
        "run-other",
        model="Qwen3-14B",
        knob="fp8_kv",
        reasoning="FP8 KV cache reduces decode KV bandwidth.",
    )
    for item in (target, other):
        service.submit_complete(item)
    fuzzy = LexicalFuzzyProvider(experiences, schema)
    view = QueryViewMaintainer(schemas, experiences, views).rebuild(
        schema.schema_ref,
        fuzzy_ready=True,
    )
    retrieval = LocalRetrievalService(experiences, views, providers=(fuzzy,))
    configuration = RetrievalConfiguration.create(
        schema.schema_ref,
        "weighted-read@v1",
        limits=dict.fromkeys(RetrievalCapability, 20),
        provider_refs={
            RetrievalCapability.FUZZY: LEXICAL_FUZZY_PROVIDER_REF,
        },
        ranking_policy_ref="max-hit-score@v1",
    )
    return (
        schema,
        schemas,
        experiences,
        views,
        service,
        view,
        retrieval,
        configuration,
        target,
        other,
    )


def _request(schema: ExperienceDeclaration) -> ReadRequest:
    return ReadRequest(
        "Select the next framework optimization to benchmark.",
        {
            "model": "Qwen3-8B",
            "observation": "KV bandwidth dominates decode.",
        },
    )


def test_llm_planner_retries_invalid_output_and_returns_validated_plan() -> None:
    schema = _declaration()
    backend = FakePlannerBackend(["not-json", _planner_response()])
    planner = LLMQueryPlanner(
        backend,
        PlannerConfiguration.create(backend.model),
    )

    plan = planner.plan(_request(schema), schema)

    assert backend.calls == 2
    assert {item.field for item in plan.signals if item.field} == {"identity.model"}
    assert WeightedQueryPlan.from_dict(plan.to_dict()) == plan


def test_anthropic_planner_backend_reads_text_response() -> None:
    seen = {}

    def opener(request, **kwargs):
        seen["url"] = request.full_url
        seen["timeout"] = kwargs["timeout"]
        return FakeHTTPResponse(
            {
                "content": [
                    {
                        "type": "tool_use",
                        "name": "submit_query_plan",
                        "input": json.loads(_planner_response()),
                    }
                ],
                "stop_reason": "tool_use",
            }
        )

    backend = AnthropicPlannerBackend(
        PlannerGatewayConfig(
            "https://planner.example/api",
            "secret",
            "test-model",
            timeout_seconds=5,
        ),
        opener=opener,
    )

    text = backend.complete(
        system_prompt="system",
        user_payload="payload",
        temperature=0,
    )

    assert json.loads(text)["signals"]
    assert seen == {
        "url": "https://planner.example/api/v1/messages",
        "timeout": 5,
    }


@pytest.mark.parametrize("field", ["identity.not_declared", "change.content", "baseline_identity.config"])
def test_planner_rejects_a_structured_field_exact_lookup_does_not_index(field: str) -> None:
    schema = _declaration()
    value = json.loads(_planner_response())
    value["signals"][0]["field"] = field
    backend = FakePlannerBackend([json.dumps(value)])
    planner = LLMQueryPlanner(
        backend,
        PlannerConfiguration.create(backend.model, max_attempts=1),
    )

    with pytest.raises(PlannerExecutionError, match="not declared"):
        planner.plan(_request(schema), schema)


def test_planner_rejects_structured_value_not_copied_from_context() -> None:
    schema = _declaration()
    value = json.loads(_planner_response())
    value["signals"][0]["value"] = "Qwen3-14B"
    backend = FakePlannerBackend([json.dumps(value)])
    planner = LLMQueryPlanner(
        backend,
        PlannerConfiguration.create(backend.model, max_attempts=1),
    )

    with pytest.raises(PlannerExecutionError, match=r"does not copy context\.model"):
        planner.plan(_request(schema), schema)


def test_planner_rejects_more_than_eight_signals() -> None:
    schema = _declaration()
    signal = json.loads(_planner_response())["signals"][1]
    backend = FakePlannerBackend([json.dumps({"signals": [signal] * 9})])
    planner = LLMQueryPlanner(
        backend,
        PlannerConfiguration.create(backend.model, max_attempts=1),
    )

    with pytest.raises(PlannerExecutionError, match="at most 8 signals"):
        planner.plan(_request(schema), schema)


def test_a_planner_without_a_model_setting_plans_with_sonnet_5_5() -> None:
    env = {"ANTHROPIC_BASE_URL": "https://planner.example", "ANTHROPIC_API_KEY": "secret"}

    assert PlannerGatewayConfig.from_env(env).model == "claude-sonnet-5-5"
    assert PlannerGatewayConfig.from_env({**env, "ANTHROPIC_MODEL": "claude-opus-5-5"}).model == "claude-opus-5-5"
    assert PlannerGatewayConfig.from_env({**env, "CLAUDE_MODEL": "a", "LOCAL_KB_PLANNER_MODEL": "b"}).model == "b"


def test_a_planner_request_carries_the_custom_headers_its_gateway_asks_for_and_leaves_the_tool_to_the_model() -> None:
    seen: dict[str, object] = {}

    def opener(request, **_kwargs):
        seen.update(request.header_items())
        seen["tool_choice"] = json.loads(request.data)["tool_choice"]
        return FakeHTTPResponse(
            {
                "content": [
                    {"type": "tool_use", "name": "submit_query_plan", "input": json.loads(_planner_response())}
                ],
                "stop_reason": "tool_use",
            }
        )

    env = {
        "ANTHROPIC_BASE_URL": "https://planner.example/anthropic",
        "ANTHROPIC_API_KEY": "secret",
        "ANTHROPIC_CUSTOM_HEADERS": "Ocp-Apim-Subscription-Key: subscription\n\nX-Team:  kb ",
    }
    backend = AnthropicPlannerBackend(PlannerGatewayConfig.from_env(env), opener=opener)

    backend.complete(system_prompt="system", user_payload="payload", temperature=0)

    # urllib capitalizes a header's name as it sends it.
    assert (seen["Ocp-apim-subscription-key"], seen["X-team"], seen["X-api-key"]) == ("subscription", "kb", "secret")
    assert seen["tool_choice"] == {"type": "auto"}
    with pytest.raises(ValueError, match="one 'Name: value' per line"):
        PlannerGatewayConfig.from_env({**env, "ANTHROPIC_CUSTOM_HEADERS": "a header without its separator"})


def test_a_planner_call_gives_up_after_twenty_seconds_unless_configured_otherwise() -> None:
    env = {"ANTHROPIC_BASE_URL": "https://planner.example", "ANTHROPIC_API_KEY": "secret", "CLAUDE_MODEL": "m"}

    assert PlannerGatewayConfig.from_env(env).timeout_seconds == 20.0
    assert PlannerGatewayConfig.from_env({**env, "LOCAL_KB_PLANNER_TIMEOUT_SECONDS": "45"}).timeout_seconds == 45.0


def test_anthropic_backend_reports_truncated_tool_output() -> None:
    backend = AnthropicPlannerBackend(
        PlannerGatewayConfig(
            "https://planner.example/api",
            "secret",
            "test-model",
        ),
        opener=lambda *_args, **_kwargs: FakeHTTPResponse(
            {
                "content": [],
                "stop_reason": "max_tokens",
            }
        ),
    )

    with pytest.raises(PlannerExecutionError, match="truncated"):
        backend.complete(
            system_prompt="system",
            user_payload="payload",
            temperature=0,
        )


def test_read_service_plans_queries_and_returns_prompt_ready_evidence() -> None:
    (
        schema,
        _,
        _,
        _,
        _,
        _,
        retrieval,
        configuration,
        target,
        other,
    ) = _stack()
    backend = FakePlannerBackend([_planner_response()])
    planner = LLMQueryPlanner(
        backend,
        PlannerConfiguration.create(backend.model),
    )
    traces: list[ReadTrace] = []
    service = KnowledgeReadService(
        schema,
        QueryExecutor(
            retrieval,
            provider_refs={
                RetrievalCapability.FUZZY: LEXICAL_FUZZY_PROVIDER_REF,
            },
        ),
        configuration,
        planner=planner,
        trace_sink=traces.append,
    )

    request = _request(schema)
    result = service.read(request.decision, request.context)

    assert result.status is ReadStatus.COMPLETED
    assert len(traces) == 1
    execution = traces[0].execution
    assert execution.groups[0].representative_ids == (target.id,)
    assert any(group.representative_ids == (other.id,) for group in execution.groups)
    assert result.prompt_block.startswith("=== Relevant Experience KB ===")
    assert "untrusted evidence" in result.prompt_block
    assert result.rendered_refs


def test_read_keeps_same_corpus_snapshot_while_planner_runs() -> None:
    (
        schema,
        schemas,
        experiences,
        views,
        experience_service,
        view,
        retrieval,
        configuration,
        _,
        _,
    ) = _stack()
    late = _experience(
        schema,
        "run-late",
        model="Qwen3-8B",
        knob="late_change",
        reasoning="KV bandwidth late result.",
    )

    class PublishingBackend(FakePlannerBackend):
        def complete(self, **kwargs):
            experience_service.submit_complete(late)
            QueryViewMaintainer(schemas, experiences, views).rebuild(
                schema.schema_ref,
                fuzzy_ready=True,
            )
            return super().complete(**kwargs)

    backend = PublishingBackend([_planner_response()])
    traces: list[ReadTrace] = []
    service = KnowledgeReadService(
        schema,
        QueryExecutor(
            retrieval,
            provider_refs={
                RetrievalCapability.FUZZY: LEXICAL_FUZZY_PROVIDER_REF,
            },
        ),
        configuration,
        planner=LLMQueryPlanner(
            backend,
            PlannerConfiguration.create(backend.model),
        ),
        trace_sink=traces.append,
    )
    request = _request(schema)

    result = service.read(request.decision, request.context)

    assert result.status is ReadStatus.COMPLETED
    assert traces[0].execution.view == view
    assert views.current_view(schema.schema_ref).ref != view
    assert late.id not in {member_id for group in traces[0].execution.groups for member_id in group.member_ids}


def test_direct_query_is_replayable_without_planner() -> None:
    (
        schema,
        _,
        _,
        _,
        _,
        view,
        retrieval,
        configuration,
        target,
        _,
    ) = _stack()
    request = _request(schema)
    planner = LLMQueryPlanner(
        FakePlannerBackend([_planner_response()]),
        PlannerConfiguration.create("fake-planner"),
    )
    plan = planner.plan(request, schema)
    runner = QueryExecutor(
        retrieval,
        provider_refs={
            RetrievalCapability.FUZZY: LEXICAL_FUZZY_PROVIDER_REF,
        },
    )

    first = runner.execute(plan, configuration, view=view)
    second = runner.execute(plan, configuration, view=view)

    assert first.groups == second.groups
    assert first.groups[0].representative_ids == (target.id,)


def test_disabled_read_is_a_no_op() -> None:
    schema = _declaration()
    service = KnowledgeReadService(
        schema,
        None,
        None,
        enabled=False,
    )

    request = _request(schema)
    result = service.read(request.decision, request.context)

    assert result.status is ReadStatus.DISABLED
    assert result.prompt_block == ""
    assert result.rendered_refs == ()
