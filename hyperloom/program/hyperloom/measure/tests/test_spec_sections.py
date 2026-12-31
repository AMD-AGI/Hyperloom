# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The sections of the instruction sheet that come from the call's facts and the context's defaults."""

from __future__ import annotations

import hashlib
import time
from dataclasses import replace

import pytest
import yaml

from hyperloom_common.gpu_card import GpuCard
from hyperloom.common.agentx_early_stop import EarlyStopMode
from hyperloom.common.gpu_power_settings import DeclaredPowerSettings
from hyperloom.contracts.measurement import AttachmentRef
from hyperloom.launch.server_pins import ServerPins
from hyperloom.measure.checkpoint import CheckpointPlan
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom.measure.hosted_spec import SpecRefused, build_spec
from hyperloom.measure.socket import SessionFacts
from hyperloom.measure.tests.bundle_factory import STAGING, base_launch
from hyperloom.measure.tests.hosted_fixtures import make_call, point_yaml, spec_context
from inference_suite.contracts import Redacted
from inference_suite.pins import INFERENCEX_TOOL, PINNED_TOOLS

OTHER_STAGING = replace(STAGING, interpreter_version="3.12.16")


def _tools(tmp_path, **overrides):
    ctx = spec_context(tmp_path)
    call = replace(make_call(tmp_path), **overrides)
    return ctx, build_spec(call, request_id="req-1", ctx=ctx, deadline_unix=time.time() + 60).tools


def test_the_sheet_names_the_staging_and_the_inferencex_commit_its_carried_base_is_measured_with(tmp_path):
    base = replace(base_launch(), client=replace(base_launch().client, commit="e" * 40))
    _, tools = _tools(tmp_path, session_facts=SessionFacts(staging=OTHER_STAGING, base_launch=base))

    assert (tools.staging, tools.inferencex) == (OTHER_STAGING, "e" * 40)


def test_a_frozen_base_names_the_inferencex_commit_the_inference_suite_staging_requires(tmp_path):
    _, tools = _tools(tmp_path)

    assert tools.inferencex == PINNED_TOOLS[INFERENCEX_TOOL]


@pytest.mark.parametrize("facts", [None, SessionFacts()])
def test_a_call_whose_facts_name_no_staging_is_refused_not_sent_with_a_guess(tmp_path, facts):
    with pytest.raises(SpecRefused, match="tools_unknown"):
        _tools(tmp_path, session_facts=facts and replace(facts, base_launch=base_launch()))


def test_a_call_whose_facts_carry_no_frozen_base_is_refused_naming_the_sheet_version(tmp_path):
    with pytest.raises(SpecRefused, match="base_launch_missing: a hyperloom.measurement-spec/v2 sheet"):
        _tools(tmp_path, session_facts=SessionFacts(staging=STAGING))


def _scriptable_base(script: str | None):
    from inference_suite import scriptable_base
    from inference_suite.contracts import LaunchModel, LaunchQuery, Topology, Workload

    query = LaunchQuery("FLUX.1-dev", "xdit", "mi355x", Workload.SCRIPTABLE, (1,))
    return scriptable_base(query, script, LaunchModel("FLUX.1-dev"), Topology(tp=1))


def test_a_scriptable_session_sheet_runs_its_shipped_script_on_the_staging_inferencex_pin(tmp_path):
    base = _scriptable_base(None)
    _, tools = _tools(tmp_path, session_facts=SessionFacts(staging=STAGING, base_launch=base))

    assert tools.inferencex == STAGING.inferencex
    assert _procedure(tmp_path, session_facts=SessionFacts(staging=STAGING, base_launch=base)).base_launch == base


def test_a_sheet_of_the_operators_own_script_carries_it_on_the_staging_inferencex_pin(tmp_path):
    own = tmp_path / "custom_mi355x.sh"
    own.write_text("exit 0\n")
    base = _scriptable_base(str(own))
    call = replace(make_call(tmp_path), session_facts=SessionFacts(staging=STAGING, base_launch=base))

    sheet = build_spec(call, request_id="r", ctx=spec_context(tmp_path), deadline_unix=1.0)

    assert sheet.procedure.base_launch == base and sheet.tools.inferencex == STAGING.inferencex


def test_the_sheet_carries_the_frozen_base_whole(tmp_path):
    procedure = _procedure(tmp_path)

    assert procedure.base_launch == base_launch()


def test_the_sheet_carries_the_server_pins_the_session_froze_and_no_pins_key_when_it_froze_none(tmp_path):
    pins = ServerPins(("--max-num-seqs", "128"), ("--max-model-len",))
    pinned = SessionFacts(staging=STAGING, base_launch=base_launch(), server_pins=pins)

    assert _procedure(tmp_path, session_facts=pinned).server_pins == pins
    assert _procedure(tmp_path).server_pins == ServerPins()
    assert "server_pins" not in _procedure(tmp_path).to_document()


def test_a_base_launch_over_64_kib_is_refused_when_the_sheet_is_written(tmp_path):
    big = replace(base_launch(), warnings=("w" * 70_000,))

    with pytest.raises(SpecRefused, match=r"sheet_invalid: .*base_launch too large \(\d+ bytes > 65536\)"):
        _tools(tmp_path, session_facts=SessionFacts(staging=STAGING, base_launch=big))


_HF_TOKEN = "hf_" + "q" * 34


@pytest.mark.parametrize(
    ("unredacted", "named"),
    [
        (lambda base: replace(base, env={**base.env, "HF_TOKEN": _HF_TOKEN}), "env HF_TOKEN"),
        (lambda base: replace(base, env={**base.env, "SGLANG_EXTRA": "Bearer " + "q" * 20}), "env SGLANG_EXTRA"),
        (lambda base: replace(base, args=(*base.args, "--api-key=sk-" + "q" * 20)), "credential in arg "),
        (lambda base: replace(base, client=replace(base.client, env={"OPENAI_API_KEY": "x"})), "client env"),
        (lambda base: replace(base, env={**base.env, "LLM_GATEWAY_KEY": "x"}), "env LLM_GATEWAY_KEY"),
        (lambda base: replace(base, args=(*base.args, "--api-key", "qqqqqqqq")), "credential in arg "),
        (lambda base: replace(base, args=(*base.args, "--hf-token=" + _HF_TOKEN)), "credential in arg "),
        (lambda base: replace(base, client=replace(base.client, args=("--api-key=qqqqqqqq",))), "client arg "),
        (lambda base: replace(base, entrypoint=(*base.entrypoint, "--api-key=qqqqqqqq")), "entrypoint word"),
    ],
    ids=[
        "secret-named env",
        "credential-shaped env value",
        "credential-shaped arg",
        "secret-named client env",
        "gateway key env",
        "api-key next word",
        "hf-token joined",
        "client api-key",
        "entrypoint api-key",
    ],
)
def test_a_base_carrying_an_unredacted_credential_is_refused_naming_where_never_the_value(tmp_path, unredacted, named):
    with pytest.raises(SpecRefused, match="sheet_invalid: .*unredacted credential") as refused:
        _tools(tmp_path, session_facts=SessionFacts(staging=STAGING, base_launch=unredacted(base_launch())))

    assert named in str(refused.value) and "qqqqqq" not in str(refused.value)


def test_a_base_whose_secret_named_env_is_redacted_is_carried(tmp_path):
    base = replace(base_launch(), env={**base_launch().env, "HF_TOKEN": Redacted(hashlib.sha256(b"t").hexdigest())})

    procedure = _procedure(tmp_path, session_facts=SessionFacts(staging=STAGING, base_launch=base))

    assert procedure.base_launch == base


def _procedure(tmp_path, **overrides):
    ctx = spec_context(tmp_path)
    call = replace(make_call(tmp_path, timeout_sec=90), **overrides)
    return build_spec(call, request_id="req-1", ctx=ctx, deadline_unix=1234.0).procedure


def test_a_sheet_without_a_silence_timeout_gives_the_test_timeout_for_it(tmp_path):
    procedure = _procedure(tmp_path)

    assert (procedure.timeout_sec, procedure.silence_timeout_sec) == (90.0, 90.0)


def test_a_sheet_carries_the_silence_timeout_and_the_deadline_it_was_given(tmp_path):
    procedure = _procedure(tmp_path, silence_timeout_sec=30)

    assert (procedure.timeout_sec, procedure.silence_timeout_sec, procedure.deadline_unix) == (90.0, 30.0, 1234.0)


def test_the_sheet_carries_the_boot_budget_it_was_given_and_none_otherwise(tmp_path):
    given = _procedure(tmp_path, boot_budget_sec=5400)

    assert given.boot_budget_sec == 5400.0 and given.to_document()["boot_budget_sec"] == 5400.0
    assert _procedure(tmp_path).boot_budget_sec is None
    assert "boot_budget_sec" not in _procedure(tmp_path).to_document(), "a sheet without one reads as it always did"


def test_the_sheet_holds_the_measured_round_to_the_checkpoint_it_was_given_and_to_none_otherwise(tmp_path):
    plan = CheckpointPlan(50.0, EarlyStopMode.ENFORCE)

    assert _procedure(tmp_path, checkpoint=plan).checkpoint == plan
    assert _procedure(tmp_path).checkpoint is None


def _build(tmp_path, point):
    call = make_call(tmp_path, point=point)
    return build_spec(call, request_id="req-1", ctx=spec_context(tmp_path), deadline_unix=1234.0)


def test_the_sheet_asks_for_as_many_gpus_as_the_first_point_has_tensor_parallel_ranks(tmp_path):
    sheet = _build(tmp_path, point_yaml(tmp_path, tp=4))

    assert sheet.hardware.gpu_count == 4


def test_the_sheet_carries_the_session_s_card_and_says_so_when_the_session_read_none(tmp_path):
    card = GpuCard("AMD Instinct MI325X", "74a5", "gfx942", 304, 262128, 6144.0, 2100)
    call = make_call(tmp_path)

    carried = build_spec(call, request_id="req-1", ctx=spec_context(tmp_path, card=card), deadline_unix=1234.0)
    without = build_spec(call, request_id="req-1", ctx=spec_context(tmp_path), deadline_unix=1234.0)

    assert carried.hardware.card == card
    assert without.hardware.card is None and without.to_document()["hardware"]["card"] is None


def test_the_sheet_carries_what_the_session_declares_its_cards_run_at_and_declares_nothing_otherwise(tmp_path):
    declared = DeclaredHardware(DeclaredPowerSettings(power_cap_w=1000.0, perf_level="auto"), partition_mode="CPX")
    call = make_call(tmp_path)

    carried = build_spec(call, request_id="req-1", ctx=spec_context(tmp_path, declared=declared), deadline_unix=1234.0)
    without = build_spec(call, request_id="req-1", ctx=spec_context(tmp_path), deadline_unix=1234.0)

    assert carried.hardware.declared == declared
    assert without.hardware.declared == DeclaredHardware()


@pytest.mark.parametrize("text", ["other: {}\n", "benchmark:\n  envs: [TP]\n", "benchmark:\n  envs:\n    TP: x\n"])
def test_a_first_point_the_sheet_cannot_read_its_gpus_from_is_refused(tmp_path, text):
    point = tmp_path / "point.yaml"
    point.write_text(text, encoding="utf-8")

    with pytest.raises(SpecRefused) as refused:
        _build(tmp_path, point)

    assert refused.value.reason == "point_unreadable"


@pytest.mark.parametrize(
    ("text", "detail"),
    [
        ("a: [unclosed\n", "point.yaml: not valid YAML (ParserError)"),
        ("- benchmark\n", "point.yaml: the top level is not a mapping"),
        ("benchmark:\n  envs:\n    TP: x\n", "TP='x' is not an integer"),
        ("benchmark:\n  envs:\n    TP: 0\n", "TP=0 asks for no GPU"),
    ],
    ids=["not-yaml", "not-a-mapping", "tp-not-a-number", "tp-zero"],
)
def test_a_point_that_is_no_yaml_mapping_or_asks_for_no_gpu_is_refused_saying_which(tmp_path, text, detail):
    point = tmp_path / "point.yaml"
    point.write_text(text, encoding="utf-8")

    with pytest.raises(SpecRefused) as refused:
        _build(tmp_path, point)

    assert (refused.value.reason, refused.value.detail) == ("point_unreadable", detail)
    assert str(refused.value) == f"point_unreadable: {detail}"


def _point(tmp_path, text):
    point = tmp_path / "point.yaml"
    point.write_text(text, encoding="utf-8")
    return point


_NO_TP = "benchmark:\n  envs:\n    TP: x\n"
_NO_ATTACHMENT = "benchmark:\n  envs:\n    TP: x\n    TABLE: ${HL_ATTACH:nothing}\n"
_NO_BLOB = AttachmentRef("case-1", "dir", "e" * 64)


@pytest.mark.parametrize(
    ("text", "overrides", "ctx", "reason"),
    [
        ("- benchmark\n", {"attachments": (_NO_BLOB,)}, {}, "attachment_missing"),
        (_NO_ATTACHMENT, {}, {}, "placeholder_unknown"),
        (_NO_TP, {"env_overrides": {"LD_PRELOAD": "/x.so"}}, {}, "point_unreadable"),
        (None, {"env_overrides": {"LD_PRELOAD": "/x.so"}, "session_facts": None}, {}, "env_override_refused"),
        (None, {"session_facts": None}, {"image_digest": "latest"}, "tools_unknown"),
        (None, {"session_facts": SessionFacts(staging=STAGING)}, {"image_digest": "latest"}, "base_launch_missing"),
        (None, {}, {"image_digest": "latest"}, "sheet_invalid"),
    ],
    ids=["attachment", "placeholder", "point", "override", "staging", "base", "sheet"],
)
def test_a_call_refused_for_two_reasons_names_the_one_found_first(tmp_path, text, overrides, ctx, reason):
    call = replace(make_call(tmp_path, point=None if text is None else _point(tmp_path, text)), **overrides)

    with pytest.raises(SpecRefused) as refused:
        build_spec(call, request_id="req-1", ctx=spec_context(tmp_path, **ctx), deadline_unix=1234.0)

    assert refused.value.reason == reason


def test_an_empty_tp_asks_for_one_gpu(tmp_path):
    point = tmp_path / "point.yaml"
    point.write_text("benchmark:\n  envs:\n    TP: ''\n    RUN_EVAL: 'false'\n", encoding="utf-8")

    assert _build(tmp_path, point).hardware.gpu_count == 1


def test_a_later_point_that_is_no_yaml_mapping_is_refused_too(tmp_path):
    second = tmp_path / "second.yaml"
    second.write_text("- benchmark\n", encoding="utf-8")
    call = replace(make_call(tmp_path), points=(point_yaml(tmp_path), second), prep="conc_sweep")

    with pytest.raises(SpecRefused, match="point_unreadable: second.yaml: the top level is not a mapping"):
        build_spec(call, request_id="req-1", ctx=spec_context(tmp_path), deadline_unix=1234.0)


@pytest.mark.parametrize(("agentx", "warmup"), [(False, 1), (True, 0)], ids=["inferencex", "agentx"])
def test_the_sheet_plans_a_warmup_round_for_a_fixed_shape_point_and_none_for_an_agentx_one(tmp_path, agentx, warmup):
    point = tmp_path / "point.yaml"
    bench = {"agentx": {"enabled": agentx}, "envs": {"TP": "1", "RUN_EVAL": "false"}}
    point.write_text(yaml.safe_dump({"benchmark": bench}), encoding="utf-8")

    assert _build(tmp_path, point).procedure.warmup_rounds == warmup
