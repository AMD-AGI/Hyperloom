# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The blackboard tools a specialist's model calls: compact text back, errors marked, the caller bound by the handle."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.contracts.recipe import ConfigDelta, KernelArtifact, KernelKind, RecipeDelta
from hyperloom_multibranch.contracts.blackboard import Role, Writer
from hyperloom_multibranch.contracts.intent import Intent, IntentLayer, intent_fingerprint
from hyperloom_multibranch.contracts.blackboard.peers import Validity, Verdict
from hyperloom_multibranch.contracts.blackboard.records import (
    REPLAY_TARGET,
    Claim,
    ClaimKey,
    DedupAnswer,
    BlackboardSnapshot,
    JudgementWrite,
    OpShares,
    StartupBrief,
    TestRecord,
    TriedDirection,
)
from hyperloom_multibranch.contracts.blackboard.vocab import ClaimStatus, Conclusion, DedupStatus
from hyperloom_multibranch.blackboard.changes import NO_CHANGE, describe_change
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.contracts.blackboard.records import REPLAY_TOOL, PeerReplay, WarmReplay
from hyperloom_multibranch.blackboard.learning_search import (
    LEARNINGS_LOG,
    NOTES_HEADING,
    RetrievalLog,
    SessionLearnings,
    note_lines,
    notes_within,
)
from hyperloom_multibranch.blackboard.tests.factories import TTL, FakeClock, delta, intent, judgement, request, result
from hyperloom_multibranch.blackboard.tests.sessions import scripted_session
from hyperloom_multibranch.blackboard.tools import (
    CEILING_OPS,
    ERROR,
    LINE_CHARS,
    MAX_LINES,
    MAX_REPLY_CHARS,
    PATCH_PAGE_CHARS,
    RELATED_TITLE,
    RELATED_WORK,
    BlackboardTool,
    lines,
    blackboard_tools,
    outcome,
    render_answer,
    render_brief,
    render_ceiling,
    render_replay,
)

GEMM_ON_C0 = {"parent_commit": "c0", "target": "moe gemm", "mechanism": "tuned kernel", "layer": "kernel"}
FLASH_ON_C1 = {"parent_commit": "c1", "target": "attention", "mechanism": "flash decode", "layer": "source"}
TUNED = {"config": {"extra_server_args": "--max-num-seqs 256"}}
SAMPLER_ON_C1 = {
    "parent_commit": "c1",
    "target": "sampler",
    "mechanism": "top-k fusion",
    "layer": "config",
    "change": {"config": {"extra_server_args": "--enable-sampler-fusion"}},
}
LESSON = "lsn-0123456789ab"

Tools = Callable[..., dict[str, BlackboardTool]]
Open = Callable[..., LocalBlackboard]


@pytest.fixture
async def tools_of(root: Path, clock: FakeClock) -> Tools:
    await scripted_session(root, clock)

    def bind(branch: str, briefing: object = None, learnings: object = None) -> dict[str, BlackboardTool]:
        handle = LocalBlackboard(root, Writer(Role.SPECIALIST_RUNTIME, branch, branch), clock=clock)
        bound = blackboard_tools(handle, briefing, branch=branch, ttl_seconds=60.0, learnings=learnings)
        return {tool.name: tool for tool in bound}

    return bind


async def _call(tools: dict[str, BlackboardTool], name: str, **arguments: object) -> str:
    return await tools[f"blackboard_{name}"].handler(arguments)


async def test_the_replay_tool_names_the_intent_to_claim_and_the_change_on_the_branch_head(tools_of: Tools) -> None:
    delta = RecipeDelta(config=ConfigDelta(server_args="--max-num-seqs 256"))
    on_head = WarmReplay("inference:older", "c3", delta, IntentLayer.CONFIG)

    async def warm_replay(canonical_id: str) -> WarmReplay | None:
        return on_head if canonical_id == on_head.canonical_id else None

    tools = tools_of("s1", SimpleNamespace(warm_replay=warm_replay, warm_reference=_no_reference))

    text = await _call(tools, "replay", canonical_id="inference:older")

    _, claim, change = text.splitlines()
    assert 'target "warm start", mechanism "inference:older" and layer "config"' in claim
    assert 'parent_commit "c3"' in claim and RecipeDelta.from_document(json.loads(change)) == delta
    assert REPLAY_TOOL in tools
    assert (await _call(tools, "replay", canonical_id="inference:none")).startswith(ERROR)
    assert (await _call(tools_of("s1"), "replay", canonical_id="inference:older")).startswith(ERROR)


async def _no_replay(canonical_id: str) -> WarmReplay | None:
    return None


async def _no_reference(canonical_id: str, ref: str) -> str | None:
    return None


async def test_the_replay_tool_reads_a_patch_a_champions_replay_leaves_out_a_page_at_a_time(tools_of: Tools) -> None:
    text = "".join(f"+line {n}\n" for n in range(1000))

    async def warm_reference(canonical_id: str, ref: str) -> str | None:
        return text if (canonical_id, ref) == ("inference:older", "vllm/gate.patch") else None

    tools = tools_of("s1", SimpleNamespace(warm_replay=_no_replay, warm_reference=warm_reference))
    asked = {"canonical_id": "inference:older", "reference": "vllm/gate.patch"}

    first = await _call(tools, "replay", **asked)
    last = await _call(tools, "replay", **asked, offset=2 * PATCH_PAGE_CHARS)

    assert first.startswith(
        f"patch vllm/gate.patch that the replay of inference:older leaves out, characters 0 to {PATCH_PAGE_CHARS} "
        f"of {len(text)}"
    )
    assert text[:PATCH_PAGE_CHARS] in first and len(first) <= MAX_REPLY_CHARS
    assert first.endswith(f"more characters: ask again with offset {PATCH_PAGE_CHARS}")
    assert last.endswith(text[2 * PATCH_PAGE_CHARS :]) and "more characters" not in last
    assert (await _call(tools, "replay", canonical_id="inference:older", reference="other.patch")).startswith(ERROR)
    assert (await _call(tools_of("s1"), "replay", **asked)).startswith(ERROR)


def test_a_replay_from_another_image_says_where_its_gain_was_measured_and_what_it_leaves_out() -> None:
    delta = RecipeDelta(config=ConfigDelta(server_args="--max-num-seqs 256"))
    elsewhere = WarmReplay(
        "inference:older", "c3", delta, IntentLayer.CONFIG, "acceptance refused", "sha256:bbbb", ("patch p (blob b)",)
    )

    first, measured, left, claim, _change = render_replay(elsewhere).splitlines()

    assert first == "replay of inference:older on your head c3, its launch config only: acceptance refused"
    assert measured.startswith("its gain was measured on image sha256:bbbb, not this session's")
    assert left == "left out: patch p (blob b)" and claim.startswith("claim with parent_commit")


async def test_the_replay_tool_replays_another_branchs_test_by_its_request_id_on_the_branch_head(
    tools_of: Tools,
) -> None:
    tested = RecipeDelta(config=ConfigDelta(server_args="--max-num-seqs 256"))
    on_head = PeerReplay("r1", "s1", "c3", tested, IntentLayer.CONFIG)

    async def peer_replay(request_id: str) -> PeerReplay:
        if request_id != on_head.request_id:
            raise ValueError(f"{request_id} was measured without a change")
        return on_head

    tools = tools_of("s3", SimpleNamespace(peer_replay=peer_replay))

    first, claim, change = (await _call(tools, "replay", request_id="r1")).splitlines()

    assert first == "replay of r1, the change s1 tested, on your head c3"
    assert claim == (
        'claim with parent_commit "c3", target "warm start", mechanism "r1" and layer "config", then submit this '
        "change on that commit:"
    )
    assert RecipeDelta.from_document(json.loads(change)) == tested
    assert await _call(tools, "replay", request_id="r9") == f"{ERROR} ValueError: r9 was measured without a change"
    for both_or_neither in ({"request_id": "r1", "canonical_id": "inference:older"}, {}):
        assert (await _call(tools, "replay", **both_or_neither)).startswith(f"{ERROR} name a champion's canonical_id")
    assert (await _call(tools_of("s3"), "replay", request_id="r1")).startswith(f"{ERROR} no replay of r1")


async def test_a_peer_replay_says_which_kernel_of_the_heads_it_tests_in_place_of(tools_of: Tools) -> None:
    own = KernelArtifact(KernelKind.GEMM, "qkv_proj", "kernel/gemm/head.csv", "b" * 64)
    theirs = replace(own, ref="kernel/gemm/peer.csv", sha256="d" * 64)
    on_head = PeerReplay("r7", "s1", "c3", RecipeDelta(add_kernels=(theirs,)), IntentLayer.KERNEL, (own,))

    async def peer_replay(request_id: str) -> PeerReplay:
        return on_head

    tools = tools_of("s3", SimpleNamespace(peer_replay=peer_replay))

    first, replaced, claim, change = (await _call(tools, "replay", request_id="r7")).splitlines()

    assert first == "replay of r7, the change s1 tested, on your head c3"
    assert replaced == (
        "it replaces your head's gemm kernel head.csv for qkv_proj: a target loads one of a kind, so this tests s1's "
        "in place of yours, not on top of it"
    )
    assert 'layer "kernel"' in claim and RecipeDelta.from_document(json.loads(change)) == on_head.delta


async def test_every_tool_is_named_for_the_blackboard_and_takes_only_its_declared_arguments(tools_of: Tools) -> None:
    tools = tools_of("s1")

    assert sorted(tools) == sorted(
        f"blackboard_{name}"
        for name in (
            "lookup",
            "claim",
            "release",
            "search",
            "record",
            "branch_log",
            "append_branch_log",
            "learn",
            "learnings",
            "brief",
            "replay",
        )
    )
    assert all(tool.input_schema["additionalProperties"] is False for tool in tools.values())
    assert tools["blackboard_claim"].input_schema["required"] == ["parent_commit", "target", "mechanism", "layer"]
    assert tools["blackboard_lookup"].input_schema["properties"]["layer"]["enum"] == ["config", "source", "kernel"]


async def test_lookup_says_what_was_tried_on_the_state_and_elsewhere(tools_of: Tools) -> None:
    tools = tools_of("s1")

    tested = await _call(tools, "lookup", **GEMM_ON_C0, change=TUNED)
    free = await _call(tools, "lookup", **FLASH_ON_C1)
    elsewhere = await _call(tools, "lookup", **{**GEMM_ON_C0, "parent_commit": "i1"}, change=TUNED)

    assert tested.splitlines()[:2] == ["tested on c0", "- r1: improved +4.00%, committed as c1"]
    assert "- m1: improved +4.10%, merged as i1" in tested
    assert free == "free on c1"
    assert "- elsewhere, r1 on c0: improved +4.00%, committed as c1" in elsewhere


async def test_a_claim_is_the_handles_and_a_taken_one_is_refused_with_who_holds_it(tools_of: Tools) -> None:
    s1, s2 = tools_of("s1"), tools_of("s2")

    claimed = await _call(s1, "claim", **FLASH_ON_C1)
    refused = await _call(s2, "claim", **FLASH_ON_C1)
    released = await _call(s1, "release", **FLASH_ON_C1)
    again = await _call(s1, "release", **FLASH_ON_C1)

    assert claimed.splitlines()[:2] == [
        "claimed attention / flash decode on c1 for s1, expires in 60s",
        f"intent fingerprint (submit tests with it): {intent_fingerprint('attention', 'flash decode', IntentLayer.SOURCE)}",
    ]
    assert refused.startswith(f"{ERROR} refused, in_progress on c1, claimed by s1")
    assert released == "released the claim on c1"
    assert again.startswith(f"{ERROR} ClaimLost:")


async def test_a_granted_claim_says_what_the_briefing_knows_of_its_directions_family(tools_of: Tools) -> None:
    asked: list[tuple[Intent, RecipeDelta]] = []

    class Noting:
        async def startup_brief(self, start_commit: str) -> StartupBrief:
            raise AssertionError(start_commit)

        async def direction_note(self, intent: Intent, delta: RecipeDelta) -> str:
            asked.append((intent, delta))
            return "your direction is attention · other · source: commit odds 0.24 over 0.0 tests, no commit yet"

    claimed = await _call(tools_of("s1", Noting()), "claim", **FLASH_ON_C1, change=TUNED)
    plain = await _call(tools_of("s2"), "claim", **GEMM_ON_C0)

    ((intent, delta),) = asked
    assert claimed.splitlines()[2].startswith("your direction is attention · other · source")
    assert (intent.target, delta.fingerprint()) == ("attention", RecipeDelta.from_document(TUNED).fingerprint())
    assert "your direction" not in plain


async def test_a_claim_another_branch_is_testing_on_its_head_is_refused_saying_who_and_what_comes_next(
    tools_of: Tools,
) -> None:
    await _call(tools_of("s1"), "claim", **FLASH_ON_C1)

    refused = await _call(tools_of("s3"), "claim", **{**FLASH_ON_C1, "parent_commit": "c7"})

    assert refused == (
        f"{ERROR} refused, testing_elsewhere: s1 is testing this intent on c1; its outcome comes to your inbox when "
        "that test ends, and the intent is free again then"
    )


def test_an_answer_for_an_intent_tested_elsewhere_lists_the_tests_in_flight_with_their_branch() -> None:
    tried = intent("s1", "c1")
    held = Claim(ClaimKey("c1", tried.fingerprint), "s1", tried, "a", 60.0, 0.0, 0.0, 60.0, ClaimStatus.HELD, "r9")
    running = TestRecord(request("r9", tried), requested_at=1.0)

    answer = DedupAnswer(ClaimKey("c7", tried.fingerprint), "b", DedupStatus.TESTING_ELSEWHERE, held, (running,))

    assert render_answer(answer).splitlines()[1:] == ["- r9 on s1 from c1: in flight"]


def test_an_answer_for_a_change_another_branch_is_testing_on_the_same_state_says_it_is_the_same_change() -> None:
    running = TestRecord(request("r9", intent("s1", "c1")), requested_at=1.0)
    other = intent("s2", "c1", "decode batch", "more sequences")

    answer = DedupAnswer(ClaimKey("c1", other.fingerprint), "b", DedupStatus.TESTING_ELSEWHERE, None, (running,))

    assert render_answer(answer).splitlines()[0] == (
        "testing_elsewhere: s1 is testing the same change on c1; its outcome comes to your inbox when that test ends"
    )


async def test_a_claim_whose_change_misspells_a_key_is_refused_and_holds_nothing(tools_of: Tools) -> None:
    tools = tools_of("s1")

    misspelt = await _call(tools, "claim", **FLASH_ON_C1, change={"config": {"server_args": "--max-num-seqs 256"}})
    claimed = await _call(tools, "claim", **FLASH_ON_C1, change=TUNED)

    assert misspelt.startswith(f"{ERROR} RecipeError: unknown key 'server_args' in a config delta")
    assert claimed.startswith("claimed attention / flash decode on c1 for s1")


async def test_a_claim_states_its_ceiling_and_one_that_cannot_reach_the_bar_is_refused(tools_of: Tools) -> None:
    tools = tools_of("s1")

    claimed = (await _call(tools, "claim", **FLASH_ON_C1, target_share_pct=30)).splitlines()
    norm_on_c1 = {**FLASH_ON_C1, "target": "rms norm", "mechanism": "fused kernel", "change": TUNED}
    refused = await _call(tools, "claim", **norm_on_c1, target_share_pct=1.0)
    wrong = await _call(tools, "claim", **norm_on_c1, target_share_pct="most")

    assert claimed[2] == (
        "Amdahl ceiling +42.86% for a target worth 30.00% of GPU time; "
        "unverified, c1 has no op shares (start_analysis profiles it)"
    )
    assert refused.startswith(f"{ERROR} refused, a target worth 1.00% of GPU time on c1 can gain at most 1.01%")
    assert "below the bar of 1.60%" in refused
    assert wrong.startswith(f"{ERROR} ValueError: target_share_pct is a number")
    assert tools["blackboard_claim"].input_schema["properties"]["target_share_pct"]["maximum"] == 100


def test_the_ceiling_line_names_the_parents_largest_ops() -> None:
    shares = OpShares("c1", "job-7", "p1", {"attention": 22.0, "moe_gemm": 41.5, "norm": 1.0})
    stated = Intent("s1", "c1", "moe gemm", "tuned kernel", IntentLayer.KERNEL, 41.5)
    unstated = replace(stated, target_share_pct=None)

    assert render_ceiling(stated, shares).splitlines() == [
        "Amdahl ceiling +70.94% for a target worth 41.50% of GPU time",
        (
            "largest ops on c1 (job-7): moe_gemm 41.5% (ceiling +70.9%), attention 22.0% (ceiling +28.2%), "
            "norm 1.0% (ceiling +1.0%)"
        ),
    ]
    assert render_ceiling(unstated, shares).startswith("largest ops on c1")
    assert render_ceiling(replace(unstated, layer=IntentLayer.CONFIG), shares) == ""
    assert render_ceiling(unstated, None) == ""


async def test_search_and_record_answer_in_a_few_lines(tools_of: Tools) -> None:
    tools = tools_of("s1")

    hits = await _call(tools, "search", query="split kv", limit=50)
    failed = await _call(tools, "record", request_id="r3")
    kept = await _call(tools, "record", request_id="r1")

    assert hits.startswith("- [") and len(hits.splitlines()) <= MAX_LINES
    assert await _call(tools, "search", query="no such thing") == "nothing matched"
    assert failed.splitlines()[1] == "outcome: the candidate failed (server exited during warmup)"
    assert "threshold 1.00%, pooled r1" in kept
    assert (await _call(tools, "record", request_id="r404")).startswith(ERROR)


async def test_the_branch_log_is_this_branchs_to_read_and_to_add_to(tools_of: Tools) -> None:
    tools = tools_of("s1")

    logged = await _call(tools, "append_branch_log", kind="plan", content="profile decode next")
    plans = await _call(tools, "branch_log", kinds=["plan"])
    everything = await _call(tools, "branch_log")

    assert logged.startswith("logged ")
    assert plans.endswith("[plan] profile decode next") and len(plans.splitlines()) == 1
    assert "[hypothesis/confirmed] the MoE GEMM is bound by memory bandwidth" in everything
    assert (await _call(tools, "branch_log", kinds=["diary"])).startswith(f"{ERROR} ValueError")
    status = await _call(tools, "append_branch_log", kind="hypothesis", content="x", hypothesis_status="open")
    assert status.startswith("logged ")
    assert await _call(tools_of("s3"), "branch_log") == "no entries"


async def test_a_learning_is_written_for_this_branch_and_a_vague_one_comes_back_as_an_error(tools_of: Tools) -> None:
    tools = tools_of("s1")

    learnt = await _call(
        tools,
        "learn",
        kind="pitfall",
        content="tuning the moe gemm again on c1 gave nothing over the first tuning",
        target="moe gemm",
        mechanism="tuned kernel",
        layer="kernel",
        request_ids=["r4"],
    )
    vague = await _call(tools, "learn", kind="insight", content="optimize")
    unknown = await _call(tools, "learn", kind="rumour", content="the scheduler favours short branches")

    assert learnt.startswith("learnt ")
    assert vague.startswith("error: ValueError") and "at least 20 characters" in vague
    assert unknown.startswith("error: ValueError")
    assert tools["blackboard_learn"].input_schema["required"] == ["kind", "content"]
    assert tools["blackboard_learn"].input_schema["properties"]["content"]["maxLength"] == 600
    assert "retires" in tools["blackboard_learn"].input_schema["properties"]


async def test_a_past_sessions_lesson_is_corrected_or_retired_only_when_the_finder_knows_it(tools_of: Tools) -> None:
    class _Pool(SessionLearnings):
        def knows(self, lesson_id: str) -> bool:
            return lesson_id == LESSON

    tools, plain = tools_of("s1", learnings=_Pool()), tools_of("s1")
    fixed = "the bare --cuda-graph-max-bs is ambiguous here; the -decode form works"

    revised = await _call(tools, "learn", kind="pitfall", content=fixed, request_ids=["r4"], supersedes=LESSON)
    retired = await _call(tools, "learn", kind="other", content=fixed, request_ids=["r4"], retires=LESSON)
    unknown = await _call(tools, "learn", kind="pitfall", content=fixed, request_ids=["r4"], retires="lsn-ffffffffffff")
    elsewhere = await _call(plain, "learn", kind="pitfall", content=fixed, request_ids=["r4"], supersedes=LESSON)
    uncited = await _call(tools, "learn", kind="pitfall", content=fixed, supersedes=LESSON)

    assert revised.startswith("learnt ") and f"it revises {LESSON}" in revised
    assert f"it retires {LESSON}" in retired
    assert unknown.startswith("error: lsn-ffffffffffff is no live lesson") and elsewhere.startswith("error:")
    assert uncited.startswith("error: ValueError") and "request_ids" in uncited


async def test_a_granted_claim_lists_this_sessions_learnings_about_its_direction(tools_of: Tools) -> None:
    s1, s2 = tools_of("s1"), tools_of("s2")
    pitfall = "flash decode needs block size 16 on this image"
    await _call(s2, "learn", kind="pitfall", content=pitfall, target="flash decode", mechanism="block size")
    await _call(s2, "learn", kind="tooling", content="the profiler needs --record-shapes to name the gemm shapes")

    claimed = (await _call(s1, "claim", **FLASH_ON_C1)).splitlines()
    plain = await _call(
        s1,
        "claim",
        parent_commit="c1",
        target="sampler",
        mechanism="top-k fusion",
        layer="config",
        change={"config": {"extra_server_args": "--enable-sampler-fusion"}},
    )

    assert claimed[-2] == NOTES_HEADING
    assert claimed[-1].startswith(f"- [s2, pitfall about flash decode / block size] {pitfall} [")
    assert NOTES_HEADING not in plain and plain.startswith("claimed sampler / top-k fusion on c1")


async def _start(open_as: Open, request_id: str, of: Intent, server_args: str) -> None:
    """``of``'s branch claims it and the toolbox starts its test of ``server_args``, left in flight."""

    change = delta(server_args)
    claim = await open_as(Role.SPECIALIST_RUNTIME, of.branch).acquire(of, change.fingerprint(), ttl_seconds=TTL)
    toolbox = open_as(Role.TOOLBOX)
    await toolbox.write_request(request(request_id, of, change))
    await toolbox.attach_request(claim.key, request_id)


def _related(reply: str) -> list[str]:
    found = reply.splitlines()
    return found[found.index(RELATED_TITLE) + 1 :]


async def test_a_granted_claim_lists_other_branches_work_with_its_state_and_change(
    tools_of: Tools, open_as: Open
) -> None:
    norm = intent("s4", "c1", "rms norm", "fused kernel")
    await open_as(Role.SPECIALIST_RUNTIME, "s4").acquire(norm, delta("--fuse-norm").fingerprint(), ttl_seconds=TTL)
    await _start(open_as, "r6", intent("s4", "c1", "qkv projection", "single mmvq launch"), "--fuse-qkv")
    await _start(open_as, "r7", intent("s4", "c1", "rope", "fused rotary", IntentLayer.SOURCE), "--fuse-rope")
    await open_as(Role.TOOLBOX).write_result(result("r7"))
    flat = judgement(0.3, ("r7",), verdict=Verdict.FLAT)
    await open_as(Role.GATE).write_judgement(JudgementWrite("r7", flat, Conclusion.RECORDED_ONLY))
    qkv, rope = describe_change(delta("--fuse-qkv")), describe_change(delta("--fuse-rope"))

    related = _related(await _call(tools_of("s3"), "claim", **SAMPLER_ON_C1))

    assert related[:3] == [
        "- s4 claimed rms norm / fused kernel (kernel) on c1",
        f"- r6 s4, in flight: qkv projection / single mmvq launch (kernel) on c1; {qkv}",
        f"- r7 s4, flat +0.30%, recorded_only: rope / fused rotary (source) on c1; {rope}",
    ]
    assert any(line.startswith("- r2 s2, regressed -2.00%, recorded_only") for line in related[3:])


async def test_a_granted_claim_lists_neither_its_own_branchs_work_nor_replays(
    tools_of: Tools, open_as: Open, root: Path, clock: FakeClock
) -> None:
    s1 = tools_of("s1")
    replay = Intent("s4", "c1", REPLAY_TARGET, "r2", IntentLayer.CONFIG)
    await open_as(Role.SPECIALIST_RUNTIME, "s4").acquire(replay, delta("--replayed").fingerprint(), ttl_seconds=TTL)

    unrelated = _related(await _call(s1, "claim", **FLASH_ON_C1))
    again = _related(await _call(s1, "claim", **{**GEMM_ON_C0, "parent_commit": "c7"}, change=TUNED))
    replaying = await _call(
        tools_of("s5"), "claim", parent_commit="c1", target=REPLAY_TARGET, mechanism="r5", layer="config"
    )
    alone = LocalBlackboard(root.parent / "alone", Writer(Role.SPECIALIST_RUNTIME, "s1", "s1"), clock=clock)
    lonely = {tool.name: tool for tool in blackboard_tools(alone, branch="s1", ttl_seconds=60.0)}

    assert not any(line.startswith(("- r1 ", "- r4 ")) for line in unrelated)
    assert any(line.startswith("- r2 s2, ") for line in unrelated)
    assert not any(REPLAY_TARGET in line for line in unrelated)
    assert again[0].startswith("- r4 s1, flat +0.30%, recorded_only: moe gemm / tuned kernel (kernel) on c1; ")
    assert again[1].startswith("- r1 s1, improved +4.00%, committed as c1: moe gemm / tuned kernel (kernel) on c0; ")
    assert sum(line.startswith(("- r1 ", "- r4 ")) for line in again) == 2
    assert RELATED_TITLE not in replaying and replaying.startswith("claimed warm start / r5 on c1")
    assert RELATED_TITLE not in await _call(lonely, "claim", **FLASH_ON_C1)


async def test_a_granted_claims_list_is_capped_newest_first_and_fits_a_reply(tools_of: Tools, open_as: Open) -> None:
    mechanism = "fuse the q, k and v matvecs of every decode step into one kernel launch so the gpu idles less"
    for n in range(20):
        await _start(open_as, f"q{n}", intent("s4", "c1", f"qkv projection {n}", mechanism), f"--fuse-qkv-{n}")

    reply = await _call(tools_of("s3"), "claim", **SAMPLER_ON_C1)
    related = _related(reply)

    assert [line.split(" ", 2)[1] for line in related] == [f"q{n}" for n in range(19, 19 - RELATED_WORK, -1)]
    assert all(", in flight: qkv projection " in line and len(line) <= LINE_CHARS for line in related)


async def test_a_granted_claim_keeps_its_list_whole_and_drops_the_notes_that_do_not_fit(
    tools_of: Tools, open_as: Open
) -> None:
    notes = [f"- note {n}: " + "the block size decides whether flash decode stalls " * 8 for n in range(5)]

    class _Long:
        async def about(
            self, snapshot: BlackboardSnapshot, query: str, *, branch: str, room: int, family: object = None
        ) -> list[str]:
            return note_lines([notes[index] for index in notes_within(notes, room)])

        def knows(self, lesson_id: str) -> bool:
            return False

    mechanism = "fuse the q, k and v matvecs of every decode step into one kernel launch so the gpu idles less"
    for n in range(20):
        await _start(open_as, f"q{n}", intent("s4", "c1", f"qkv projection {n}", mechanism), f"--fuse-qkv-{n}")

    reply = await _call(tools_of("s3", learnings=_Long()), "claim", **SAMPLER_ON_C1)
    after = _related(reply)
    shown = after[RELATED_WORK:]

    assert len(reply) <= MAX_REPLY_CHARS
    assert [line.split(" ", 2)[1] for line in after[:RELATED_WORK]] == [f"q{n}" for n in range(19, 4, -1)]
    assert shown[0] == NOTES_HEADING and 0 < len(shown) - 1 < len(notes)
    assert shown[1:] == notes[: len(shown) - 1]


async def test_the_learnings_tool_finds_this_sessions_and_what_its_finder_adds(tools_of: Tools) -> None:
    class _Past:
        def __init__(self) -> None:
            self.asked: list[str] = []

        async def lines(self, snapshot: BlackboardSnapshot, query: str, *, limit: int, branch: str = "") -> list[str]:
            self.asked.append(branch)
            return ["Past sessions' learnings:", f"- [sess-0, same conditions, measured] {query} paid off [exp-1]"]

    s1 = tools_of("s1")
    await _call(s1, "learn", kind="insight", content="attention dominates decode at conc 64 on this model")
    finder = _Past()

    found = (await _call(s1, "learnings", query="attention decode")).splitlines()
    none = await _call(s1, "learnings", query="speculative draft tokens")
    past = await _call(tools_of("s1", learnings=finder), "learnings", query="fp8 kv cache")

    assert found[0] == "This session's learnings:" and "attention dominates decode at conc 64" in found[1]
    assert none == "nothing matched"
    assert past.splitlines() == [
        "Past sessions' learnings:",
        "- [sess-0, same conditions, measured] fp8 kv cache paid off [exp-1]",
    ]
    assert finder.asked == ["s1"]


async def test_a_claim_and_the_learnings_tool_log_what_they_showed_the_branch(tools_of: Tools, tmp_path: Path) -> None:
    path = tmp_path / "reports" / LEARNINGS_LOG
    s1 = tools_of("s1", learnings=SessionLearnings(RetrievalLog(path)))
    pitfall = "flash decode stalls unless the block size is 16"
    await _call(tools_of("s2"), "learn", kind="pitfall", content=pitfall, target="flash decode", mechanism="block size")

    await _call(s1, "claim", **FLASH_ON_C1)
    await _call(s1, "learnings", query="block size")
    logged = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    assert [(line["branch"], line["source"], line["query"], len(line["here"])) for line in logged] == [
        ("s1", "claim", "attention flash decode", 1),
        ("s1", "tool", "block size", 1),
    ]


async def test_a_claims_log_line_names_just_the_notes_its_reply_had_room_for(
    tools_of: Tools, open_as: Open, tmp_path: Path
) -> None:
    path = tmp_path / "reports" / LEARNINGS_LOG
    s2 = tools_of("s2")
    for n in range(5):
        content = f"pitfall {n}: " + "the block size decides whether flash decode stalls " * 10
        await _call(s2, "learn", kind="pitfall", content=content, target="flash decode", mechanism="block size")
    mechanism = "fuse the q, k and v matvecs of every decode step into one kernel launch so the gpu idles less"
    for n in range(20):
        await _start(open_as, f"q{n}", intent("s4", "c1", f"qkv projection {n}", mechanism), f"--fuse-qkv-{n}")

    reply = await _call(tools_of("s1", learnings=SessionLearnings(RetrievalLog(path))), "claim", **FLASH_ON_C1)
    found = reply.splitlines()
    shown = [line[line.rindex("[") + 1 : -1] for line in found[found.index(NOTES_HEADING) + 1 :]]
    (logged,) = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    assert len(reply) <= MAX_REPLY_CHARS and 0 < len(shown) < 5
    assert logged["here"] == shown


async def test_the_brief_comes_from_the_briefing_the_tools_are_given(tools_of: Tools) -> None:
    class _Briefing:
        async def startup_brief(self, start_commit: str) -> StartupBrief:
            lessons = tuple(f"lesson {index}" for index in range(MAX_LINES + 5))
            return StartupBrief(start_commit, (), leads=("recipe: try expert parallel",), lessons=lessons)

    local = await _call(tools_of("s1"), "brief", start_commit="c1")
    briefed = await _call(tools_of("s1", _Briefing()), "brief", start_commit="c1")

    assert local.splitlines()[:3] == [
        "Startup brief from c1",
        "Tried:",
        "- moe gemm / tuned kernel on c1: recorded_only +0.30% (add args --max-num-seqs 512)",
    ]
    assert "- moe gemm / tuned kernel on c0: committed +4.00% (add args --max-num-seqs 256)" in local
    assert "- scheduler / chunked prefill on c0: not judged" in local
    assert "Lessons:\n- lesson 0" in briefed and "... 5 more\nLeads:\n- recipe: try expert parallel" in briefed


def test_a_test_tried_without_a_change_says_so_rather_than_reading_as_no_gain() -> None:
    tried = (
        TriedDirection(
            "c0",
            "r1",
            "torch compile",
            "inductor fusion",
            IntentLayer.CONFIG,
            Verdict.FLAT,
            Conclusion.RECORDED_ONLY,
            0.22,
            NO_CHANGE,
        ),
        TriedDirection(
            "c0",
            "r2",
            "decode batching",
            "raise max-num-seqs",
            IntentLayer.CONFIG,
            Verdict.FLAT,
            Conclusion.RECORDED_ONLY,
            0.1,
            "add args --max-num-seqs 256",
        ),
    )

    lines = render_brief(StartupBrief("c1", tried)).splitlines()

    assert lines[2:4] == [
        "- torch compile / inductor fusion on c0: recorded_only +0.22% (measured without a change: its delta was empty)",
        "- decode batching / raise max-num-seqs on c0: recorded_only +0.10% (add args --max-num-seqs 256)",
    ]


def test_the_brief_lists_every_op_of_at_least_one_percent_with_its_ceiling_before_what_was_tried() -> None:
    many = OpShares("c1", "job-1", "", {f"op{index}": index / 2 for index in range(1, 20)} | {"gemm": 50.0})
    few = OpShares("c1", "job-2", "", {"gemm": 50.0, "norm": 1.0, "copy": 0.9})
    profiled = render_brief(StartupBrief("c1", (), op_shares=many)).splitlines()

    assert profiled[1:4] == [
        "Ceilings (largest ops; claim with target_share_pct):",
        "- gemm: 50.0% of GPU time, at most +100.0%",
        "- op19: 9.5% of GPU time, at most +10.5%",
    ]
    assert len(profiled) == 2 + CEILING_OPS
    assert render_brief(StartupBrief("c1", (), op_shares=few)).splitlines()[2:] == [
        "- gemm: 50.0% of GPU time, at most +100.0%",
        "- norm: 1.0% of GPU time, at most +1.0%",
    ]
    assert "Ceilings" not in render_brief(StartupBrief("c1", ()))


def test_a_long_brief_line_is_cut_before_the_id_it_ends_with_and_keeps_the_id() -> None:
    """The id is what the specialist revises or retires a lesson by and cites an Experience by."""
    learning = "[MB-20260101T000000Z-0a1b2c3d, same conditions, unmeasured] Why profiles fail " + "in this image " * 9
    prior = (
        "prior: HL_SELF_PROFILE_START=8000 HL_SELF_PROFILE_STEPS=30 patch/sglang/" + "3face767" * 8 + ": revert -0.3%"
    )
    ids = ("[exp-0a1b2c3d4e5f60718293a4b5c6d7e8f9]", "[lsn-0a1b2c3d4e5f]")

    shown = render_brief(
        StartupBrief("c1", (), lessons=(f"learnt before: {learning} {ids[1]}", f"{prior} {ids[0]}"))
    ).splitlines()

    assert [line[-len(found) :] for line, found in zip(shown[2:4], ids[::-1])] == list(ids[::-1])
    assert all(len(line) == LINE_CHARS and f"... {found}" in line for line, found in zip(shown[2:4], ids[::-1]))
    assert shown[2].startswith("- learnt before: [MB-20260101T000000Z-0a1b2c3d, same conditions, unmeasured] Why")


def test_a_long_brief_line_without_an_id_at_its_end_is_cut_at_the_end() -> None:
    tagged = "tried [moe gemm, tuned kernel] " + "x" * 200 + " [kind, purpose]"

    [shown] = render_brief(StartupBrief("c1", (), leads=(tagged,))).splitlines()[2:]

    assert shown == f"- {tagged}"[: LINE_CHARS - 3] + "..."


async def test_bad_arguments_come_back_as_marked_errors(tools_of: Tools) -> None:
    tools = tools_of("s1")

    unknown_mode = await _call(tools, "lookup", **GEMM_ON_C0, change={"config": {"args_mode": "sideways"}})
    missing = await _call(tools, "search")
    bad_layer = await _call(tools, "claim", **{**FLASH_ON_C1, "layer": "firmware"})

    assert unknown_mode.startswith(f"{ERROR} RecipeError")
    assert missing == f"{ERROR} KeyError: 'query'"
    assert bad_layer.startswith(f"{ERROR} ValueError")


def test_long_lists_stop_at_the_cap_and_say_how_many_more() -> None:
    shown = lines([f"item {index}" for index in range(MAX_LINES + 3)] + ["x" * 500])

    assert len(shown) == MAX_LINES + 1 and shown[-1] == "... 4 more"
    assert lines(["x" * 500])[0].endswith("...") and len(lines(["x" * 500])[0]) == 160


def test_a_withdrawn_or_unmeasured_test_says_so_and_why() -> None:
    asked = request("r1", intent("s1", "c0"))
    withdrawn = TestRecord(asked, withdrawn_at=1.0, withdrawal_reason="branch s1 stopped")
    lost = TestRecord(asked, result("r1", validity=Validity.MEASUREMENT_FAILED, failure_reason="no healthy node"))

    assert outcome(withdrawn) == "withdrawn (branch s1 stopped)"
    assert outcome(lost) == "not measured (no healthy node)"
