# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""An iteration's bench runs alone (arbor/measure/company.py): the campaign's own work beside the server is stopped
before the bench, a reading taken beside it is not booked, and another tenant's is said on the row."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from arbor import outcome as oc
from arbor.execute import turns, watch
from arbor.measure import company
from arbor.policy import claude_loop
from arbor.tests.test_iteration_exits import INVALID, REVERT, Booked, Turn, after_a_clean_serve

START = "Thu Nov 19 01:00:00 2026"
CONFIG = {"gpu_ids": "0,1,2,3"}


class Box:
    """A container: its processes as ``ps`` lists them, what SIGTERM does to them, and the node's cards."""

    def __init__(self):
        self.procs = {(1, START): (0, "sleep infinity"), (40, START): (1, "bash")}
        self.deaf: set[int] = set()  # processes that do not stop on SIGTERM
        self.cards = {0: 60, 1: 60, 2: 60, 3: 60, 4: 0, 5: 0, 6: 1, 7: 0}
        self.signalled: list[int] = []

    def start(self, pid, cmd, parent=1):
        self.procs[(pid, START)] = (parent, cmd)

    def listing(self, container):
        return dict(self.procs)

    def docker(self, container, argv, timeout=60):
        if argv[:2] == ["kill", "-TERM"]:
            for pid in map(int, argv[2:]):
                self.signalled.append(pid)
                if pid not in self.deaf:
                    self.procs.pop((pid, START), None)
        return SimpleNamespace(returncode=0, stdout="")


class Clock:
    """The stop's clock (company.before's ``clock``): a sleep moves it on at once, so a stop's grace passes without
    the suite waiting for it (with ``time.sleep`` alone faked, the wait for a process that does not stop spun for
    the whole 30 s grace)."""

    def __init__(self):
        self.now = 1_800_000_000.0
        self.slept: list[float] = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture
def box(monkeypatch, tmp_path):
    it = Box()
    monkeypatch.setattr(turns, "container_procs", it.listing)
    monkeypatch.setattr(turns, "_docker", it.docker)
    monkeypatch.setattr(turns, "SERVER_PATTERN", "[v]llm serve")
    monkeypatch.setattr(turns, "BENCH_PATTERN", "bash /pack/[b]ench.sh")
    monkeypatch.setattr(watch, "gpu_vram_used", lambda ids=None: dict(it.cards))
    monkeypatch.setattr(company, "_container_id", lambda container: f"id-of-{container}")
    it.clock = Clock()  # given to each stop (company.before's ``clock``)
    assert company.note_base(tmp_path, "c")
    it.start(100, "bash start.sh")  # a wrapper the server turn's agent wrote
    it.start(101, "python -m vllm serve --port 8001", parent=100)
    it.start(102, "vllm worker", parent=101)
    return it


def test_what_was_in_the_container_before_the_session_and_the_server_s_own_are_not_the_campaign_s_work(box, tmp_path):
    assert company.own(tmp_path, "c") == {}, "the base, the server, its workers and the wrapper that started it"
    box.start(200, "python tune_gemm.py --gpu 5")
    box.start(201, "bash /pack/bench.sh")
    box.start(202, "aiperf profile", parent=201)
    assert company.own(tmp_path, "c") == {200: (1, "python tune_gemm.py --gpu 5")}
    assert company.own(tmp_path, None) is None and company.own(tmp_path / "other", "c") is None
    assert json.loads((tmp_path / company.FILE).read_text())["container"] == "id-of-c"
    assert not company.note_base(tmp_path, None)


def test_before_a_bench_the_campaign_s_own_work_is_stopped_and_the_bench_goes_ahead(box, tmp_path):
    box.start(200, "python tune_gemm.py --gpu 5")
    box.start(210, "bash sweep.sh")
    box.start(211, "python microbench.py", parent=210)
    box.cards[5] = 20

    said = company.before(CONFIG, tmp_path, "c", clock=box.clock)

    assert said["stopped"] == ["200 python tune_gemm.py --gpu 5", "210 bash sweep.sh", "211 python microbench.py"]
    assert "shared" not in said and "left" not in said and box.signalled[:2] == [200, 210], "the roots first"
    assert (101, START) in box.procs, "the server it measures is left alone"
    assert said["note"] == {"when": "before", "cards": {"5": 20}}, "what holds card 5 now is not the campaign's"


def test_one_that_does_not_stop_with_another_card_in_use_means_no_bench(box, tmp_path):
    box.start(200, "python tune_gemm.py --gpu 5")
    box.deaf.add(200)
    box.cards[5] = 20
    said = company.before(CONFIG, tmp_path, "c", clock=box.clock)
    assert said["left"] == ["200 python tune_gemm.py --gpu 5"] and "did not stop before the bench" in said["shared"]
    assert "card 5 holds 20 GB" in said["shared"] and box.signalled.count(200) == 2, "SIGTERM twice, never more"
    assert 30 <= sum(box.clock.slept) <= 36, "the grace is waited for, then 5 s after the second SIGTERM"
    box.cards[5] = 0
    said = company.before(CONFIG, tmp_path, "c", clock=box.clock)
    assert "shared" not in said and said["left"], "nothing of the node's other cards in use: the bench goes ahead"


def test_another_tenant_on_the_node_s_other_cards_is_said_and_not_refused(box, tmp_path):
    box.cards[6] = 70
    assert company.before(CONFIG, tmp_path, "c", clock=box.clock) == {"note": {"when": "before", "cards": {"6": 70}}}
    assert company.others({"gpu_ids": "0,1,2,3,4,5,6,7"}) == {}, "every card is the campaign's own"
    assert company.others({}) == {}, "no lease by number: nothing is called another's"


def test_while_the_harness_waits_the_campaign_s_work_beside_the_bench_is_seen(box, tmp_path):
    box.start(201, "bash /pack/bench.sh")
    assert company.during(CONFIG, tmp_path, "c") == {}
    box.cards[4] = 30
    assert company.during(CONFIG, tmp_path, "c") == {"note": {"when": "during", "cards": {"4": 30}}}
    assert company.during(CONFIG, tmp_path, "c", {"cards": {"4": 30}}) == {}, "said before: not said again"
    box.start(300, "python tune_gemm.py --gpu 4")
    said = company.during(CONFIG, tmp_path, "c")
    assert "ran during the bench" in said["shared"] and said["own"] == ["300 python tune_gemm.py --gpu 4"]
    assert box.signalled == [], "the reading is what is lost; the caller stops the bench"


def test_a_reading_that_cannot_be_taken_holds_nothing_back(box, tmp_path, monkeypatch):
    monkeypatch.setattr(turns, "container_procs", lambda container: None)
    assert company.before(CONFIG, tmp_path, "c", clock=box.clock) == {} and company.during(CONFIG, tmp_path, "c") == {}
    monkeypatch.setattr(turns, "container_procs", lambda container: (_ for _ in ()).throw(OSError("docker")))
    assert company.before(CONFIG, tmp_path, "c", clock=box.clock) == {"error": "docker"}


# ── the agent is told ───────────────────────────────────────────────────────────────────────────────────────────────


def test_both_turns_that_could_start_work_beside_a_bench_are_told_not_to(loop_files):
    import inspect

    source = "\n".join(loop_files.values())  # every file of the loop's package: the bench's words live in a part
    assert "{ALONE_RULE}" in inspect.getsource(claude_loop._build_agent_prompt), "the turn that proposes"
    assert source.count("{BENCH_ALONE_RULE}") == 1, "the turn that starts and watches the bench"
    assert "must have ended when your turn ends" in claude_loop.ALONE_RULE
    assert "start nothing else on the node" in claude_loop.BENCH_ALONE_RULE


# ── the outcome ─────────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_bench_that_shared_the_node_is_not_measured_and_the_agent_s():
    out = oc.classify(oc.Obs("measure", oc.BENCH_SHARED))
    assert (out.verdict, out.cause, out.by, out.streak, out.revisit) == (
        oc.NOT_MEASURED,
        "bench_shared",
        oc.AGENT,
        oc.PLUS,
        True,
    )
    assert oc.WHERE[oc.BENCH_SHARED] == ("measure",) and "bench_shared" in oc.causes()


# ── the iteration ───────────────────────────────────────────────────────────────────────────────────────────────────


def test_an_iteration_whose_bench_would_be_shared_is_not_measured_before_any_bench_runs(tmp_path, monkeypatch):
    why = "1 of the campaign's own processes did not stop before the bench (200 python tune.py), and card 5 holds 20 GB"
    calls = []
    monkeypatch.setattr(
        company, "before", lambda *a, **k: calls.append(1) or ({"shared": why} if len(calls) > 1 else {})
    )
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn())
    assert got == Booked(**INVALID, intent="WIN")
    assert (row["cause"], row["by"], row["reason"]) == ("bench_shared", "agent", why)


def test_another_tenant_s_company_is_on_the_row_and_the_reading_is_booked(tmp_path, monkeypatch):
    note = {"when": "before", "cards": {"6": 70}}
    monkeypatch.setattr(company, "before", lambda *a, **k: {"note": note})
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn())
    assert got == Booked(**REVERT, intent="WIN") and row["company"] == note


# ── a change that was never built ─────────────────────────────────────────────────────────────────────────────────


def test_a_change_that_was_never_built_is_the_agent_s_and_is_measured_at_its_revisit():
    out = oc.classify(oc.Obs("measure", oc.CHANGE_UNBUILT))
    assert (out.verdict, out.cause, out.by, out.streak, out.revisit) == (
        oc.NOT_MEASURED,
        "change_unbuilt",
        oc.AGENT,
        oc.PLUS,
        True,
    )


def test_an_unbuilt_change_whose_sources_the_config_names_has_its_reading_set_aside(tmp_path, monkeypatch):
    from arbor.execute import builds

    seen = [{"tree": "/ws/aiter", "files": ["csrc/gemm.cu"], "named": True}]
    calls = []
    monkeypatch.setattr(builds, "unbuilt", lambda *a, **k: calls.append(1) or (seen if len(calls) > 1 else []))
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn())
    assert got == Booked(**INVALID, intent="WIN") and (row["cause"], row["by"]) == ("change_unbuilt", "agent")
    assert "it was not built" in row["reason"] and "/ws/aiter: csrc/gemm.cu" in row["reason"]


def test_one_told_by_suffix_alone_is_on_the_row_and_its_reading_is_judged(tmp_path, monkeypatch):
    from arbor.execute import builds

    seen = [{"tree": "/ws/aiter", "files": ["csrc/gemm.cu"], "named": False}]
    monkeypatch.setattr(builds, "unbuilt", lambda *a, **k: seen)
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn())
    assert got == Booked(**REVERT, intent="WIN")
    assert row["unbuilt"] == [{"tree": "/ws/aiter", "files": ["csrc/gemm.cu"]}]


def test_the_wait_for_a_detached_bench_ends_when_the_campaign_s_work_is_seen_beside_it(tmp_path, monkeypatch):
    import asyncio

    monkeypatch.setattr(claude_loop.bounds, "DONE_POLL_S", 0.01)
    monkeypatch.setattr(claude_loop.bounds, "COMPANY_POLL_S", 0.0)
    monkeypatch.setattr(claude_loop.bounds, "_detached_bench_pid", lambda bench_dir: 4242)
    asked = []

    async def turn():
        return "the bench is running; my wait ended"

    def company_now():
        asked.append(1)
        return len(asked) >= 3

    import time

    waits = claude_loop._Watch(
        done=tmp_path / "bench_output.json", floor_minutes=None, bench_dir=tmp_path, company=company_now
    )
    out = asyncio.run(claude_loop._until_done(turn(), waits, time.time(), wait_cap=3600))
    assert out == "the bench is running; my wait ended" and len(asked) == 3, "asked until it says so, then no more"
