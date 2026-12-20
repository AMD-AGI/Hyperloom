# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``ask`` (arbor/knowledge/ask.py): retrieval, what the reader is given, the check of every claim's quote
against the pinned page, the answer withheld when nothing checks out, the answer cache, the log and the budget. The
reader is a fake that answers by the excerpts it is given; the sources are the step-1 tests' world."""

from __future__ import annotations

import json

from arbor.knowledge import __main__ as cli
from arbor.knowledge import ask, search
from arbor.tests.test_knowledge import _world, isolated  # noqa: F401 - the fixture


class Reader:
    """A reader that answers with ``claims`` built from the excerpts it was given, and records its calls."""

    def __init__(self, claims=None, answer="Each CU has 160 KiB of LDS on gfx950.", output=True):
        self.calls, self.claims, self.answer, self.output = [], claims, answer, output

    def __call__(self, text, cwd, dirs, model, budget_usd):
        self.calls.append({"text": text, "cwd": cwd, "dirs": dirs, "model": model, "budget": budget_usd})
        if not self.output:
            return {"output": None, "cost_usd": 0.01, "turns": 8, "error": "error_max_turns: no result"}
        cite = next(line.split(" ")[1] for line in text.splitlines() if line.startswith("[") and "hw@" in line)
        claims = self.claims(cite) if self.claims else [
            {"text": "160 KiB of LDS per CU", "cite": cite, "quote": "Each CU has 160 KiB of LDS with 64 banks"},
            {"text": "made up", "cite": cite, "quote": "Each CU has 512 KiB of LDS"},
            {"text": "elsewhere", "cite": cite.replace("hw@", "nope@"), "quote": "Each CU"}]
        return {"output": {"answer": self.answer, "claims": claims, "not_found": ["L1 size"], "caveats": []},
                "cost_usd": 0.012, "turns": 2, "error": ""}


def test_ask_gives_the_reader_the_excerpts_and_keeps_only_claims_that_check_out(tmp_path) -> None:
    reg, _ = _world(tmp_path)
    reader = Reader()
    r = ask.ask(search.Context.from_env(registry_path=reg), "LDS per CU on gfx950", ask.Asking(reader=reader))

    call = reader.calls[0]
    assert "QUESTION: LDS per CU on gfx950" in call["text"] and "technique-only" in call["text"]
    assert f"hw: {tmp_path / 'hw'}" in call["text"] and str(tmp_path / "hw") in call["dirs"]
    assert call["model"] == ask.READER_MODEL and call["budget"] == ask.READER_BUDGET_USD
    assert [c["quote"] for c in r["claims"]] == ["Each CU has 160 KiB of LDS with 64 banks"]
    assert sorted(d["why"] for d in r["dropped"]) == ["its quote is not in the cited lines",
                                                     "nope is not one of the campaign's sources"]
    assert r["answer"].startswith("Each CU has 160 KiB") and r["not_found"] == ["L1 size"]
    text = ask.render_ask(r)
    assert "[1] hw@" in text and "(2 of the reader's claims dropped:" in text and r["chars"] == len(text)


def test_an_answer_with_no_claim_that_checks_out_is_withheld(tmp_path, capsys) -> None:
    reg, _ = _world(tmp_path)
    bad = Reader(claims=lambda cite: [{"text": "x", "cite": cite, "quote": "HBM is 99 TB/s"}])
    r = ask.ask(search.Context.from_env(registry_path=reg), "HBM bandwidth", ask.Asking(reader=bad))
    assert r["answer"] == "" and r["error"].startswith("no claim's citation checked out")
    assert ask.render_ask(r).endswith("no answer: no claim's citation checked out: the answer is withheld")

    silent = Reader(output=False)
    r = ask.ask(search.Context.from_env(registry_path=reg), "LDS banks", ask.Asking(reader=silent))
    assert r["answer"] == "" and r["error"] == "error_max_turns: no result"


def test_the_same_question_at_the_same_pins_is_answered_from_the_cache(tmp_path, monkeypatch) -> None:
    reg, sources = _world(tmp_path)
    session = tmp_path / "session"
    monkeypatch.setenv("ARBOR_KNOWLEDGE_SESSION", str(session))
    monkeypatch.setenv("ARBOR_KNOWLEDGE_ITERATION", "3")
    reader = Reader()
    first = ask.ask(search.Context.from_env(registry_path=reg), "LDS per CU on gfx950", ask.Asking(reader=reader))
    again = ask.ask(search.Context.from_env(registry_path=reg), "  lds per CU on   GFX950 ", ask.Asking(reader=reader))
    assert len(reader.calls) == 1 and again["cached"] and again["claims"] == first["claims"]

    (tmp_path / "hw" / "cdna4" / "memory.md").write_text((tmp_path / "hw" / "cdna4" / "memory.md").read_text() + "\n")
    from arbor.knowledge import cache
    cache.sync(sources[0])
    ask.ask(search.Context.from_env(registry_path=reg), "LDS per CU on gfx950", ask.Asking(reader=reader))
    assert len(reader.calls) == 2, "a new pin is a new question"

    log = [json.loads(x) for x in (session / "knowledge" / search.LOG).read_text().splitlines()]
    assert [(r["verb"], r["cached"], r["cost_usd"]) for r in log] == [("ask", False, 0.012), ("ask", True, 0.0),
                                                                    ("ask", False, 0.012)]
    assert log[0]["claims"] and log[0]["dropped"] == 2


def test_ask_has_its_own_budget_and_the_command_says_when_there_is_no_answer(tmp_path, monkeypatch,
                                                                             capsys) -> None:
    reg, _ = _world(tmp_path)
    config = tmp_path / "campaign.json"
    config.write_text(json.dumps({"knowledge": {"budget": {"ask": 1}, "reader_model": "claude-haiku-5-5"}}))
    monkeypatch.setenv("ARBOR_KNOWLEDGE_SESSION", str(tmp_path / "session"))
    monkeypatch.setenv("ARBOR_KNOWLEDGE_ITERATION", "1")
    monkeypatch.setenv("ARBOR_KNOWLEDGE_CONFIG", str(config))
    reader = Reader()
    monkeypatch.setattr(ask, "run_reader", reader)

    assert cli.main(["--registry", str(reg), "ask", "LDS per CU"]) == 0
    assert reader.calls[0]["model"] == "claude-haiku-5-5", "the config chooses the reader"
    assert capsys.readouterr().out.startswith("knowledge ask: 'LDS per CU' (claude-haiku-5-5)")
    assert cli.main(["--registry", str(reg), "ask", "HBM"]) == 3

    monkeypatch.setenv("ARBOR_KNOWLEDGE_ITERATION", "2")
    monkeypatch.setattr(ask, "run_reader", Reader(output=False))
    assert cli.main(["--registry", str(reg), "ask", "something else"]) == 1
    assert "no answer:" in capsys.readouterr().out


def test_ask_is_narrowed_to_a_source_or_a_scope_as_find_is(tmp_path, capsys) -> None:
    reg, _ = _world(tmp_path)
    ctx = search.Context.from_env(registry_path=reg)
    reader = Reader()
    wide = ask.ask(ctx, "LDS per CU", ask.Asking(reader=reader))
    one = ask.ask(ctx, "LDS per CU", ask.Asking(reader=reader), within=search.Within(only=["hw"]))
    assert len(wide["sources"]) == 2 and [s.split("@")[0] for s in one["sources"]] == ["hw"]
    assert len(reader.calls) == 2 and not one.get("cached"), "an answer is cached for the sources it was asked of"
    assert "aiter@" not in reader.calls[1]["text"] and one["claims"]
    assert ask.ask(ctx, "LDS per CU", ask.Asking(reader=reader), within=search.Within(only=["hw"])).get("cached") and len(reader.calls) == 2
    # The other source alone has nothing on the question: no reader is called for it.
    assert ask.ask(ctx, "LDS per CU", ask.Asking(reader=reader), within=search.Within(only=["aiter"]))["error"] and len(reader.calls) == 2
    assert [s.id for s in search.narrowed(ctx, scope="no-such-scope").sources] == [s.id for s in ctx.sources \
                                                                                   if not s.scope]
    assert search.narrowed(ctx) is ctx
    capsys.readouterr()
    assert cli.main(["--registry", str(reg), "ask", "LDS per CU", "--source", "nope"]) == 2
    assert "nope is not one of this campaign's sources" in capsys.readouterr().err


def test_a_long_reply_is_trimmed_to_its_cap_caveats_first(tmp_path) -> None:
    reg, _ = _world(tmp_path)

    class Wordy(Reader):
        def __call__(self, *a):
            out = super().__call__(*a)
            out["output"].update(answer="LDS " * 400, not_found=["n" * 190] * 5, caveats=["c" * 190] * 5)
            return out

    r = ask.ask(search.Context.from_env(registry_path=reg), "LDS per CU", ask.Asking(reader=Wordy()))
    assert r["chars"] <= ask.ASK_CHARS and r["claims"], "claims are kept over caveats"
    assert len(r["caveats"]) < 5 and r["answer"].endswith(" …")


def test_a_correction_reaches_the_reader_and_the_reply_whatever_the_reader_says(tmp_path) -> None:
    from arbor.knowledge import cache
    from arbor.tests.test_knowledge import STALE

    reg, sources = _world(tmp_path, stale=STALE)
    reader = Reader()
    r = ask.ask(search.Context.from_env(registry_path=reg), "LDS per CU on gfx950", ask.Asking(reader=reader))
    assert 'CORRECTION: line 9: "160 KiB of LDS" -> 999 KiB' in reader.calls[0]["text"]
    assert "answer with the correction" in reader.calls[0]["text"]
    assert r["corrections"] and r["corrections"][0].startswith('hw:cdna4/memory.md line 9: "160 KiB of LDS"'), \
        "the claim quotes a corrected line, so the reply carries the correction"
    assert "\nCORRECTION: hw:cdna4/memory.md line 9:" in ask.render_ask(r)

    (tmp_path / "STALE.md").write_text(STALE.replace("999 KiB", "888 KiB"))
    cache.sync(sources[0])
    r = ask.ask(search.Context.from_env(registry_path=reg), "LDS per CU on gfx950", ask.Asking(reader=reader))
    assert len(reader.calls) == 2 and "888 KiB" in r["corrections"][0], "a new correction is a new question"


def test_a_session_that_ends_in_an_error_is_recorded_without_the_credentials_in_its_words(tmp_path, monkeypatch,
                                                                                         caplog) -> None:
    """The reader's session holds the gateway's credential, and an SDK's error can quote the request it made. The
    failure is recorded at debug level with its frames, through the redaction: neither a key's value nor a
    header's token is in the record, and the record carries no traceback of its own beside its text."""
    import logging
    import sys
    import types

    key, token = "made-up-key-" + "k3y" * 6, "made-up-" + "t0ken" * 5

    async def failing(prompt, options):
        raise RuntimeError(f"401 from the gateway for a request with x-api-key: {key} and Authorization: Bearer {token}")
        yield  # pragma: no cover - makes this an async generator, as the SDK's query is

    sdk = types.ModuleType("claude_agent_sdk")      # a stand-in: the test runs where the SDK is not installed
    sdk.ClaudeAgentOptions = lambda **kw: kw
    sdk.ResultMessage = type("ResultMessage", (), {})
    sdk.query = failing
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)
    with caplog.at_level(logging.DEBUG, logger="arbor.knowledge.ask"):
        read = ask.run_reader("a question", tmp_path, [], "a-model", 0.1)

    assert read["output"] is None and read["error"].startswith("RuntimeError: 401 from the gateway")
    records = [r for r in caplog.records if r.name == "arbor.knowledge.ask"]
    assert len(records) == 1 and records[0].levelno == logging.DEBUG, "the failure is recorded, at debug level"
    said = records[0].getMessage()
    assert "Traceback" in said and "RuntimeError: 401 from the gateway" in said, "with its frames and its words"
    assert key not in said and token not in said and "<redacted>" in said
    assert records[0].exc_info is None, "a traceback beside the text would be written as it is"


def test_what_an_ask_says_of_a_failed_session_holds_no_credential(tmp_path, monkeypatch) -> None:
    """The words of a session's error reach the reply an agent reads and the session's knowledge log. They go
    through the redaction first: a key or a header token that the error quotes is in neither, whether the session
    raised or ended with an error result."""
    import sys
    import types

    key, token = "made-up-key-" + "k3y" * 6, "made-up-" + "t0ken" * 5
    reg, _ = _world(tmp_path)
    session = tmp_path / "session"
    monkeypatch.setenv("ARBOR_KNOWLEDGE_SESSION", str(session))
    monkeypatch.setenv("ARBOR_KNOWLEDGE_ITERATION", "1")

    class ResultMessage:
        total_cost_usd, num_turns, is_error, subtype, structured_output = 0.0, 1, True, "error_during_execution", None
        result = f"the request with x-api-key: {key} was refused"

    async def raising(prompt, options):
        raise RuntimeError(f"401 for a request with x-api-key: {key} and Authorization: Bearer {token}")
        yield  # pragma: no cover - makes this an async generator, as the SDK's query is

    async def error_result(prompt, options):
        yield ResultMessage()

    sdk = types.ModuleType("claude_agent_sdk")
    sdk.ClaudeAgentOptions = lambda **kw: kw
    sdk.ResultMessage = ResultMessage
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)
    for n, query in enumerate((raising, error_result)):
        sdk.query = query
        r = ask.ask(search.Context.from_env(registry_path=reg), f"LDS per CU on gfx950, asked {n}")
        assert r["error"] and not r["answer"], "the reader failed"
        for said in (r["error"], ask.render_ask(r), json.dumps(r)):
            assert key not in said and token not in said and "<redacted>" in said
    logged = (session / "knowledge" / "queries.jsonl").read_text()
    assert logged.count('"verb": "ask"') == 2 and key not in logged and token not in logged and "<redacted>" in logged
