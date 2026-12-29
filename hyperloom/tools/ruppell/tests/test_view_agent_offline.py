# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The viewer's agent, offline (ruppell/view/agent.py), against a stand-in client (tests/agent_fake.py).

    PYTHONPATH=python python3 tests/test_view_agent_offline.py

On the viewer's synthetic run (ruppell/view/synth.py):
- a question with a tool round: the events in order; the request (model, adaptive thinking, every tool's
  input streamed, the cache breakpoints after the run's facts and on the newest turn only); the conversation
  append-only, the stored turns without breakpoints; the tool's result; the usage summed;
- refused before any tool runs: an input that does not fit its schema, an unknown tool, a refusal, a tool call
  cut at the output limit; tool input the SDK could not parse, asked again;
- a picture: asked of the page and sent back, not sent in time, not a PNG;
- every tool on the run, its result capped; the run database read-only (one SELECT, no file access);
- a busy conversation; the page going away mid-answer, and the next question;
- the HTTP routes: status, a streamed answer, the picture's route, a write from another origin refused, the
  viewer without --agent; the page's panel and module.
"""

import json
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from agent_fake import FakeClient, Stream, message, results, text, thinking, tool
from ruppell.view import agent as vagent, index as vindex, synth
from ruppell.view.agent import TOOLS, Agent, AgentError, check_input

PASS = FAIL = 0
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def check(ok, what):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ok   {what}")
    else:
        FAIL += 1
        print(f"  FAIL {what}")


class Events(list):
    def __call__(self, ev, data):
        self.append((ev, data))

    def names(self):
        return [e for e, _ in self]

    def of(self, ev):
        return [d for e, d in self if e == ev]


def markers_in(messages):
    return sum(
        1
        for m in messages
        for b in (m["content"] if isinstance(m["content"], list) else [])
        if isinstance(b, dict) and "cache_control" in b
    )


def conversation(run):
    print("a question with a tool round")
    c = FakeClient(
        [
            message(
                [thinking(), text("Let me look at the steps. "), tool("t1", "steps", {"sort": "duration", "limit": 3})],
                "tool_use",
            ),
            message([text("Step 7 is the slowest: [step 7](ruppell:step/7).")]),
        ]
    )
    ag = Agent(run, c)
    ev = Events()
    ag.ask({"question": "Which step is slowest?", "context": {"view": {"t0": 0, "t1": 5_000_000}, "step": 7}}, ev)
    names = ev.names()
    check(
        names[0] == "start"
        and names[-1] == "done"
        and "thinking" in names
        and names.index("tool") < names.index("tool_done") < len(names) - 1
        and "error" not in names,
        f"events in order: {' '.join(dict.fromkeys(names))}",
    )
    check(
        "".join(d["text"] for d in ev.of("text")).endswith("[step 7](ruppell:step/7)."),
        "the answer's text streams through",
    )
    k1, k2 = c.calls
    check(
        k1["model"] == "claude-opus-5-5"
        and k1["thinking"] == {"type": "adaptive"}
        and k1["max_tokens"] > 0
        and "temperature" not in k1
        and all(t.get("eager_input_streaming") for t in k1["tools"]),
        "the request: claude-opus-5-5, adaptive thinking, every tool's input streamed, no sampling parameters",
    )
    check(
        "cache_control" in k1["system"][-1]
        and '"origin_ns"' in k1["system"][-1]["text"]
        and "cache_control" not in k1["system"][0],
        "the run's facts after the instructions, with the first cache breakpoint",
    )
    q = k1["messages"][-1]["content"][-1]
    check(
        "cache_control" in q
        and "<attached>" in q["text"]
        and '"step":7' in q["text"]
        and q["text"].endswith("Which step is slowest?"),
        "the question carries what is attached, and the second breakpoint",
    )
    conv = ag.convs[ev.of("start")[0]["conversation"]]
    check(markers_in(conv.messages) == 0, "the stored conversation has no breakpoints")
    check(
        markers_in(k1["messages"]) == 1 and markers_in(k2["messages"]) == 1,
        "each request has one breakpoint in its turns",
    )
    check(
        k2["messages"][0] is conv.messages[0]
        and k2["messages"][1] is conv.messages[1]
        and k2["messages"][1]["content"] is conv.messages[1]["content"],
        "append-only: the second request starts with the first's turns, as they were",
    )
    res = results(k2)["t1"]
    rows = json.loads(res[0])["rows"]
    periods = [r["period_ns"] for r in rows]
    check(
        not res[1] and len(rows) == 3 and periods == sorted(periods, reverse=True),
        "the steps tool ran: the 3 longest steps",
    )
    check(
        len(conv.messages) == 4 and conv.messages[-1]["role"] == "assistant",
        "the conversation: question, tool call, results, answer",
    )
    check(conv.usage["input"] == 2400 and conv.usage["cache_read"] == 2000, "usage summed over the requests")
    done = ev.of("done")[0]
    check(done["rounds"] == 2 and done["usage"]["output"] == 160, "done: rounds and usage")

    print("a second question in the same conversation")
    c.script = [message([text("Yes.")])]
    ev2 = Events()
    ag.ask({"conversation": conv.id, "question": "And the next one?", "context": {}}, ev2)
    k3 = c.calls[-1]
    check(
        len(k3["messages"]) == 5
        and all(k3["messages"][i] is conv.messages[i] for i in range(4))
        and markers_in(k3["messages"]) == 1,
        "the follow-up appends to the same turns",
    )
    return ag


def refusals(run):
    print("refused before any tool runs")
    c = FakeClient(
        [
            message([tool("b1", "steps", {"limit": "3"}), tool("b2", "drop_table", {})], "tool_use"),
            message([text("ok")]),
        ]
    )
    ag = Agent(run, c)
    ev = Events()
    ag.ask({"question": "q"}, ev)
    r = results(c.calls[1])
    check(
        r["b1"][1] and "INVALID_INPUT" in r["b1"][0] and "limit" in r["b1"][0],
        "an input that does not fit: an error result, nothing ran",
    )
    check(r["b2"][1] and "no tool" in r["b2"][0], "an unknown tool: an error result")
    check([d["ok"] for d in ev.of("tool_done")] == [False, False], "both shown as failed")

    c = FakeClient([message([text("I can't help with that."), tool("r1", "sql", {"query": "SELECT 1"})], "refusal")])
    ag = Agent(run, c)
    ev = Events()
    ag.ask({"question": "q"}, ev)
    conv = list(ag.convs.values())[0]
    check(
        ev.of("error") and "declined" in ev.of("error")[0]["message"] and not ev.of("tool"),
        "a refusal: said so, its tool call not run",
    )
    check(
        conv.messages[-1]["role"] == "user" and conv.messages[-1]["content"][0]["tool_use_id"] == "r1",
        "and answered, so the conversation stays well formed",
    )

    c = FakeClient([message([tool("m1", "steps", {"sort": "dura"})], "max_tokens"), message([text("smaller")])])
    ag = Agent(run, c)
    ev = Events()
    ag.ask({"question": "q"}, ev)
    r = results(c.calls[1])
    check(
        r["m1"][1] and "output limit" in r["m1"][0] and not ev.of("tool"),
        "a tool call cut at the output limit is not run",
    )
    check(ev.names()[-1] == "done", "and the answer goes on")

    c = FakeClient([Stream(fail=ValueError("Unable to parse tool input")), message([text("again")])])
    ag = Agent(run, c)
    ev = Events()
    ag.ask({"question": "q"}, ev)
    check(
        len(c.calls) == 2 and ev.names()[-1] == "done" and not ev.of("error"),
        "tool input the SDK could not parse: asked again",
    )
    c = FakeClient([Stream(fail=ValueError("x"))] * 3)
    ag = Agent(run, c)
    ev = Events()
    ag.ask({"question": "q"}, ev)
    check(len(c.calls) == 3 and ev.of("error"), "three times: given up, and said")

    for bad, what in [
        ({"question": ""}, "an empty question"),
        ({"question": "x" * 9000}, "a question too long"),
        ({"question": "q", "context": "x"}, "context not an object"),
        ({"question": "q", "screenshot": "y" * 6_000_000}, "a picture too large"),
    ]:
        try:
            Agent(run, FakeClient()).begin(bad)
            check(False, f"refused: {what}")
        except AgentError as e:
            check(e.status == 400, f"refused: {what} ({e})")


def pictures(run):
    print("pictures of the timeline")
    c = FakeClient([message([tool("s1", "screenshot", {"t0": 0, "t1": 1000})], "tool_use"), message([text("seen")])])
    ag = Agent(run, c)
    ev = Events()

    def emit(e, d):
        ev(e, d)
        if e == "screenshot":
            threading.Thread(target=ag.put_screenshot, args=(d["id"], PNG, "the range, as drawn")).start()

    ag.ask({"question": "look"}, emit)
    shot = ev.of("screenshot")
    r = results(c.calls[1])["s1"]
    check(shot and shot[0]["t0"] == 0 and shot[0]["t1"] == 1000, "the page is asked, with the range")
    check(
        not r[1]
        and r[0][0]["type"] == "image"
        and r[0][0]["source"]["data"] == PNG
        and r[0][1]["text"] == "the range, as drawn",
        "its picture comes back to the model as an image, with the page's note",
    )

    wait = vagent.SHOT_WAIT_S
    vagent.SHOT_WAIT_S = 0.2
    try:
        c = FakeClient([message([tool("s2", "screenshot", {})], "tool_use"), message([text("no picture")])])
        ag = Agent(run, c)
        ag.ask({"question": "look"}, Events())
        r = results(c.calls[1])["s2"]
        check(r[1] and "did not send" in r[0], "no picture in time: an error result")
    finally:
        vagent.SHOT_WAIT_S = wait
    ag = Agent(run, FakeClient())
    try:
        ag.put_screenshot("nope", PNG)
        check(False, "an unknown picture id refused")
    except AgentError as e:
        check(e.status == 404, "an unknown picture id refused")
    slot = {"ev": threading.Event(), "png": None, "note": None}
    ag._shots["x"] = slot
    for bad, what in [("aGVsbG8gd29ybGQgdGhpcyBpcyBub3Q=", "not a PNG"), ("***", "not base64")]:
        try:
            ag.put_screenshot("x", bad)
            check(False, f"refused: {what}")
        except AgentError:
            check(not slot["ev"].is_set(), f"refused: {what}")
    ag.put_screenshot("x", None, "the page could not draw")
    check(
        slot["ev"].is_set() and slot["png"] is None and slot["note"] == "the page could not draw",
        "the page's reason when it cannot draw",
    )


def tools(run):
    print("every tool on the run")
    ag = Agent(run, FakeClient())
    proc = next(iter(run.procs))
    track = next(i for i, t in enumerate(run.procs[proc].meta["tracks"]) if t["kind"] == "gpu")
    step = run.index["steps"][len(run.index["steps"]) // 2]
    calls = {
        "run_facts": {},
        "steps": {"kind": step.get("kind") or "decode", "sort": "busy", "limit": 5},
        "analysis": {"group": "category", "first_step": step["step"], "last_step": step["step"] + 2},
        "stats": {"t0": step["start"], "t1": step["start"] + step["period_ns"], "top": 3},
        "events": {
            "proc": proc,
            "track": track,
            "t0": step["start"],
            "t1": step["start"] + step["period_ns"],
            "sort": "dur",
            "limit": 5,
        },
        "kernel": {"proc": proc, "i": 0, "peers": True},
        "rank_step": {"step": step["step"]},
        "findings": {},
        "markers": {},
    }
    for name, inp in calls.items():
        ev = Events()
        r = ag.run_tool(tool("x", name, inp), ev)
        body = r["content"]
        ok = not r.get("is_error") and isinstance(body, str) and len(body) <= vagent.RESULT_CHARS + 100
        check(ok and ev.of("tool_done")[0]["ok"], f"{name}: {ev.of('tool_done')[0]['summary']} ({len(body)} chars)")
    fs = run.index.get("findings") or []
    if fs:
        r = ag.run_tool(tool("x", "findings", {"id": fs[0]["id"], "limit": 2}), Events())
        f = json.loads(r["content"])
        check(not r.get("is_error") and len(f["occurrences"]) <= 2, f"findings {fs[0]['id']}: its occurrences, capped")
    # birdeye's tables by name: one call for the time by module, weighted by step kind
    ev = Events()
    r = ag.run_tool(tool("x", "stats", {"sheets": ["module_by_step_kind", "op_by_step_kind"], "top": 4}), ev)
    got = json.loads(r["content"])
    check(
        not r.get("is_error")
        and sorted(got.get("sheets") or {}) == ["module_by_step_kind", "op_by_step_kind"]
        and all(len(s["rows"]) <= 4 and s["columns"][0] == "step kind" for s in got["sheets"].values())
        and "module_by_step_kind" in ev.of("tool_done")[0]["summary"],
        f"stats with sheets: only the tables asked for ({ {k: s['n'] for k, s in (got.get('sheets') or {}).items()} })",
    )
    r = ag.run_tool(tool("x", "stats", {"sheets": ["module_by_step", "step_periods"]}), Events())
    said = json.loads(r["content"]).get("error", "")
    check(
        "module_by_step: no such table" in said and "step_periods: " in said and "module_by_step_kind" in said,
        f"a table the selection has not: which, why, and the names there are ({said[:110]})",
    )
    r = ag.run_tool(tool("x", "compare", {}), Events())
    check(r.get("is_error") and "--compare" in r["content"], "compare without a second run: says how to start one")
    r = ag.run_tool(tool("x", "events", {"proc": "nope", "track": 0, "t0": 0, "t1": 1}), Events())
    check(r.get("is_error") and "no process" in r["content"], "a process the run has not: refused")
    r = ag.run_tool(tool("x", "analysis", {"group": "category", "t0": 5, "t1": 1}), Events())
    check(r.get("is_error") and "t0 < t1" in r["content"], "a backwards range: refused")
    big = vagent.RESULT_CHARS
    vagent.RESULT_CHARS = 300
    try:
        r = ag.run_tool(tool("x", "steps", {"limit": 100}), Events())
        check(len(r["content"]) < 400 and "[cut:" in r["content"], "a long result is cut, and says so")
    finally:
        vagent.RESULT_CHARS = big
    check(
        check_input(TOOLS[1]["input_schema"], {"sort": "duration", "limit": 101}) == "input.limit: at most 100"
        and check_input(TOOLS[1]["input_schema"], {"x": 1}).startswith("input: unknown")
        and check_input(TOOLS[4]["input_schema"], {"proc": "a", "track": 1, "t0": 1}) == "input.t1: required",
        "the schema check: ranges, unknown fields, required fields",
    )

    print("the run database, read-only")
    try:
        import duckdb  # noqa: F401
    except ImportError:
        print("  skip the sql checks: no duckdb here (pip install -e '.[analysis]')")
        return
    r = ag.run_tool(tool("x", "sql", {"query": "SELECT count(*) AS n FROM kernels"}), Events())
    out = json.loads(r["content"]) if not r.get("is_error") else {}
    check(out.get("columns") == ["n"] and out["rows"][0][0] > 0, f"one SELECT over the views ({r['content'][:80]})")
    r = ag.run_tool(tool("x", "sql", {"query": "SELECT * FROM range(1000)"}), Events())
    out = json.loads(r["content"])
    check(
        len(out["rows"]) == vagent.SQL_ROWS and out.get("more_rows"),
        f"at most {vagent.SQL_ROWS} rows, and says there are more",
    )
    for q, what in [
        ("SELECT 1; SELECT 2", "two statements"),
        ("COPY (SELECT 1) TO '/tmp/rp_agent_x.csv'", "COPY"),
        ("ATTACH '/tmp/rp_agent_x.duckdb' AS x", "ATTACH"),
        ("CREATE TABLE t AS SELECT 1", "CREATE"),
        ("SELECT * FROM read_csv('/etc/hostname')", "reading a file"),
        ("SELECT 1 -- ;\n; DROP TABLE kernels", "a statement hidden after a comment"),
    ]:
        r = ag.run_tool(tool("x", "sql", {"query": q}), Events())
        check(r.get("is_error"), f"refused: {what} ({r['content'][:70]})")
    check(
        not os.path.exists("/tmp/rp_agent_x.csv") and not os.path.exists("/tmp/rp_agent_x.duckdb"),
        "and nothing was written",
    )


def leaving(run):
    print("a busy conversation, and the page going away")
    ag = Agent(run, FakeClient([message([text("a long answer " * 20)])]))
    conv = ag.conversation(None)
    conv.busy = True
    try:
        ag.begin({"conversation": conv.id, "question": "q"})
        check(False, "a busy conversation refuses a second question")
    except AgentError as e:
        check(e.status == 409, "a busy conversation refuses a second question (409)")
    conv.busy = False

    def gone(ev, d):
        if ev == "text":
            raise BrokenPipeError

    c = FakeClient([message([text("a long answer that nobody reads")])])
    ag = Agent(run, c)
    ag.ask({"question": "first"}, gone)
    conv = list(ag.convs.values())[0]
    check(
        not conv.busy and [m["role"] for m in conv.messages] == ["user"],
        "the page went away: the answer stops, nothing half-kept",
    )
    c.script = [message([text("ok")])]
    ag.ask({"conversation": conv.id, "question": "second"}, Events())
    q = c.calls[-1]["messages"][0]["content"]
    check(
        len(c.calls[-1]["messages"]) == 1 and q[0]["text"].endswith("first") and q[-1]["text"].endswith("second"),
        "the next question joins the unanswered one",
    )

    c = FakeClient([message([tool("g1", "steps", {})], "tool_use")])
    ag = Agent(run, c)
    seen = []

    def gone_at_tools(ev, d):
        seen.append(ev)
        if ev == "tool":
            raise BrokenPipeError

    ag.ask({"question": "q"}, gone_at_tools)
    conv = list(ag.convs.values())[0]
    check(
        [m["role"] for m in conv.messages] == ["user", "assistant", "user"] and len(c.calls) == 1,
        "gone during the tools: their results kept, no further request",
    )


def agent_markers(run):
    print("the agent's markers")
    proc = next(iter(run.procs))
    st = run.index["steps"][5]
    a, b = st["start"], st["start"] + st["period_ns"]
    c = FakeClient(
        [
            message(
                [
                    tool(
                        "k1",
                        "add_marker",
                        {"kind": "range", "t0": a, "t1": b, "label": "a slow step", "note": "why", "proc": proc},
                    ),
                    tool("k2", "add_marker", {"t0": a, "label": ""}),
                    tool("k3", "add_marker", {"t0": a, "label": "x", "proc": "nope"}),
                ],
                "tool_use",
            ),
            message([text("Marked: [a slow step](ruppell:marker/a1)")]),
        ]
    )
    ag = Agent(run, c)
    ev = Events()
    ag.ask({"question": "mark the slow step"}, ev)
    conv = list(ag.convs.values())[0]
    mk = ev.of("marker")
    pid = mk[0]["marker"]["id"] if mk else None
    check(
        len(mk) == 1
        and mk[0]["action"] == "proposed"
        and mk[0]["marker"]["state"] == "proposed"
        and mk[0]["marker"]["author"] == "agent"
        and mk[0]["marker"]["t0"] == a
        and mk[0]["marker"]["proc"] == proc,
        f"a proposal reaches the page ({pid})",
    )
    r = results(c.calls[1])
    check(
        not r["k1"][1] and json.loads(r["k1"][0])["proposed"] == pid and f"ruppell:marker/{pid}" in r["k1"][0],
        "the agent gets its id, and the link to write",
    )
    check(
        r["k2"][1] and "label" in r["k2"][0] and r["k3"][1] and "no process" in r["k3"][0],
        "a proposal without a label, or on a process the run has not: refused",
    )
    check(
        pid in conv.proposed and not any(m.get("author") == "agent" for m in run.markers.list()["markers"]),
        "a proposal is not in the run's markers",
    )

    kept = ag.keep(conv.id, pid)["marker"]
    check(
        kept["author"] == "agent"
        and kept["by"] == run.markers.who
        and kept["links"] == {"answer": conv.id}
        and kept["label"] == "a slow step"
        and kept["proc"] == proc
        and not conv.proposed,
        f"kept: marker {kept['id']} in the run, the agent's, for whoever asked, linked to the conversation",
    )
    try:
        ag.keep(conv.id, pid)
        check(False, "keeping it again is refused")
    except AgentError as e:
        check(e.status == 404, "keeping it again is refused (404)")
    user = run.markers.add({"t0": a, "label": "someone's"}, author="user", user="alice")["marker"]

    c.script = [
        message(
            [
                tool("k4", "update_marker", {"id": str(kept["id"]), "label": "the slow step"}),
                tool("k5", "update_marker", {"id": str(user["id"]), "label": "mine now"}),
                tool("k6", "remove_marker", {"id": str(user["id"])}),
                tool("k7", "markers", {}),
            ],
            "tool_use",
        ),
        message([text("ok")]),
    ]
    ev = Events()
    ag.ask({"conversation": conv.id, "question": "rename it"}, ev)
    q = c.calls[2]["messages"][-1]["content"]
    check(
        len(q) == 2
        and "<since your last answer>" in q[0]["text"]
        and f"kept your marker {pid}" in q[0]["text"]
        and q[1]["text"].endswith("rename it")
        and not conv.notes,
        "the next question says what the person did with the proposals, before the question",
    )
    r = results(c.calls[3])
    now = {m["id"]: m for m in run.markers.list()["markers"]}
    check(
        not r["k4"][1]
        and now[kept["id"]]["label"] == "the slow step"
        and any(d["action"] == "kept_updated" for d in ev.of("marker")),
        "it can change a marker kept from its own proposal",
    )
    check(
        r["k5"][1] and "not yours" in r["k5"][0] and r["k6"][1] and now[user["id"]]["label"] == "someone's",
        "but not someone else's: alice's marker is refused, unchanged and not removed",
    )
    listed = json.loads(r["k7"][0])
    check(
        {m["id"] for m in listed["markers"]} >= {kept["id"], user["id"]} and listed["your_proposals"] == [],
        "the markers tool lists the run's markers and its open proposals",
    )

    nxt = f"a{ag._pid + 1}"
    c.script = [
        message(
            [
                tool("k8", "add_marker", {"t0": a, "label": "second"}),
                tool("k9", "add_marker", {"t0": b, "label": "third"}),
            ],
            "tool_use",
        ),
        message(
            [
                tool("k10", "remove_marker", {"id": f"a{ag._pid + 2}"}),
                tool("k11", "update_marker", {"id": nxt, "note": "a note added"}),
            ],
            "tool_use",
        ),
        message([text("ok")]),
    ]
    ev = Events()
    ag.ask({"conversation": conv.id, "question": "two more"}, ev)
    acts = [(d["action"], d.get("id") or d["marker"]["id"]) for d in ev.of("marker")]
    check(
        acts == [("proposed", nxt), ("proposed", f"a{ag._pid}"), ("removed", f"a{ag._pid}"), ("updated", nxt)]
        and conv.proposed[nxt]["note"] == "a note added",
        f"it can withdraw and change its own proposals: {acts}",
    )
    ag.dismiss(conv.id, nxt)
    check(
        not conv.proposed and conv.notes and "dismissed" in conv.notes[0],
        "dismissed: gone, and noted for the next question",
    )
    c.script = [message([tool("k12", "remove_marker", {"id": str(kept["id"])})], "tool_use"), message([text("ok")])]
    ev = Events()
    ag.ask({"conversation": conv.id, "question": "remove yours"}, ev)
    check(
        kept["id"] not in {m["id"] for m in run.markers.list()["markers"]}
        and ev.of("marker")[0]["action"] == "kept_removed",
        "it can remove a marker kept from its own proposal",
    )
    other = Agent(run, FakeClient())
    oc = other.conversation(None)
    r = other.run_tool(tool("x", "update_marker", {"id": str(user["id"]), "label": "y"}), Events(), oc)
    check(r.get("is_error"), "another conversation cannot touch them")
    run.markers.remove(user["id"])
    return ag


def call(base, method, path, body=None, headers=None):
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode() if body is not None else None, method=method, headers=h
    )
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.headers.get("Content-Type"), r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type"), e.read().decode()


def served(run):
    print("the HTTP routes")
    from http.server import ThreadingHTTPServer

    from ruppell.view.server import Handler

    Handler.run = run
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        Handler.agent = None
        s, _, b = call(base, "GET", "/api/agent")
        check(
            s == 200 and json.loads(b)["enabled"] is False and "--agent" in json.loads(b)["reason"],
            "without --agent: off, and how to turn it on",
        )
        s, _, b = call(base, "POST", "/api/agent", {"question": "q"})
        check(s == 404, "and a question is refused")

        def answer(kw):
            # the second request carries the steps tool's result
            return (
                message([text("Step 3 [link](ruppell:step/3)")])
                if "h1" in results(kw)
                else message([text("no result")])
            )

        c = FakeClient([message([tool("h1", "steps", {"limit": 2})], "tool_use"), answer])
        Handler.agent = ag = Agent(run, c)
        s, _, b = call(base, "GET", "/api/agent")
        st = json.loads(b)
        check(
            s == 200 and st["enabled"] and st["model"] == "claude-opus-5-5" and "Anthropic" in st["backend"],
            "with --agent: on, its model and backend",
        )
        s, ctype, b = call(base, "POST", "/api/agent", {"question": "Which?", "context": {"view": {"t0": 0, "t1": 10}}})
        evs = [(blk.split("\n")[0][7:], json.loads(blk.split("\n")[1][6:])) for blk in b.strip().split("\n\n")]
        names = [e for e, _ in evs]
        check(
            s == 200
            and ctype == "text/event-stream"
            and names[0] == "start"
            and names[-1] == "done"
            and "tool_done" in names,
            f"a question streams its answer as events ({len(evs)})",
        )
        check(
            "".join(d.get("text", "") for e, d in evs if e == "text") == "Step 3 [link](ruppell:step/3)",
            "the text arrives whole",
        )
        s, _, b = call(base, "POST", "/api/agent", {"question": "q"}, {"Origin": "http://elsewhere.example"})
        check(s == 403, "a question from another origin: 403")
        s, _, b = call(base, "POST", "/api/agent", {"question": ""})
        check(s == 400 and "question" in json.loads(b)["error"], "an empty question: 400, before any stream")
        conv = json.loads(evs[0][1] and json.dumps(evs[0][1]))["conversation"]
        ag.convs[conv].busy = True
        s, _, b = call(base, "POST", "/api/agent", {"conversation": conv, "question": "again"})
        check(s == 409, "a question to a busy conversation: 409")
        ag.convs[conv].busy = False
        s, _, b = call(base, "POST", "/api/agent/screenshot", {"id": "nope", "png": PNG})
        check(s == 404, "a picture nobody asked for: 404")
        pc = ag.conversation(None)
        st = run.index["steps"][3]
        p1 = json.loads(
            json.dumps(ag.t_add_marker({"t0": st["start"], "label": "kept over HTTP"}, pc, lambda e, d: None)[0])
        )["proposed"]
        p2 = ag.t_add_marker({"t0": st["start"], "label": "dismissed over HTTP"}, pc, lambda e, d: None)[0]["proposed"]
        s, _, b = call(
            base, "POST", "/api/agent/keep", {"conversation": pc.id, "id": p1}, {"Origin": "http://elsewhere.example"}
        )
        check(s == 403, "keep from another origin: 403")
        s, _, b = call(base, "POST", "/api/agent/keep", {"conversation": pc.id, "id": p1})
        kid = json.loads(b)["marker"]["id"] if s == 200 else None
        check(
            s == 200 and any(m["id"] == kid and m["author"] == "agent" for m in run.markers.list()["markers"]),
            "keep: in the run",
        )
        s, _, b = call(base, "POST", "/api/agent/keep", {"conversation": pc.id, "id": p1})
        check(s == 404, "keep twice: 404")
        s, _, b = call(base, "POST", "/api/agent/dismiss", {"conversation": pc.id, "id": p2})
        check(s == 200 and not pc.proposed, "dismiss")
        run.markers.remove(kid)
        s, _, b = call(base, "POST", "/api/agent/forget", {"conversation": conv})
        check(s == 200 and conv not in ag.convs, "forget drops the conversation")
        with urllib.request.urlopen(base + "/") as f:
            page = f.read().decode()
        with urllib.request.urlopen(base + "/ask.js") as f:
            mod = f.read().decode()
        check(
            'id="ask"' in page and 'id="askbtn"' in page and "export class Ask" in mod and "export function md" in mod,
            "the page has the Ask panel and its module",
        )
    finally:
        srv.shutdown()
        Handler.agent = None


def main():
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, "run")
        synth.make(d, ranks=2, steps=40, layers=2, ops=True, seed=4)
        vindex.build(d, log=lambda *_: None)
        from ruppell.view.server import Run

        run = Run(d)
        conversation(run)
        refusals(run)
        pictures(run)
        tools(run)
        leaving(run)
        agent_markers(run)
        served(run)
        client, why = vagent.make_client()
        try:
            import anthropic  # noqa: F401

            check(True, "make_client: the SDK is here")
        except ImportError:
            check(client is None and "pip install 'anthropic>=2.0'" in why, "without the SDK: how to install it")
    gw = Agent.__new__(Agent)
    gw.client = type("C", (), {"base_url": "https://gateway.example.com/anthropic/"})()
    gw.model = "m"
    st = gw.status()
    check(
        st["sends_to"] == "gateway.example.com" and st["backend"] == "gateway.example.com, with your credentials",
        "behind a gateway, the panel names the gateway's host as where questions go",
    )
    print(f"{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
