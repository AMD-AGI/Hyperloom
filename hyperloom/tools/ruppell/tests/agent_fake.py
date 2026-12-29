# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A stand-in for the Anthropic client, for the viewer agent's tests (test_view_agent_offline.py and
tests/viewers/view_agent_fake.py). It answers `client.messages.stream(**kw)` with scripted messages,
through the same stream interface the SDK's helper has: iterating gives `content_block_start` and `text`
events, `get_final_message()` the message. Each call's keyword arguments are kept in `calls`.

A script item is a message (`message(...)`), a `Stream` (for one that fails), or a function of the
call's keyword arguments that returns either.
"""

import json
from types import SimpleNamespace as NS


def text(t):
    return NS(type="text", text=t)


def thinking():
    return NS(type="thinking", thinking="", signature="sig")


def tool(tid, name, inp):
    return NS(type="tool_use", id=tid, name=name, input=inp)


def message(content, stop="end_turn", usage=(1200, 80, 1000, 150)):
    i, o, r, w = usage
    return NS(
        content=list(content),
        stop_reason=stop,
        usage=NS(input_tokens=i, output_tokens=o, cache_read_input_tokens=r, cache_creation_input_tokens=w),
    )


class Stream:
    def __init__(self, msg=None, fail=None, chunk=12):
        self.msg, self.fail, self.chunk = msg, fail, chunk

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        if self.fail is not None:
            raise self.fail
        for b in self.msg.content:
            if b.type == "tool_use":
                yield NS(type="content_block_start", content_block=NS(type="tool_use", id=b.id, name=b.name))
            else:
                yield NS(type="content_block_start", content_block=NS(type=b.type))
            if b.type == "text":
                for k in range(0, len(b.text), self.chunk):
                    yield NS(type="text", text=b.text[k : k + self.chunk])

    def get_final_message(self):
        return self.msg


class FakeClient:
    def __init__(self, script=None, forever=None):
        """`forever`: a responder for every call once the script is used up."""
        self.script = list(script or [])
        self.forever = forever
        self.calls = []
        self.messages = self

    def stream(self, **kw):
        self.calls.append(kw)
        if not self.script and self.forever is None:
            raise AssertionError("the fake client ran out of script")
        item = self.script.pop(0) if self.script else self.forever
        if callable(item) and not isinstance(item, Stream):
            item = item(kw)
        return item if isinstance(item, Stream) else Stream(item)


def results(kw):
    """The tool results in a request's last message: {tool_use_id: (content, is_error)}."""
    out = {}
    for b in kw["messages"][-1]["content"]:
        if isinstance(b, dict) and b.get("type") == "tool_result":
            out[b["tool_use_id"]] = (b["content"], bool(b.get("is_error")))
    return out


def all_results(kw):
    """Every tool result in a request's turns."""
    out = {}
    for m in kw["messages"]:
        if m.get("role") == "user" and isinstance(m["content"], list):
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    out[b["tool_use_id"]] = (b["content"], bool(b.get("is_error")))
    return out


def reader(kw):
    """A responder for the browser check: the question gets a look at the slowest steps and a picture; then
    two markers proposed, on the slowest step and at the start of the next slowest; then an answer that links
    the slowest step, its range and both markers, with a table."""
    res = results(kw)
    if not res:
        return message(
            [
                thinking(),
                text("I'll look at the slowest steps and at your view. "),
                tool("tu_steps", "steps", {"sort": "duration", "limit": 3}),
                tool("tu_shot", "screenshot", {}),
            ],
            "tool_use",
        )
    if "tu_steps" in res:
        rows = json.loads(res["tu_steps"][0])["rows"]
        s, s2 = rows[0], rows[1]
        return message(
            [
                tool(
                    "tu_mk1",
                    "add_marker",
                    {
                        "kind": "range",
                        "t0": s["start"],
                        "t1": s["start"] + s["period_ns"],
                        "label": f"step {s['step']}: the slowest",
                        "note": "The slowest step of the run.",
                    },
                ),
                tool("tu_mk2", "add_marker", {"t0": s2["start"], "label": f"step {s2['step']} starts"}),
            ],
            "tool_use",
        )
    if "tu_mk1" in res:
        prior = all_results(kw)
        rows = json.loads(prior["tu_steps"][0])["rows"]
        shot, bad = prior.get("tu_shot", (None, True))
        seen = "I got the picture of your view" if not bad and isinstance(shot, list) else "The picture did not come"
        pids = [json.loads(res[k][0])["proposed"] for k in ("tu_mk1", "tu_mk2") if k in res and not res[k][1]]
        return _answer(rows, seen, pids)
    return message([text("Done.")])


def _answer(rows, seen, pids=()):
    s = rows[0]
    table = "| step | kind | period |\n| --- | --- | --- |\n" + "".join(
        f"| {r['step']} | {r.get('kind') or ''} | {r['period_ns'] / 1e6:.2f} ms |\n" for r in rows
    )
    marks = " and ".join(f"[marker {p}](ruppell:marker/{p})" for p in pids)
    body = (
        f"**Step {s['step']}** is the slowest: [step {s['step']}](ruppell:step/{s['step']}) took "
        f"{s['period_ns'] / 1e6:.2f} ms. {seen}.\n\n"
        f"Its span is [this range](ruppell:range/{s['start']}-{s['start'] + s['period_ns']}).\n\n{table}\n"
        f"- the median and p90 are in `steps`\n- links move your view\n\n"
        + (f"I marked them: {marks}." if pids else "")
    )
    return message([text(body)])
