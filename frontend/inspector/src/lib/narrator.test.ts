// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { questionFor, type Records } from "./explain";
import { asked, blocks, chipper, current, explainHead } from "./narrator";
import type { NarratorEntry } from "./types";

describe("blocks", () => {
  it("splits paragraphs and bullet lists and drops heading marks", () => {
    const text = "## **b01** is testing\n\n- commit `09c621a`\n* test 3\n  of 5\n1. next: merge\nTail.";
    expect(blocks(text)).toEqual([
      { kind: "p", text: "**b01** is testing" },
      { kind: "list", items: ["commit `09c621a`", "test 3 of 5", "next: merge"] },
      { kind: "p", text: "Tail." },
    ]);
  });
  it("keeps emphasis and code marks as written, so paths, globs, powers and arguments stay whole", () => {
    const lines = [
      "**Memory** leads: see vllm/engine/__init__.py, src/**/tests and 2**10 for `max_num_seqs`",
      "Tests under src/**/tests pass; **memory** leads",
      "passes `**kwargs` on, **not** `*args`",
      "src/**/a and lib/**/b",
    ];
    expect(lines.map((line) => blocks(line))).toEqual(lines.map((text) => [{ kind: "p", text }]));
  });
  it("keeps HTML as text", () => {
    expect(blocks("<img src=x onerror=alert(1)>")).toEqual([{ kind: "p", text: "<img src=x onerror=alert(1)>" }]);
  });
});

describe("chipper", () => {
  const split = chipper(["b01", "integration", "b1"]);
  it("marks whole-word branch names, case-insensitively", () => {
    expect(split("Integration merged b01; B01 stopped.")).toEqual([
      { text: "Integration", branch: "integration" },
      { text: " merged " },
      { text: "b01", branch: "b01" },
      { text: "; " },
      { text: "B01", branch: "b01" },
      { text: " stopped." },
    ]);
  });
  it("ignores names inside other words and names shorter than three characters", () => {
    expect(split("b01x b1 integration-test")).toEqual([{ text: "b01x b1 integration-test" }]);
  });
  it("passes text through without branches", () => {
    expect(chipper([])("anything")).toEqual([{ text: "anything" }]);
  });
});

describe("current", () => {
  const e = (id: string, kind: NarratorEntry["kind"]) => ({ id, kind }) as NarratorEntry;
  it("takes the newest narration and the latest answers", () => {
    const got = current([e("1", "narration"), e("2", "answer"), e("3", "narration"), e("4", "answer")]);
    expect(got.narration?.id).toBe("3");
    expect(got.answers.map((a) => a.id)).toEqual(["2", "4"]);
    expect(current([]).narration).toBeNull();
  });
});

describe("asked", () => {
  const rec: Records = { view: null, streams: { decision: [] } };
  const answer = (extra: Partial<NarratorEntry>) =>
    ({ id: "1", kind: "answer", question: "", item: null, label: "", ...extra }) as NarratorEntry;
  const ref = { kind: "branch", id: "b01" } as const;
  const fixed = questionFor(ref, rec);

  it("shows a typed question without a header", () => {
    expect(asked(answer({ question: "why?" }), rec)).toEqual({ head: null, question: "why?" });
    expect(asked(answer({}), rec)).toEqual({ head: null, question: null });
  });
  it("heads an explanation with the item and drops its fixed question", () => {
    expect(asked(answer({ question: fixed, item: ref, label: "branch b01" }), rec)).toEqual({
      head: "Explain: branch b01",
      question: null,
    });
  });
  it("keeps a follow-up's question and falls back to the local label", () => {
    expect(asked(answer({ question: "and now?", item: ref }), rec)).toEqual({
      head: explainHead("branch b01"),
      question: "and now?",
    });
  });
});
