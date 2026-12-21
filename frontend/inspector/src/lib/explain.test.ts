// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { labelFor, questionFor, refFor, type Records } from "./explain";
import type { Decision } from "./types";

const decision = (reason: string, branch = "b01", at = 10): Decision => ({
  _t: at,
  at,
  kind: "stop",
  reason,
  branch,
  detail: {},
});
const decisions = [decision("held", "b01"), decision("crashed out", "b02"), decision("crashed out", "b02", 20)];
const rec: Records = { view: null, streams: { decision: decisions } };

describe("refFor", () => {
  it("names a test, branch and commit by id and a judge call by its number", () => {
    expect(refFor({ kind: "test", id: "r1" }, [])).toEqual({ kind: "test", id: "r1" });
    expect(refFor({ kind: "branch", id: "b01" }, [])).toEqual({ kind: "branch", id: "b01" });
    expect(refFor({ kind: "commit", id: "c1" }, [])).toEqual({ kind: "commit", id: "c1" });
    expect(refFor({ kind: "judge", id: 3 }, [])).toEqual({ kind: "judge_call", id: "3" });
  });
  it("names a decision by its place in the stream, found by value, and nothing it cannot find", () => {
    expect(refFor({ kind: "decision", item: { ...decisions[2] } }, decisions)).toEqual({ kind: "decision", id: "2" });
    expect(refFor({ kind: "decision", item: decision("gone") }, decisions)).toBeNull();
  });
  it("has nothing to explain for a writer or a raw record", () => {
    expect(refFor({ kind: "writer", id: "gate" }, decisions)).toBeNull();
    expect(refFor({ kind: "raw", title: "Claim", data: {} }, decisions)).toBeNull();
  });
});

describe("labelFor and questionFor", () => {
  it("label each kind in the run's words, a decision by its kind and reason", () => {
    expect(labelFor({ kind: "test", id: "0123456789abcdef" }, rec)).toBe("test 0123456789ab");
    expect(labelFor({ kind: "decision", id: "1" }, rec)).toBe("stop: crashed out");
    expect(labelFor({ kind: "decision", id: "9" }, rec)).toBe("decision 9");
    expect(labelFor({ kind: "judge_call", id: "0" }, rec)).toBe("judge call 0");
  });
  it("ask the same question each time about the same item", () => {
    const ref = { kind: "branch", id: "b02" } as const;
    expect(questionFor(ref, rec)).toBe(questionFor(ref, rec));
    expect(questionFor(ref, rec)).toMatch(/^Explain branch b02: /);
  });
  it("end a decision's label with a full stop, so a reason ending in a credential's name does not read as one", () => {
    const own: Records = { view: null, streams: { decision: [decision("judge: regressed time to first token")] } };
    expect(questionFor({ kind: "decision", id: "0" }, own)).toBe(
      "Explain the scheduler's decision stop: judge: regressed time to first token. What did it decide, and why?",
    );
  });
});
