// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { branchStatus, branchTone, healthLabel, testTone } from "./health";
import type { Branch } from "./types";

const branch = (over: Partial<Branch> = {}): Branch => ({
  branch: "b01",
  origin: "open",
  opened_at: 0,
  stopped_at: null,
  stop_reason: null,
  crashed_out: false,
  probations: 0,
  head_commit: "c0",
  last_output_at: null,
  ...over,
});

describe("branch status", () => {
  it("says crashed out over stopped, and a quiet log does not change the status", () => {
    expect(branchStatus(branch())).toBe("open");
    expect(branchTone(branch({ last_output_at: 0 }))).toBe(branchTone(branch()));
    expect(branchStatus(branch({ stopped_at: 5, stop_reason: "no progress" }))).toBe("stopped");
    expect(branchStatus(branch({ stopped_at: 5, crashed_out: true }))).toBe("crashed out");
    expect(branchTone(branch({ crashed_out: true }))).toBe("crashed");
  });
  it("tells a failure of the candidate from one of the measurement", () => {
    expect(testTone("candidate_failed")).not.toBe(testTone("infra_failed"));
    expect(testTone("ok")).toBe("ok");
  });
  it("says a test without a result is in flight, and unfinished once the run ended", () => {
    expect([healthLabel("in_flight"), healthLabel("unfinished"), healthLabel("ok")]).toEqual([
      "in flight",
      "unfinished: run ended",
      "ok",
    ]);
  });
});
