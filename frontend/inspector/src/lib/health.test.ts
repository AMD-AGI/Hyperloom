// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { branchStatus, branchTone, testTone } from "./health";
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
  silent: false,
  ...over,
});

describe("branch status", () => {
  it("says crashed out over stopped, and silent only while open", () => {
    expect(branchStatus(branch())).toBe("open");
    expect(branchStatus(branch({ silent: true }))).toBe("silent");
    expect(branchStatus(branch({ stopped_at: 5, stop_reason: "no progress" }))).toBe("stopped");
    expect(branchStatus(branch({ stopped_at: 5, crashed_out: true }))).toBe("crashed out");
    expect(branchTone(branch({ crashed_out: true }))).toBe("crashed");
  });
  it("tells a failure of the candidate from one of the measurement", () => {
    expect(testTone("candidate_failed")).not.toBe(testTone("infra_failed"));
    expect(testTone("ok")).toBe("ok");
  });
});
