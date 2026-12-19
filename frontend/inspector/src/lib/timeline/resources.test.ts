// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { noSamplesNote } from "./resources";

describe("noSamplesNote", () => {
  it("waits only while a live run on this machine is running", () => {
    expect(noSamplesNote({ replay: false, scheduler: "running", ended: false })).toBe("waiting for samples");
  });
  it("says a finished run ended before this Inspector sampled anything", () => {
    expect(noSamplesNote({ replay: false, scheduler: "ended", ended: true })).toMatch(/^the run ended before/);
  });
  it("says the run is elsewhere, finished or not", () => {
    for (const ended of [false, true]) {
      expect(noSamplesNote({ replay: false, scheduler: "unknown: other environment", ended })).toMatch(
        /^the run's scheduler is in another environment/,
      );
    }
  });
  it("says a replay has no host metrics", () => {
    expect(noSamplesNote({ replay: true, scheduler: null, ended: false })).toMatch(/^no host metrics in a replay/);
  });
});
