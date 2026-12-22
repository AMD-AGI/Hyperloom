// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { limitLabel, meanGfx, noSamplesNote, vramLabel } from "./resources";

const card = (gfx_pct: number | null, vram_used_mb: number | null = null, vram_total_mb: number | null = null) => ({
  gfx_pct,
  vram_used_mb,
  vram_total_mb,
});

describe("readings", () => {
  it("takes the mean over the cards that were read, an idle one included", () => {
    expect(meanGfx([card(37), card(null)])).toBe(37);
    expect(meanGfx([card(40), card(0)])).toBe(20);
    expect(meanGfx([card(0)])).toBe(0);
    expect(meanGfx([card(null), card(null)])).toBeNull();
    expect(meanGfx([])).toBeNull();
  });
  it("labels a VRAM figure that was not read with a dash", () => {
    expect(vramLabel(card(5, 0, 196608))).toBe("0/192G");
    expect(vramLabel(card(5, null, 196608))).toBe("–/192G");
    expect(vramLabel(card(5))).toBe("–/–G");
  });
  it("says no limit only when the memory was read", () => {
    expect(limitLabel(2 ** 31, true)).toBe("2.0 GiB");
    expect(limitLabel(null, true)).toBe("no limit");
    expect(limitLabel(null, false)).toBe("–");
    expect(limitLabel(undefined, false)).toBe("–");
  });
});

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
