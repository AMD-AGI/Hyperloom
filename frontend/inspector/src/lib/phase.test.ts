// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { phaseColor } from "./phase";

describe("phase colours", () => {
  it("has one colour per phase of a run and a neutral one for the rest", () => {
    expect(phaseColor("explore")).toBe("var(--phase-explore)");
    expect(phaseColor("close")).toBe("var(--phase-close)");
    expect(phaseColor("later")).toBe("var(--phase-other)");
    expect(phaseColor("")).toBe("var(--phase-other)");
    expect(phaseColor(undefined)).toBe("var(--phase-other)");
  });
  it("names a colour that app.css defines for every phase", () => {
    const css = readFileSync(new URL("../app.css", import.meta.url), "utf8");
    for (const ph of ["prelude", "explore", "final", "resume", "close", ""]) {
      expect(css).toContain(`${phaseColor(ph).slice(4, -1)}:`);
    }
  });
});
