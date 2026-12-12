// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { UiState } from "./ui.svelte";

describe("UiState selection", () => {
  it("filters to a picked branch and shows it, and clears both on a second pick", () => {
    const ui = new UiState();
    ui.pickBranch("b01");
    expect(ui.filter).toBe("b01");
    expect(ui.selection).toEqual({ kind: "branch", id: "b01" });
    ui.pickBranch("b01");
    expect(ui.filter).toBeNull();
    expect(ui.selection).toBeNull();
  });

  it("keeps another record open when a branch filter is cleared", () => {
    const ui = new UiState();
    ui.pickBranch("b01");
    ui.select({ kind: "test", id: "r1" });
    ui.pickBranch("b01");
    expect(ui.selection).toEqual({ kind: "test", id: "r1" });
  });

  it("walks back along links followed in the drawer, and a fresh pick drops the trail", () => {
    const ui = new UiState();
    ui.select({ kind: "test", id: "r1" });
    ui.follow({ kind: "branch", id: "b01" });
    ui.follow({ kind: "test", id: "r2" });
    expect(ui.trail).toHaveLength(2);
    ui.back();
    expect(ui.selection).toEqual({ kind: "branch", id: "b01" });
    ui.select({ kind: "test", id: "r3" });
    expect(ui.trail).toEqual([]);
    ui.back();
    expect(ui.selection).toEqual({ kind: "test", id: "r3" });
  });
});
