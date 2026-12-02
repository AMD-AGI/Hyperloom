// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { continueText } from "./textWindow";

describe("continueText", () => {
  it("appends a window that starts where the held text ends", () => {
    expect(continueText("a\nb\n", 4, 4, "c\n")).toBe("a\nb\nc\n");
  });

  it("replaces the partial last line by a window that starts at its beginning", () => {
    expect(continueText("a\nbb", 4, 2, "bbb\nc\n")).toBe("a\nbbb\nc\n");
    expect(continueText("bb", 2, 0, "bbb\n")).toBe("bbb\n");
  });
});
