// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// Helpers shared by the timeline (app.js) and the drawer (drawer.js, panels.js).

export const $ = (s) => document.querySelector(s);
export const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
export const api = async (path, body) => {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  return r.json();
};
// a threshold of the findings as the page says it: 5 for 5.0, 0.5 as it is
export const thr = (x) => String(+(+x).toFixed(3));

export const fmtNs = (ns) => {
  const a = Math.abs(ns);
  if (a >= 1e9) return (ns / 1e9).toFixed(a >= 1e10 ? 1 : 3) + " s";
  if (a >= 1e6) return (ns / 1e6).toFixed(a >= 1e7 ? 1 : 2) + " ms";
  if (a >= 1e3) return (ns / 1e3).toFixed(a >= 1e4 ? 1 : 2) + " µs";
  return Math.round(ns) + " ns";
};
export const fmtBytes = (b) => (b >= 2 ** 30 ? (b / 2 ** 30).toFixed(2) + " GiB" : b >= 2 ** 20 ? (b / 2 ** 20).toFixed(1) + " MiB" : b >= 1024 ? (b / 1024).toFixed(1) + " KiB" : b + " B");
export const ms = (ns) => (ns / 1e6).toFixed(2);
export const pct = (f) => (100 * f).toFixed(1) + "%";

// categories (index.py CATEGORIES: ruppell.classify's, then "marker") onto the palette's hues. Elementwise
// shares norm's, a fill shares a copy's, and a marker is drawn as other. A category with no entry is drawn
// as other too, so a new one in the classifier shows before it has a colour.
export const CAT_VAR = {
  GEMM: "--c-gemm", attention: "--c-attn", MoE: "--c-moe", norm: "--c-norm", elementwise: "--c-norm", reduce: "--c-samp",
  comm: "--c-comm", memcpy: "--c-mem", memset: "--c-mem", triton: "--c-index", other: "--c-other", marker: "--c-other",
  // no hue of their own yet: drawn as other, named in the details and in the tables
  conv: "--c-other", "state-space": "--c-other", loss: "--c-other",
};
export const LEGEND = [["attention", "attention"], ["comm", "collectives"], ["GEMM", "GEMM"], ["norm", "norm, elementwise"],
  ["MoE", "MoE"], ["triton", "Triton (generated)"], ["reduce", "reduce, sampling"], ["memcpy", "copies, fills"], ["other", "other"]];
export const legendKey = (cat) =>
  (cat === "elementwise" ? "norm" : cat === "memset" ? "memcpy" : cat === "marker" || !(cat in CAT_VAR) ? "other" : cat);

// the theme's colours, read from the CSS tokens (re-read when the theme changes)
export const pal = {};
export function readPalette() {
  const cs = getComputedStyle(document.documentElement);
  for (const v of ["--plane", "--surface", "--raised", "--sunk", "--ink", "--ink-2", "--muted", "--grid", "--axis", "--wash", "--sel",
    "--c-attn", "--c-comm", "--c-gemm", "--c-norm", "--c-moe", "--c-index", "--c-samp", "--c-mem", "--c-other",
    "--s-good", "--s-warn", "--s-serious", "--s-crit", "--on-status", "--k-decode", "--k-prefill", "--k-mixed", "--k-other", "--k-text"]) {
    pal[v] = cs.getPropertyValue(v).trim();
  }
  pal.dark = getComputedStyle(document.documentElement).colorScheme === "dark";
}
export const catColor = (cat) => pal[CAT_VAR[cat] || "--c-other"];
export const kindColor = (kind) => pal[{ decode: "--k-decode", prefill: "--k-prefill", mixed: "--k-mixed" }[kind] || "--k-other"];
export const hashColor = (k) => {
  let h = 2166136261;
  for (const c of String(k)) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return `hsl(${(h >>> 0) % 360} 55% ${pal.dark ? 58 : 48}%)`;
};
// a collective call in one line: operation, dtype, size, backend, group; parts it lacks left out
export const collLine = (c) => [c.op, c.dtype, c.bytes ? fmtBytes(c.bytes) : null, c.backend, c.world ? `${c.world} ranks` : null]
  .filter((x) => x !== null && x !== undefined && x !== "").map(esc).join(" · ");
export const kindPill = (k) => `<span class="kind ${esc(k || "")}">${esc(k || "")}</span>`;

// An aten op's inputs as the CPU op tree records them (docs/cpu-ops.md: the torch profiler's Input Dims, Input
// type, Input Strides and Concrete Inputs). A tensor's dims as 12×7168, a list's per tensor in brackets.
const shapeOf = (x) => (Array.isArray(x) ? (x.length && Array.isArray(x[0]) ? "[" + x.map(shapeOf).join(", ") + "]" : x.join("×")) : "");
const stridesOf = (x) => (Array.isArray(x) ? (x.length && Array.isArray(x[0]) ? "[" + x.map(stridesOf).join(", ") + "]" : x.length ? "(" + x.join(", ") + ")" : "") : "");
// in one line: each input's dims, or a scalar's value, or its type ("12×7168, 7168×2048, 1e-06")
export const opArgs = (op) => (op.dims || []).map((dm, i) => {
  const v = (op.concrete || [])[i];
  return shapeOf(dm) || (v != null && v !== "" ? v : (op.types || [])[i] || "–");
}).join(", ");
// as a table, one row per input; "" when the op was recorded without its inputs (RUPPELL_CPU_OPS=names)
export const opInputs = (op) => {
  const dims = op.dims || [];
  if (!dims.length) return "";
  const t = op.types || [], s = op.strides || [], v = op.concrete || [];
  return `<table class="grid"><tr><th>#</th><th class="l">type</th><th class="l">dims</th><th class="l">strides</th><th class="l">value</th></tr>` +
    dims.map((dm, i) => `<tr><td>${i}</td><td class="l m">${esc(t[i] || "")}</td><td class="l m">${esc(shapeOf(dm))}</td>` +
      `<td class="l m">${esc(stridesOf(s[i]))}</td><td class="l m">${esc(v[i] ?? "")}</td></tr>`).join("") + `</table>`;
};
export const SEV_ICON = { critical: "▲", serious: "◆", warning: "●", info: "i" };
export const sevPill = (sev, label) => `<span class="status st-${sev}">${SEV_ICON[sev] || ""} ${esc(label || sev)}</span>`;

// a diagonal hatch over a rectangle: waits inside collectives, idle stretches
export function hatch(g, x, y, w, h, color, alpha = 0.28) {
  if (w <= 0) return;
  g.save();
  g.beginPath(); g.rect(x, y, w, h); g.clip();
  g.globalAlpha = alpha; g.fillStyle = color; g.fillRect(x, y, w, h);
  g.globalAlpha = 1; g.strokeStyle = color; g.lineWidth = 1.6;
  g.beginPath();
  for (let i = -h; i < w + h; i += 6) { g.moveTo(x + i, y + h); g.lineTo(x + i + h, y); }
  g.stroke();
  g.restore();
}

// copy text, falling back to a selection the user can copy by hand
export async function copyText(text, status) {
  try { await navigator.clipboard.writeText(text); status && status("copied"); }
  catch (e) {
    const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select();
    try { document.execCommand("copy"); status && status("copied"); } catch (e2) { status && status("copy refused: select and copy by hand"); }
    ta.remove();
  }
}
