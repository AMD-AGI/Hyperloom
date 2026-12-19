// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// Markers in `ruppell view`, from two browsers at once (headless Edge or Chrome, each with its own
// profile, over the DevTools protocol):
// - A marks a step with the M key and saves it through the editor; B, opened after, has it;
// - A marks a kernel (as a right-click does); B gets it by polling, without a reload;
// - B edits the first marker; A, still holding the old revision, is told and keeps its text;
// - B deletes the second through the tab's confirmation; A loses it by polling.
// Saves screens of both and exits 1 on any failed check or page error. Needs Node 22 or later.
//
//   node tests/viewers/view_markers_check.mjs http://localhost:9100/ OUT_DIR [--browser PATH]
//
// The run must have no markers yet (a fresh `ruppell index` of tests' synthetic run will do).
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync, existsSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url, out = "view_markers", ...rest] = process.argv.slice(2);
if (!url) { console.error("usage: node view_markers_check.mjs URL OUT_DIR [--browser PATH]"); process.exit(2); }
const bi = rest.indexOf("--browser");
const browser = [bi >= 0 ? rest[bi + 1] : null,
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Google/Chrome/Application/chrome.exe", "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/microsoft-edge"]
  .filter(Boolean).find((p) => existsSync(p));
if (!browser) { console.error("no Edge or Chrome found; pass --browser PATH"); process.exit(2); }
mkdirSync(out, { recursive: true });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let failed = 0;
const check = (ok, what) => { console.log(`  ${ok ? "ok  " : "FAIL"} ${what}`); if (!ok) failed++; };

async function open(name) {
  const port = 9300 + Math.floor(Math.random() * 600);
  const proc = spawn(browser, ["--headless=new", "--disable-gpu", "--hide-scrollbars", `--remote-debugging-port=${port}`,
    `--user-data-dir=${mkdtempSync(join(tmpdir(), "rv-mk-"))}`, "--window-size=1600,1000", "--no-first-run", "about:blank"], { stdio: "ignore" });
  let ws = null, id = 0;
  const pending = new Map(), errors = [];
  for (let i = 0; i < 60 && !ws; i++) {
    try {
      const page = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === "page");
      if (page) ws = new WebSocket(page.webSocketDebuggerUrl);
    } catch (e) { /* not up yet */ }
    if (!ws) await sleep(200);
  }
  if (!ws) throw new Error(`${name}: the browser's DevTools endpoint did not come up`);
  await new Promise((r) => (ws.onopen = r));
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); }
    if (d.method === "Runtime.exceptionThrown") errors.push("exception: " + (d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text));
    if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") errors.push("console: " + d.params.args.map((a) => a.value ?? a.description).join(" "));
    if (d.method === "Log.entryAdded" && d.params.entry.level === "error" && !/status of 409/.test(d.params.entry.text)) errors.push("log: " + d.params.entry.text);
  };
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  const js = async (expr) => {
    const r = await send("Runtime.evaluate", { expression: `(async () => { ${expr} })()`, awaitPromise: true, returnByValue: true });
    if (r.result.exceptionDetails) throw new Error(`${name}: ${expr.slice(0, 80)}: ${r.result.exceptionDetails.exception?.description}`);
    return r.result.result.value;
  };
  const until = async (expr, ms = 20000) => { for (let t = 0; t < ms; t += 250) { if (await js(expr).catch(() => false)) return true; await sleep(250); } return false; };
  const shot = async (file) => {
    await sleep(600);
    const r = await send("Page.captureScreenshot", { format: "png" });
    writeFileSync(join(out, file + ".png"), Buffer.from(r.result.data, "base64"));
    console.log("  wrote", join(out, file + ".png"));
  };
  const key = async (k) => {
    await send("Input.dispatchKeyEvent", { type: "keyDown", key: k, text: k, code: "Key" + k.toUpperCase() });
    await send("Input.dispatchKeyEvent", { type: "keyUp", key: k, code: "Key" + k.toUpperCase() });
  };
  await send("Runtime.enable"); await send("Log.enable"); await send("Page.enable");
  await send("Page.navigate", { url });
  if (!(await until("return !!(window.ruppellView && window.ruppellView.drawer && window.ruppellView.markers.loaded)", 120000)))
    throw new Error(`${name}: the viewer did not open`);
  await sleep(1500);
  return { name, js, until, shot, key, errors, close: () => { try { ws.close(); } catch (e) { /* closed */ } proc.kill(); } };
}

const A = await open("A");
let B = null;
try {
  console.log("A: marks a step with M");
  check(await A.js("return window.ruppellView.markers.list.length === 0"), "A: the run has no markers yet");
  const step = await A.js(`const v = window.ruppellView, s = v.engineSteps[Math.floor(v.engineSteps.length / 2)];
    v.fit(s.start - s.period_ns, s.end + s.period_ns, 0); v.range = [s.start, s.end]; v.rangeSelected(true); return s.step;`);
  await sleep(800);
  await A.key("m");
  check(await A.until("return !!document.querySelector('#medit')", 3000), "A: M opens the editor on the selected range");
  await A.js(`document.querySelector("#me-label").value = "slow step"; document.querySelector("#me-note").value = "rank 1 starts late";`);
  await A.shot("A1_editor");
  await A.js(`document.querySelector('#medit [data-me="save"]').click();`);
  check(await A.until("const m = window.ruppellView.markers; return m.list.length === 1 && !document.querySelector('#medit')", 5000),
    "A: Save closes the editor and the marker is in the list");
  const m1 = await A.js("const m = window.ruppellView.markers.list[0]; return { id: m.id, rev: m.rev, kind: m.kind, label: m.label, step: window.ruppellView.markers.stepOf(m) };");
  check(m1.kind === "range" && m1.label === "slow step" && m1.step === step, `A: a range on step ${step}, labelled (${JSON.stringify(m1)})`);
  check(await A.until(`const m = window.ruppellView.markers; return m.focus === ${m1.id} && location.hash.includes("mk=${m1.id}")
    && window.ruppellView.drawer.tab === "markers" && !!document.querySelector('#tab-markers tr.sel[data-m="${m1.id}"]');`, 3000),
    "A: the new marker is selected, in the link and in the Markers tab");
  await A.shot("A2_saved");

  console.log("B: opens the run after");
  B = await open("B");
  check(await B.js("const L = window.ruppellView.markers.list; return L.length === 1 && L[0].label === 'slow step';"), "B: has A's marker");
  await B.js("window.ruppellView.markers.focusOn(" + m1.id + ");");
  await B.shot("B1_marker");

  console.log("A: marks a kernel, as a right-click does");
  await A.js(`const v = window.ruppellView, p = v.idx.processes[0].dir, t = v.compute(v.idx.metas[p]), s = v.stepById.get(${step});
    const ev = await (await fetch("/api/events?p=" + p + "&t=" + t + "&t0=" + s.start + "&t1=" + (s.start + s.period_ns) + "&sort=dur&limit=1")).json();
    const row = v.rows.find((r) => r.proc === p && r.track === t);
    await v.markers.markSlice(row, "k", ev.rows[0].i);`);
  check(await A.until("return !!document.querySelector('#medit') && document.querySelector('#me-label').value.length > 0", 3000),
    "A: the editor opens, labelled with the kernel's name");
  check(await A.js("return !!document.querySelector('#medit input[value=\"row\"]')"), "A: and offers its row");
  await A.js(`document.querySelector('#medit input[value="row"]').checked = true; document.querySelector('#medit [data-me="save"]').click();`);
  check(await A.until("return window.ruppellView.markers.list.length === 2", 5000), "A: two markers");
  const m2 = await A.js("const m = window.ruppellView.markers.list.find((x) => x.id !== " + m1.id + "); return { id: m.id, proc: m.proc, track: m.track };");
  check(m2.proc && m2.track !== undefined, `A: the kernel's marker is on its row (${JSON.stringify(m2)})`);
  check(await B.until("return window.ruppellView.markers.list.length === 2", 15000), "B: gets it by polling, without a reload");

  console.log("B edits the first; A, holding the old revision, is told");
  await B.js(`window.ruppellView.markers.edit(${m1.id}); document.querySelector("#me-label").value = "slow step (B)";
    document.querySelector('#medit [data-me="save"]').click();`);
  check(await B.until(`const m = window.ruppellView.markers.byId(${m1.id}); return m && m.rev === 2 && m.label === "slow step (B)";`, 5000), "B: saved at revision 2");
  await A.js(`window.ruppellView.markers.edit(${m1.id}); document.querySelector("#me-label").value = "slow step (A)";`);
  // A's copy is at revision 1 until its next poll: its save is refused, and its text kept in the editor
  await A.js(`const e = window.ruppellView.markers.editing; e.m.rev = 1; document.querySelector('#medit [data-me="save"]').click();`);
  check(await A.until("const p = document.querySelector('#medit .merr'); return p && !p.hidden && /saved it while you edited/.test(p.textContent);", 5000),
    "A: a stale save is refused and explained");
  check(await A.js("return document.querySelector('#me-label').value === 'slow step (A)'"), "A: its text is kept in the editor");
  await A.shot("A3_conflict");
  await A.js(`document.querySelector('#medit [data-me="cancel"]').click();`);

  console.log("B deletes the second; A loses it");
  await B.js(`const v = window.ruppellView; v.drawer.show("markers");
    document.querySelector('#tab-markers [data-mk="ask"][data-id="${m2.id}"]').click();`);
  check(await B.js(`return !!document.querySelector('#tab-markers [data-mk="delete"][data-id="${m2.id}"]')`), "B: Delete asks first");
  await B.shot("B2_confirm");
  await B.js(`document.querySelector('#tab-markers [data-mk="delete"][data-id="${m2.id}"]').click();`);
  check(await B.until("return window.ruppellView.markers.list.length === 1", 5000), "B: deleted");
  check(await A.until("return window.ruppellView.markers.list.length === 1", 15000), "A: loses it by polling");
  await A.js("window.ruppellView.setTheme('dark'); window.ruppellView.markers.focusOn(" + m1.id + ");");
  await A.shot("A4_dark");
  await A.js("window.ruppellView.setTheme('system');");
  for (const s of [A, B]) {
    check(!s.errors.length, `${s.name}: no page errors` + (s.errors.length ? `: ${s.errors.slice(0, 3).join(" | ")}` : ""));
  }
} catch (e) {
  console.error(e); failed++;
} finally {
  A.close(); if (B) B.close();
}
console.log(failed ? `${failed} failed` : "all passed");
process.exit(failed ? 1 : 0);
