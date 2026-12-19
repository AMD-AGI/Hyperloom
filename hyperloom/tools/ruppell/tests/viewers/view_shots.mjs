// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// Screens of `ruppell view` in headless Edge or Chrome, over the DevTools protocol, with every page
// error and console error reported: the viewer's visual check.
//
//   node tests/viewers/view_shots.mjs http://localhost:9100/ OUT_DIR [--browser PATH]
//
// Each state is set through the page's own objects (window.ruppellView and its drawer), not by
// synthetic clicks, so a screen is reproducible: the timeline, a waiting collective selected with its
// hover card, then Findings, Stats over a range, Steps, Ranks, Events and Run, and the timeline in the
// dark theme; with the CPU op tree, a replayed kernel's op, its inputs and the ops it was captured under,
// then the op itself, and a kernel of a vLLM eager break with the break's op. Exits 1 if the page raised
// an error. Needs Node 22 or later (a global WebSocket).
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync, existsSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url, out = "view_shots", ...rest] = process.argv.slice(2);
if (!url) { console.error("usage: node view_shots.mjs URL OUT_DIR [--browser PATH]"); process.exit(2); }
const bi = rest.indexOf("--browser");
const candidates = [bi >= 0 ? rest[bi + 1] : null,
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Google/Chrome/Application/chrome.exe", "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/microsoft-edge"].filter(Boolean);
const browser = candidates.find((p) => existsSync(p));
if (!browser) { console.error("no Edge or Chrome found; pass --browser PATH"); process.exit(2); }
mkdirSync(out, { recursive: true });
const port = 9300 + Math.floor(Math.random() * 500);
const prof = mkdtempSync(join(tmpdir(), "rv-shots-"));
const proc = spawn(browser, ["--headless=new", "--disable-gpu", "--hide-scrollbars", `--remote-debugging-port=${port}`, `--user-data-dir=${prof}`,
  "--window-size=1600,1000", "--no-first-run", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let ws, id = 0;
const pending = new Map(), errors = [];
async function connect() {
  for (let i = 0; i < 50; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page = list.find((t) => t.type === "page");
      if (page) { ws = new WebSocket(page.webSocketDebuggerUrl); break; }
    } catch (e) { /* not up yet */ }
    await sleep(200);
  }
  if (!ws) throw new Error("the browser's DevTools endpoint did not come up");
  await new Promise((r) => (ws.onopen = r));
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); }
    if (d.method === "Runtime.exceptionThrown") errors.push("exception: " + (d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text));
    if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") errors.push("console: " + d.params.args.map((a) => a.value ?? a.description).join(" "));
    if (d.method === "Log.entryAdded" && d.params.entry.level === "error") errors.push("log: " + d.params.entry.text + " " + (d.params.entry.url || ""));
  };
}
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
async function js(expr) {
  const r = await send("Runtime.evaluate", { expression: `(async () => { ${expr} })()`, awaitPromise: true, returnByValue: true });
  if (r.result.exceptionDetails) throw new Error(`${expr.slice(0, 80)}: ${r.result.exceptionDetails.exception?.description}`);
  return r.result.result.value;
}
async function shot(name) {
  await sleep(700);
  const r = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(out, name + ".png"), Buffer.from(r.result.data, "base64"));
  console.log("wrote", join(out, name + ".png"));
}

try {
  await connect();
  await send("Runtime.enable"); await send("Log.enable"); await send("Page.enable");
  const t0 = Date.now();
  await send("Page.navigate", { url });
  for (let i = 0; i < 2400 && !(await js("return !!(window.ruppellView && window.ruppellView.drawer)").catch(() => false)); i++) await sleep(250);
  const ready = (Date.now() - t0) / 1000;
  // the first full frame: every visible row's tile has arrived
  for (let i = 0; i < 2400 && !(await js(`const v = window.ruppellView; return v.visibleRows().every((r) => r.track === undefined || r.track < 0 || (v.tiles.get(r.proc + "/" + r.track) || {}).d);`).catch(() => false)); i++) await sleep(250);
  console.log(`opened: view ready ${ready.toFixed(1)} s, every visible row drawn ${((Date.now() - t0) / 1000).toFixed(1)} s`);
  await sleep(1500);
  await shot("1_timeline");
  // the collective that waited longest, on an expanded rank: selected, with its hover card
  const pick = await js(`
    const v = window.ruppellView, f = (v.idx.findings || []).find((x) => x.id === "comm_wait");
    const occ = f ? (await (await fetch("/api/findings?id=comm_wait")).json()).occurrences[0] : null;
    const step = occ ? occ.step : v.engineSteps[0].step;
    const procs = v.idx.processes.map((p) => p.dir), proc = procs.find((p) => p !== (occ || {}).proc) || procs[0];
    v.collapsed.delete(proc); v.relayout(); v.gotoStep(step, proc);
    const t = v.compute(v.idx.metas[proc]), s = v.stepById.get(step);
    const ev = await (await fetch("/api/events?p=" + proc + "&t=" + t + "&t0=" + s.start + "&t1=" + (s.start + s.period_ns) + "&q=cross_device_reduce&sort=dur&limit=1")).json();
    return { proc, t, i: ev.rows.length ? ev.rows[0].i : null, step };`);
  if (pick.i !== null) {
    await js(`await window.ruppellView.select(${JSON.stringify(pick.proc)}, "k", ${pick.i});`);
    await sleep(900);
    await js(`const v = window.ruppellView, row = v.rows.find((r) => r.proc === ${JSON.stringify(pick.proc)} && r.track === ${pick.t});
      const tl = v.tiles.get(row.proc + "/" + row.track), cv = v.cv.getBoundingClientRect();
      let x = cv.left + v.W * 0.5;
      if (tl && tl.d) { const L = tl.d.mode === "raw" ? null : tl.d.long; const j = L ? L.i.indexOf(${pick.i}) : tl.d.i.indexOf(${pick.i});
        if (j >= 0) x = cv.left + v.x(tl.t0 + (L ? L.s[j] + L.d[j] / 2 : (tl.d.s[j] + tl.d.e[j]) / 2)); }
      await v.showCard({ row, i: ${pick.i} }, { clientX: x, clientY: cv.top + row.y - v.scroller.scrollTop + row.h / 2 });`);
  }
  await shot("2_selected_collective");
  await js(`window.ruppellView.hideCard(); window.ruppellView.drawer.show("findings");`);
  await shot("3_findings");
  await js(`const v = window.ruppellView, s = v.stepById.get(${pick.step}); v.range = [s.start, s.start + s.period_ns]; v.rangeSelected();`);
  await sleep(1200);
  await shot("4_stats_range");
  await js(`window.ruppellView.drawer.statsMode = "groups"; await window.ruppellView.drawer.renderStats(true);`);
  await shot("5_stats_groups");
  await js(`const d = window.ruppellView.drawer; d.stepFilter = "kind=='mixed'"; d.stepSort = { key: "period_ns", dir: -1 }; d.fillSteps(); d.show("steps");`);
  await shot("6_steps");
  await js(`const d = window.ruppellView.drawer; d.ranks.step = ${pick.step}; d.show("ranks");`);
  for (let i = 0; i < 120 && !(await js(`const d = window.ruppellView.drawer; return !!(d.ranks.data && d.ranks.data.step === ${pick.step});`).catch(() => false)); i++) await sleep(250);
  await shot("7_ranks");
  await js(`window.ruppellView.drawer.eventsForSelection();`);
  await sleep(600);
  await shot("8_events");
  await js(`window.ruppellView.drawer.show("run");`);
  await shot("9_run");
  await js(`window.ruppellView.setTheme("dark"); window.ruppellView.drawer.show("details");`);
  await shot("10_dark");
  await js(`window.ruppellView.setTheme("system"); window.ruppellView.drawer.show("compare");`);
  await sleep(1500);
  await shot("11_compare");
  // an NCCL kernel (its library's own record) in a prefill or mixed step, zoomed so the counter rows show
  await js(`const v = window.ruppellView, p = v.idx.processes[0].dir, t = v.compute(v.idx.metas[p]);
    const ev = await (await fetch("/api/events?p=" + p + "&t=" + t + "&t0=0&t1=" + v.idx.t1 + "&q=ncclDevKernel&limit=1")).json();
    if (ev.rows.length) { const r = ev.rows[0]; v.range = null; v.fit(r.start - 2e6, r.start + 3e6, 0); await v.select(p, "k", r.i); }`);
  await sleep(1200);
  await shot("12_nccl_counters");
  // the scheduling rule's page, when the run has the finding (a served run often does not)
  if (await js(`return (window.ruppellView.idx.findings || []).some((x) => x.id === "scheduling");`)) {
    await js(`const d = window.ruppellView.drawer; d.findings.cur = "scheduling"; d.findings.render(); d.show("findings");`);
    await sleep(600);
    await shot("13_rule_scheduling");
  }
  // the CPU op tree, when the run has it: a kernel of the first steps of some kinds that ran kernels (under
  // detail sampling, detail steps), on any process, for which `want` holds of its details; selected, framed
  const findKernel = (kinds, want) => js(`const v = window.ruppellView;
    for (const pr of v.idx.processes) {
      const p = pr.dir, t = v.compute(v.idx.metas[p]);
      if (t < 0) continue;
      for (const s of v.engineSteps.filter((x) => ${JSON.stringify(kinds)}.includes(x.kind) && x.busy > 0).slice(0, 3)) {
        const ev = await (await fetch("/api/events?p=" + p + "&t=" + t + "&t0=" + s.start + "&t1=" + s.end + "&limit=600")).json();
        for (const r of ev.rows) {
          const d = await (await fetch("/api/slice?p=" + p + "&k=k&i=" + r.i)).json();
          if (${want}) { v.range = null; v.fit(d.start - 2e5, d.end + 2e5, 0); await v.select(p, "k", r.i); return { p, o: (d.op || d.eager_op).i }; }
        }
      }
    }
    return null;`);
  // a replayed kernel captured under more than one op (its op, the op's inputs, the ops around it at capture),
  // then that op's own details
  const op = await findKernel(["decode"], "d.captured && d.captured.length");
  await sleep(1200);
  await shot(op ? "14_op_captured" : "14_op_none");
  if (op) {
    await js(`await window.ruppellView.select(${JSON.stringify(op.p)}, "o", ${op.o});`);
    await sleep(900);
    await shot("15_op_details");
  }
  // a kernel launched in a vLLM eager break's replay: the op the break was captured in, with its inputs
  const eb = await findKernel(["prefill", "mixed"], "d.eager_op");
  await sleep(1200);
  if (eb) await shot("16_eager_break");
} catch (e) {
  errors.push("driver: " + e.message);
} finally {
  try { ws && ws.close(); } catch (e) { /* closing */ }
  proc.kill();
}
for (const e of errors) console.log("ERROR", e);
console.log(errors.length ? `${errors.length} errors` : "no page errors");
process.exit(errors.length ? 1 : 0);
