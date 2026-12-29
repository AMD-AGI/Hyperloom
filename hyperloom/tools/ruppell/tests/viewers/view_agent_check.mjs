// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// The Ask panel of `ruppell view --agent`, in headless Edge or Chrome over the DevTools protocol, against
// the agent's stand-in (tests/viewers/view_agent_fake.py), so no key and no cost:
// - Q opens the panel beside the timeline, which narrows to make room;
// - a selected range and step become chips; one is left out, then put back;
// - a question streams its answer: the tools it called, collapsed; bold, a table, links; and the picture
//   the stand-in asked for, drawn by this page and sent back;
// - the answer's links move the view (a range, a step); a picture sent with a question shows in it;
// - Clear starts again; the dark theme; no page errors.
//
//   node tests/viewers/view_agent_check.mjs http://localhost:9178/ OUT_DIR [--browser PATH]
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync, existsSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url, out = "view_agent", ...rest] = process.argv.slice(2);
if (!url) { console.error("usage: node view_agent_check.mjs URL OUT_DIR [--browser PATH]"); process.exit(2); }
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

const port = 9300 + Math.floor(Math.random() * 600);
const proc = spawn(browser, ["--headless=new", "--disable-gpu", "--hide-scrollbars", `--remote-debugging-port=${port}`,
  `--user-data-dir=${mkdtempSync(join(tmpdir(), "rv-ask-"))}`, "--window-size=1600,1000", "--no-first-run", "about:blank"], { stdio: "ignore" });
let ws = null, id = 0;
const pending = new Map(), errors = [];
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const js = async (expr) => {
  const r = await send("Runtime.evaluate", { expression: `(async () => { ${expr} })()`, awaitPromise: true, returnByValue: true });
  if (r.result.exceptionDetails) throw new Error(`${expr.slice(0, 80)}: ${r.result.exceptionDetails.exception?.description}`);
  return r.result.result.value;
};
const until = async (expr, ms = 20000) => { for (let t = 0; t < ms; t += 250) { if (await js(expr).catch(() => false)) return true; await sleep(250); } return false; };
const shot = async (file) => {
  await sleep(600);
  const r = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(out, file + ".png"), Buffer.from(r.result.data, "base64"));
  console.log("  wrote", join(out, file + ".png"));
};
const key = async (k, code) => {
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: k, code, text: k.length === 1 ? k : undefined, windowsVirtualKeyCode: k === "Enter" ? 13 : undefined });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: k, code });
};

try {
  for (let i = 0; i < 60 && !ws; i++) {
    try {
      const page = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === "page");
      if (page) ws = new WebSocket(page.webSocketDebuggerUrl);
    } catch (e) { /* not up yet */ }
    if (!ws) await sleep(200);
  }
  await new Promise((r) => (ws.onopen = r));
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); }
    if (d.method === "Runtime.exceptionThrown") errors.push("exception: " + (d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text));
    if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") errors.push("console: " + d.params.args.map((a) => a.value ?? a.description).join(" "));
    if (d.method === "Log.entryAdded" && d.params.entry.level === "error") errors.push("log: " + d.params.entry.text);
  };
  await send("Runtime.enable"); await send("Log.enable"); await send("Page.enable");
  await js("try { localStorage.removeItem('ruppell.ask'); } catch (e) {} return 1;").catch(() => 0);
  await send("Page.navigate", { url });
  check(await until("return !!(window.ruppellView && window.ruppellView.ask && window.ruppellView.ask.enabled)", 120000), "the viewer opens with the agent on");
  await sleep(1200);

  console.log("Q opens the panel");
  const w0 = await js("return window.ruppellView.W");
  await key("q", "KeyQ");
  check(await until("return !document.querySelector('#ask').hidden && window.ruppellView.W < " + w0, 3000), "Q opens it, and the timeline narrows to make room");
  check(await js("return document.querySelectorAll('#ask .examples .chip').length === 3 && /Anthropic/.test(document.querySelector('#ask .note').textContent)"),
    "an empty conversation offers examples, and says where questions go");

  console.log("what goes with a question");
  const step = await js(`const v = window.ruppellView, s = v.engineSteps[Math.floor(v.engineSteps.length / 2)];
    v.fit(s.start - s.period_ns, s.end + s.period_ns, 0); v.range = [s.start, s.end]; v.rangeSelected(true); v.drawer.markStep(s.step); v.draw(); return s.step;`);
  check(await until(`const t = document.querySelector('#ask-chips').textContent; return /range/.test(t) && /step ${step}/.test(t);`, 3000),
    `the range and step ${step} become chips`);
  await js(`document.querySelector('#ask-chips [data-drop="step"]').click();`);
  check(await js(`return !!document.querySelector('#ask-chips [data-add="step"]') && !window.ruppellView.ask.context().step;`), "a chip left out is not sent");
  await js(`document.querySelector('#ask-chips [data-add="step"]').click();`);
  check(await js(`return window.ruppellView.ask.context().step === ${step} && !!window.ruppellView.ask.context().range;`), "and put back, it is");

  console.log("a question");
  await js(`const q = document.querySelector('#ask-q'); q.focus(); q.value = "Which steps are slowest?";`);
  await key("Enter", "Enter");
  check(await until("const t = window.ruppellView.ask.turns; return t.length === 2 && !!t[1].usage;", 20000), "Enter asks; the answer arrives");
  const turn = await js("const t = window.ruppellView.ask.turns[1]; return { tools: t.tools.map((x) => [x.name, x.ok]), text: t.text, error: t.error || null };");
  check(JSON.stringify(turn.tools) === JSON.stringify([["steps", true], ["screenshot", true], ["add_marker", true], ["add_marker", true]]),
    `the tools it called: ${JSON.stringify(turn.tools)}`);
  check(/I got the picture of your view/.test(turn.text), "the picture it asked for was drawn here and reached it");
  check(await js("const a = document.querySelector('#ask .turn.agent .answer'); return !!a.querySelector('table.grid') && !!a.querySelector('b') && a.querySelectorAll('a.ref').length === 4;"),
    "the answer renders bold, a table and four links");
  check(await js("return !document.querySelector('#ask details.tools').open && /Looked at 4 things/.test(document.querySelector('#ask details.tools summary').textContent);"),
    "the tools are listed, collapsed");

  console.log("the agent's markers");
  check(await js(`const m = window.ruppellView.markers; return m.proposed.length === 2 && m.proposed.every((x) => x.state === "proposed" && x.author === "agent")
      && document.querySelectorAll('#ask .props [data-keep]').length === 3 && m.list.length === 0;`),
    "two proposals: drawn faint, in a box with Keep, Dismiss and Keep all; none in the run yet");
  await js("window.ruppellView.drawer.show('markers');");
  check(await js("return document.querySelectorAll('#tab-markers tr.prop [data-mk=\"accept\"]').length === 2;"), "the Markers tab lists them first, with Keep and Dismiss");
  await js("document.querySelector('#ask details.tools').open = true; const p = window.ruppellView.markers.proposed[0]; window.ruppellView.fit(p.t0 - (p.t1 - p.t0), p.t1 + (p.t1 - p.t0), 0);");
  await shot("1_answer");
  const [k1, k2] = await js("return window.ruppellView.markers.proposed.map((x) => x.id);");
  await js(`document.querySelector('#ask .props [data-keep="${k1}"]').click();`);
  check(await until(`const L = window.ruppellView.markers.list; return L.length === 1 && L[0].author === "agent" && !!document.querySelector('#ask .props [data-kept]');`, 5000),
    `Keep: ${k1} is a marker in the run, the agent's, and the box says so`);
  const stored = await js("return (await (await fetch('/api/markers')).json()).markers.map((m) => [m.author, m.label]);");
  check(stored.length === 1 && stored[0][0] === "agent", `the server has it: ${JSON.stringify(stored)}`);
  await js(`document.querySelector('#ask .props [data-dismiss="${k2}"]').click();`);
  check(await until("return window.ruppellView.markers.proposed.length === 0 && !!document.querySelector('#ask .prop.gone');", 5000), `Dismiss: ${k2} is gone, struck out in the box`);
  await js(`[...document.querySelectorAll('#ask a.ref')].find((a) => a.dataset.ref === "ruppell:marker/${k1}").click();`);
  check(await until(`const m = window.ruppellView.markers; return m.focus === m.list[0].id;`, 3000), "its link in the answer goes to the kept marker");
  await shot("1b_kept");

  console.log("the panel's width");
  const w1 = await js("return document.querySelector('#ask').offsetWidth;");
  const r = await js("const r = document.querySelector('#askdiv').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2];");
  await send("Input.dispatchMouseEvent", { type: "mousePressed", x: r[0], y: r[1], button: "left", clickCount: 1 });
  await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: r[0] - 150, y: r[1], button: "left" });
  await send("Input.dispatchMouseEvent", { type: "mouseReleased", x: r[0] - 150, y: r[1], button: "left", clickCount: 1 });
  const w2 = await js("return [document.querySelector('#ask').offsetWidth, localStorage.getItem('ruppell.askw')];");
  check(Math.abs(w2[0] - (w1 + 150)) <= 2 && +w2[1] === w2[0], `dragging the handle widens it (${w1} → ${w2[0]} px), and the width is kept`);
  const r2 = await js("const r = document.querySelector('#askdiv').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2];");
  await send("Input.dispatchMouseEvent", { type: "mousePressed", x: r2[0], y: r2[1], button: "left", clickCount: 2 });
  await send("Input.dispatchMouseEvent", { type: "mouseReleased", x: r2[0], y: r2[1], button: "left", clickCount: 2 });
  check(await until("return document.querySelector('#ask').offsetWidth === 440 && !localStorage.getItem('ruppell.askw');", 2000), "a double-click on it resets the default, 440 px");

  console.log("links move the view");
  const link = await js(`const a = [...document.querySelectorAll('#ask a.ref')].find((x) => x.dataset.ref.startsWith('ruppell:range/')); const [s, e] = a.dataset.ref.slice(14).split('-').map(Number);
    window.ruppellView.range = null; window.ruppellView.setView(0, 1e6); a.click(); return [s, e];`);
  check(await until(`const v = window.ruppellView; return v.range && v.range[0] === ${link[0]} && v.range[1] === ${link[1]} && v.t0 <= ${link[0]} && v.t1 >= ${link[1]};`, 3000),
    "a range link selects the range and fits it");
  const slow = await js(`const a = [...document.querySelectorAll('#ask a.ref')].find((x) => x.dataset.ref.startsWith('ruppell:step/')); a.click(); return +a.dataset.ref.slice(13);`);
  check(await until(`return window.ruppellView.drawer.markedStep === ${slow};`, 3000), `a step link goes to step ${slow}`);

  console.log("a picture with a question; Clear");
  await js(`document.querySelector('#ask-chips [data-shot]').click(); document.querySelector('#ask-q').value = "And this view?"; document.querySelector('#ask-send').click();`);
  check(await until("const t = window.ruppellView.ask.turns; return t.length === 4 && !!t[3].usage;", 20000), "a second question in the conversation");
  check(await js("const img = document.querySelectorAll('#ask .turn.you')[1].querySelector('img'); return !!img && img.naturalWidth > 100;"),
    "the picture sent with it shows in the question");
  await shot("2_followup");
  await js("window.ruppellView.setTheme('dark');");
  await shot("3_dark");
  check(await js("return window.ruppellView.markers.proposed.length === 2;"), "the second answer proposed two more");
  await js("window.ruppellView.setTheme('system'); document.querySelector('#ask-clear').click();");
  check(await until("return window.ruppellView.ask.turns.length === 0 && window.ruppellView.ask.conv === null && !!document.querySelector('#ask .examples') && window.ruppellView.markers.proposed.length === 0;", 3000),
    "Clear starts a new conversation, and drops its open proposals; the kept marker stays");
  check(await js("return window.ruppellView.markers.list.length === 1;"), "the kept marker is still in the run");
  // in the question box Q is a letter; Esc leaves the box, then Q closes the panel
  await js("document.querySelector('#ask-q').focus();");
  await key("q", "KeyQ");
  check(await js("return !document.querySelector('#ask').hidden && document.querySelector('#ask-q').value.endsWith('q');"), "typing q in the question box types it");
  await key("Escape", "Escape");
  await key("q", "KeyQ");
  check(await until("return document.querySelector('#ask').hidden;", 3000), "Esc, then Q closes the panel");
  check(!errors.length, "no page errors" + (errors.length ? `: ${errors.slice(0, 3).join(" | ")}` : ""));
} catch (e) {
  console.error(e); failed++;
} finally {
  try { ws.close(); } catch (e) { /* closed */ }
  proc.kill();
}
console.log(failed ? `${failed} failed` : "all passed");
process.exit(failed ? 1 : 0);
