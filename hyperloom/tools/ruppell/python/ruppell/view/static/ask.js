// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// The Ask panel (server agent.py, `ruppell view --agent`): questions about the run, answered by a Claude
// model on the user's Anthropic key. A question goes with the view and what is selected (range, step,
// kernel, marker; a picture of the timeline on request). The answer streams in with the tools the agent
// called, collapsed; its links move the view, which the agent never moves itself. When the agent asks for
// a picture, this page draws the timeline as it is and sends it. The agent's markers come as proposals,
// drawn faint and dashed, until the person keeps one (then it is in the run, for everyone) or dismisses it.
import { $, esc, fmtNs, pal } from "./util.js";
import { markerGlyph } from "./markers.js";

const EXAMPLES = ["Where does the GPU time go in this run?", "Which steps are slowest, and why?", "Explain what is selected."];
const NAMES_W = () => ($("#names") ? $("#names").offsetWidth : 0);

// a small markdown: paragraphs, lists, tables, code, bold, and links (ruppell: links move the view)
function inline(s) {
  return s.replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (m, t, u) => {
      const url = u.replace(/&amp;/g, "&");
      if (/^ruppell:/.test(url)) return `<a href="#" class="ref" data-ref="${esc(url)}">${t}</a>`;
      if (/^https?:\/\//.test(url)) return `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${t}</a>`;
      return t;
    });
}
const SPECIAL = /^(```|\s*[-*] |\s*\d+\. |#{1,4} |\s*\|)/;
export function md(src) {
  const lines = String(src).replace(/\r/g, "").split("\n");
  let out = "", i = 0;
  const cells = (l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
  while (i < lines.length) {
    const l = lines[i];
    if (/^```/.test(l)) {
      const buf = []; let j = i + 1;
      while (j < lines.length && !/^```/.test(lines[j])) buf.push(lines[j++]);
      out += `<pre>${esc(buf.join("\n"))}</pre>`; i = j + 1; continue;
    }
    if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
      const head = cells(l); let j = i + 2; const body = [];
      while (j < lines.length && /^\s*\|.*\|\s*$/.test(lines[j])) body.push(cells(lines[j++]));
      const num = (c) => /^[-+]?[\d.,]+\s*(%|ns|µs|us|ms|s|x|×|GB\/s|MB|GB|KB)?$/.test(c);
      out += `<table class="grid"><tr>${head.map((h) => `<th>${inline(esc(h))}</th>`).join("")}</tr>` +
        body.map((r) => `<tr>${r.map((c) => `<td class="${num(c) ? "" : "l"}">${inline(esc(c))}</td>`).join("")}</tr>`).join("") + `</table>`;
      i = j; continue;
    }
    if (/^\s*[-*] /.test(l) || /^\s*\d+\. /.test(l)) {
      const ordered = /^\s*\d+\. /.test(l), re = ordered ? /^\s*\d+\. / : /^\s*[-*] /, items = [];
      while (i < lines.length && re.test(lines[i])) items.push(lines[i++].replace(re, ""));
      out += `<${ordered ? "ol" : "ul"}>${items.map((x) => `<li>${inline(esc(x))}</li>`).join("")}</${ordered ? "ol" : "ul"}>`;
      continue;
    }
    if (/^#{1,4} /.test(l)) { out += `<p><b>${inline(esc(l.replace(/^#+ /, "")))}</b></p>`; i++; continue; }
    if (!l.trim()) { i++; continue; }
    const buf = [l]; i++;
    while (i < lines.length && lines[i].trim() && !SPECIAL.test(lines[i])) buf.push(lines[i++]);
    out += `<p>${inline(esc(buf.join(" ")))}</p>`;
  }
  return out;
}

export class Ask {
  constructor(view) {
    this.v = view; this.enabled = false; this.open = false; this.conv = null; this.busy = false;
    this.turns = []; this.drop = new Set(); this.shot = false; this.chipKey = ""; this.frame = 0; this.status = null;
    this.props = new Map(); this.seen = {}; this.fate = {};   // the agent's proposals; what became of each
    this.el = $("#ask");
    $("#askbtn").onclick = () => this.toggle();
    this.sizer();
    fetch("/api/agent").then((r) => r.json()).then((d) => {
      if (!d.enabled) return;
      this.enabled = true; this.status = d;
      $("#askbtn").hidden = false;
      this.render();
      let was = false;
      try { was = localStorage.getItem("ruppell.ask") === "open"; } catch (e) { /* storage refused */ }
      if (was) this.toggle(true);
    }).catch(() => {});
  }

  // the panel's width: dragged on the handle at its left edge, kept for the next visit; a double-click resets it
  sizer() {
    const div = $("#askdiv"), DEFAULT = 440, MIN = 300;
    const max = () => Math.max(MIN, Math.round(window.innerWidth * 0.7));
    const set = (w, keep) => {
      w = Math.max(MIN, Math.min(max(), Math.round(w)));
      this.el.style.width = w + "px";
      if (keep) { try { localStorage.setItem("ruppell.askw", String(w)); } catch (e) { /* storage refused */ } }
    };
    let saved = 0;
    try { saved = +localStorage.getItem("ruppell.askw") || 0; } catch (e) { /* storage refused */ }
    if (saved) set(saved, false);
    let drag = null;
    div.addEventListener("mousedown", (e) => { drag = { x: e.clientX, w: this.el.offsetWidth }; div.classList.add("drag"); e.preventDefault(); });
    window.addEventListener("mousemove", (e) => { if (drag) set(drag.w + (drag.x - e.clientX), false); });
    window.addEventListener("mouseup", () => { if (!drag) return; drag = null; div.classList.remove("drag"); set(this.el.offsetWidth, true); });
    div.addEventListener("dblclick", () => { set(DEFAULT, true); try { localStorage.removeItem("ruppell.askw"); } catch (e) { /* storage refused */ } });
    window.addEventListener("resize", () => { if (this.el.offsetWidth > max()) set(max(), false); });
  }

  toggle(on = !this.open) {
    if (!this.enabled) return;
    this.open = on; this.el.hidden = !on; $("#askdiv").hidden = !on;
    $("#askbtn").classList.toggle("on", on);
    try { localStorage.setItem("ruppell.ask", on ? "open" : "closed"); } catch (e) { /* storage refused */ }
    if (on) { this.syncChips(true); $("#ask-q").focus(); }
  }

  // -- what goes with a question --------------------------------------------------------------------
  attachable() {
    const v = this.v, out = [];
    if (v.range) out.push({ key: "range", label: `range · ${fmtNs(v.range[1] - v.range[0])}`, ctx: { range: { t0: Math.round(v.range[0]), t1: Math.round(v.range[1]) } } });
    const st = v.drawer ? v.drawer.markedStep : null;
    if (st !== null && st !== undefined) out.push({ key: "step", label: `step ${st}`, ctx: { step: st } });
    if (v.sel) {
      const d = v.cardCache.get(`${v.sel.proc}:${v.sel.k}:${v.sel.i}`) || {};
      const name = String(d.short || d.name || "");
      out.push({ key: "sel", label: name ? (name.length > 28 ? name.slice(0, 27) + "…" : name) : "the selected slice",
        ctx: { selected: { proc: v.sel.proc, kind: { k: "kernel", a: "api call", o: "cpu op", r: "range", c: "copy" }[v.sel.k] || v.sel.k, i: v.sel.i, name: name || undefined } } });
    }
    if (v.markers && v.markers.focus !== null) {
      const m = v.markers.byId(v.markers.focus);
      if (m) out.push({ key: "marker", label: `marker · ${m.label.length > 22 ? m.label.slice(0, 21) + "…" : m.label}`, ctx: { marker: m } });
    }
    return out;
  }
  context() {
    const v = this.v, ctx = {};
    const i0 = v.stepAt(v.t0), i1 = v.stepAt(v.t1), es = v.engineSteps;
    ctx.view = { t0: Math.round(v.t0), t1: Math.round(v.t1), steps: i1 !== null ? [es[i0 === null ? 0 : i0].step, es[i1].step] : null,
      collapsed: [...v.collapsed], tab: v.drawer ? v.drawer.tab : null };
    for (const a of this.attachable()) if (!this.drop.has(a.key)) Object.assign(ctx, a.ctx);
    return ctx;
  }
  syncChips(force) {
    if (!this.open) return;
    const at = this.attachable(), key = at.map((a) => a.key + a.label).join("|") + [...this.drop].join(",") + this.shot;
    if (!force && key === this.chipKey) return;
    this.chipKey = key;
    const el = $("#ask-chips");
    if (!el) return;
    const on = at.filter((a) => !this.drop.has(a.key)), off = at.filter((a) => this.drop.has(a.key));
    el.innerHTML = `<span class="chip"><span class="k">view</span>${fmtNs(this.v.t1 - this.v.t0)}</span>` +
      on.map((a) => `<span class="chip">${esc(a.label)}<button class="rm" data-drop="${a.key}" title="Leave it out">×</button></span>`).join("") +
      off.map((a) => `<button class="chip add" data-add="${a.key}">+ ${esc(a.label)}</button>`).join("") +
      `<button class="chip add${this.shot ? " on" : ""}" data-shot="1" title="Send a picture of the timeline with the question">${this.shot ? "picture ✓" : "+ picture"}</button>`;
  }

  // -- the panel ----------------------------------------------------------------------------------
  render() {
    const s = this.status || {};
    this.el.innerHTML = `
      <div class="ask-h">
        <div class="t"><b>Ask</b><span class="model">${esc(s.model || "")}</span><span class="sp"></span>
          <button class="btn sm" id="ask-clear" title="Start a new conversation">Clear</button><button class="xbtn" id="ask-close" title="Close (Q)" aria-label="Close">×</button></div>
        <div class="note">Answers come from ${esc(s.backend || "Claude")}. Your questions, what they attach and what the agent reads from this run go to ${esc(s.sends_to || "Anthropic")}.</div>
      </div>
      <div class="convo" id="ask-convo"></div>
      <div class="composer">
        <div class="chips" id="ask-chips"></div>
        <textarea id="ask-q" rows="2" placeholder="Ask about the run, or what is selected…"></textarea>
        <div class="crow"><span class="small"><span class="kbd">Enter</span> asks · <span class="kbd">Shift+Enter</span> new line</span><button class="btn primary" id="ask-send">Ask</button></div>
      </div>`;
    this.el.onclick = (e) => this.click(e);
    $("#ask-q").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); this.send(); }
      else if (e.key === "Escape") { e.target.blur(); }
    });
    this.renderConvo(); this.syncChips(true);
  }
  click(e) {
    const t = e.target.closest("button, a.ref, [data-ex]");
    if (!t) return;
    if (t.classList.contains("ref")) { e.preventDefault(); return this.go(t.dataset.ref); }
    if (t.id === "ask-close") return this.toggle(false);
    if (t.id === "ask-send") return this.send();
    if (t.id === "ask-clear") return this.clear();
    if (t.dataset.drop) { this.drop.add(t.dataset.drop); return this.syncChips(true); }
    if (t.dataset.add) { this.drop.delete(t.dataset.add); return this.syncChips(true); }
    if (t.dataset.shot) { this.shot = !this.shot; return this.syncChips(true); }
    if (t.dataset.ex !== undefined) { $("#ask-q").value = EXAMPLES[+t.dataset.ex]; $("#ask-q").focus(); }
    if (t.dataset.keep) return t.dataset.keep === "*" ? this.keepAll(t.dataset.turn) : this.keep(t.dataset.keep);
    if (t.dataset.dismiss) return this.dismiss(t.dataset.dismiss);
    if (t.dataset.kept) return this.v.markers.focusOn(+t.dataset.kept);
  }
  clear() {
    if (this.busy) return;
    if (this.conv) fetch("/api/agent/forget", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ conversation: this.conv }) }).catch(() => {});
    this.conv = null; this.turns = []; this.props.clear(); this.seen = {}; this.fate = {}; this.syncProps(); this.renderConvo();
  }

  // -- the agent's markers ------------------------------------------------------------------------
  syncProps() { this.v.markers.setProposed([...this.props.values()]); }
  async post(path, body) {
    const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const d = await r.json().catch(() => ({ error: `${r.status} ${r.statusText}` }));
    d.status = r.status;
    return d;
  }
  async keep(pid) {
    const d = await this.post("/api/agent/keep", { conversation: this.conv, id: pid });
    if (d.error) {
      this.v.status(`keep ${pid}: ${d.error}`);
      if (d.status === 404) { this.props.delete(pid); this.syncProps(); this.renderConvo(); }
      return;
    }
    this.props.delete(pid); this.fate[pid] = { state: "kept", id: d.marker.id };
    this.syncProps();
    await this.v.markers.load();
    this.renderConvo();
  }
  async keepAll(ti) { for (const pid of (this.turns[+ti] || {}).marks || []) if (this.props.has(pid)) await this.keep(pid); }
  async dismiss(pid) {
    const d = await this.post("/api/agent/dismiss", { conversation: this.conv, id: pid });
    if (d.error && d.status !== 404) { this.v.status(`dismiss ${pid}: ${d.error}`); return; }
    this.props.delete(pid); this.fate[pid] = { state: "dismissed" };
    this.syncProps(); this.renderConvo();
  }
  propBox(t, ti) {
    const pending = t.marks.filter((p) => this.props.has(p));
    const row = (pid) => {
      const m = this.props.get(pid) || this.seen[pid] || { label: pid }, f = this.fate[pid];
      const where = m.t0 !== undefined ? `${this.v.markers.where(m)} · ${fmtNs(m.t0)}${m.kind === "range" ? ` · ${fmtNs(m.t1 - m.t0)}` : ""}` : "";
      const act = this.props.has(pid)
        ? `<button class="btn sm primary" data-keep="${esc(pid)}">Keep</button><button class="btn sm" data-dismiss="${esc(pid)}">Dismiss</button>`
        : f && f.state === "kept" ? `<button class="btn sm" data-kept="${f.id}">Kept · marker ${f.id}</button>`
        : `<span class="st">${f && f.state === "withdrawn" ? "Withdrawn" : "Dismissed"}</span>`;
      return `<div class="prop${f && f.state !== "kept" ? " gone" : ""}">${markerGlyph({ author: "agent" })}<span class="lab">${esc(m.label)}</span>` +
        `<span class="act">${act}</span><span class="sub">${where}</span></div>`;
    };
    return `<div class="props"><div class="props-h"><b>Markers proposed</b>${pending.length > 1 ? `<button class="btn sm" data-keep="*" data-turn="${ti}">Keep all</button>` : ""}</div>` +
      `${t.marks.map(row).join("")}<p class="small">Kept markers go in the run, for everyone who opens it.</p></div>`;
  }
  schedule() { if (!this.frame) this.frame = requestAnimationFrame(() => { this.frame = 0; this.renderConvo(); }); }
  renderConvo() {
    const el = $("#ask-convo");
    if (!el) return;
    const atEnd = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
    if (!this.turns.length) {
      el.innerHTML = `<p class="empty">Ask about this run: where its time goes, why a step is slow, what a kernel is. To ask about part of it, select a range, a step, a kernel or a marker first: it goes with the question.</p>
        <div class="examples">${EXAMPLES.map((x, i) => `<button class="chip add" data-ex="${i}">${esc(x)}</button>`).join("")}</div>`;
      return;
    }
    el.innerHTML = this.turns.map((t, ti) => t.role === "you" ? `
      <div class="turn you"><div class="who">You</div><div class="q">${esc(t.q)}</div>
        ${t.chips.length || t.shot ? `<div class="chips">${t.chips.map((c) => `<span class="chip">${esc(c)}</span>`).join("")}${t.shot ? `<span class="chip"><span class="k">picture</span><img src="${t.shot}" alt="the timeline sent with the question"></span>` : ""}</div>` : ""}
      </div>` : `
      <div class="turn agent"><div class="who">Claude</div>
        ${t.tools.length ? `<details class="tools" data-t="${ti}"${t.openTools ? " open" : ""}><summary>Looked at ${t.tools.length} thing${t.tools.length > 1 ? "s" : ""} <span class="names">${esc(t.tools.map((x) => x.name).join(", "))}</span></summary><ol>${t.tools.map((x) => `
          <li class="${x.ok === false ? "bad" : ""}"><code>${esc(x.name)}</code> <span class="args">${esc(this.args(x.input))}</span>${x.summary !== undefined ? `<br>${esc(x.summary)}${x.ms !== undefined ? ` · ${x.ms} ms` : ""}` : " …"}</li>`).join("")}</ol></details>` : ""}
        ${t.text ? `<div class="answer">${md(t.text)}</div>` : ""}
        ${t.marks && t.marks.length ? this.propBox(t, ti) : ""}
        ${t.status ? `<p class="working">${esc(t.status)}…</p>` : ""}
        ${t.notice ? `<p class="small">${esc(t.notice)}</p>` : ""}
        ${t.error ? `<p class="warn">${esc(t.error)}</p>` : ""}
        ${t.usage ? `<div class="meta">${t.tools.length} tool call${t.tools.length === 1 ? "" : "s"} · ${t.secs} s · ${(t.usage.input / 1000).toFixed(1)}k in (${(t.usage.cache_read / 1000).toFixed(1)}k cached) · ${(t.usage.output / 1000).toFixed(1)}k out</div>` : ""}
      </div>`).join("");
    for (const d of el.querySelectorAll("details.tools")) d.ontoggle = () => { const t = this.turns[+d.dataset.t]; if (t) t.openTools = d.open; };
    if (atEnd) el.scrollTop = el.scrollHeight;
  }
  args(input) {
    if (!input) return "";
    const s = Object.entries(input).map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`).join(" ");
    return s.length > 90 ? s.slice(0, 89) + "…" : s;
  }

  // -- asking ---------------------------------------------------------------------------------------
  async send() {
    const box = $("#ask-q"), q = box.value.trim();
    if (!q || this.busy) return;
    const ctx = this.context(), chips = this.attachable().filter((a) => !this.drop.has(a.key)).map((a) => a.label);
    let shot = null;
    if (this.shot) { try { shot = this.capture(); } catch (e) { shot = null; } }
    this.turns.push({ role: "you", q, chips, shot: shot ? shot.url : null });
    const turn = { role: "agent", tools: [], text: "", status: "thinking" };
    this.turns.push(turn);
    box.value = ""; this.shot = false; this.busy = true;
    this.renderConvo(); this.syncChips(true);
    try {
      const r = await fetch("/api/agent", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ conversation: this.conv, question: q, context: ctx, screenshot: shot ? shot.b64 : undefined }) });
      if (!r.ok || !r.body) { const d = await r.json().catch(() => ({})); turn.error = d.error || `${r.status} ${r.statusText}`; return; }
      await this.read(r.body, turn);
    } catch (e) {
      turn.error = `The answer stopped: ${e.message || e}`;
    } finally {
      this.busy = false; turn.status = ""; this.renderConvo();
    }
  }
  async read(body, turn) {
    const reader = body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let k;
      while ((k = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, k); buf = buf.slice(k + 2);
        let ev = "message", data = "";
        for (const line of chunk.split("\n")) {
          if (line.startsWith("event: ")) ev = line.slice(7);
          else if (line.startsWith("data: ")) data += line.slice(6);
        }
        let d = {};
        try { d = data ? JSON.parse(data) : {}; } catch (e) { continue; }
        this.on(ev, d, turn);
      }
    }
  }
  on(ev, d, turn) {
    if (ev === "start") this.conv = d.conversation;
    else if (ev === "thinking") turn.status = "thinking";
    else if (ev === "text") { turn.status = ""; turn.text += d.text; }
    else if (ev === "tool_start") turn.status = `reading: ${d.name}`;
    else if (ev === "tool") {
      const x = turn.tools.find((t) => t.id === d.id);
      if (x) Object.assign(x, d); else turn.tools.push({ ...d });
      turn.status = `reading: ${d.name}`;
      if (turn.text && !/\n$/.test(turn.text)) turn.text += "\n\n";
    }
    else if (ev === "tool_done") { const x = turn.tools.find((t) => t.id === d.id); if (x) Object.assign(x, d); turn.status = "thinking"; }
    else if (ev === "screenshot") { turn.status = "drawing a picture of the timeline"; this.answerShot(d); }
    else if (ev === "marker") {
      if (d.action === "proposed" || d.action === "updated") {
        this.props.set(d.marker.id, d.marker); this.seen[d.marker.id] = d.marker;
        turn.marks = turn.marks || [];
        if (!turn.marks.includes(d.marker.id)) turn.marks.push(d.marker.id);
        this.syncProps();
      } else if (d.action === "removed") { this.props.delete(d.id); this.fate[d.id] = { state: "withdrawn" }; this.syncProps(); }
      else this.v.markers.load();
    }
    else if (ev === "notice") turn.notice = d.message;
    else if (ev === "error") { turn.error = d.message; turn.status = ""; }
    else if (ev === "done") { turn.usage = d.usage; turn.secs = d.seconds; turn.status = ""; }
    this.schedule();
  }

  // -- pictures of the timeline -----------------------------------------------------------------
  // the row names, the ruler with its marker lane, and the visible rows, as drawn; a range is cut out of
  // the view when it lies in it (the agent cannot move the view)
  capture(t0, t1) {
    const v = this.v, W = v.W, H = v.H, RH = v.rulerH, NW = NAMES_W(), dpr = window.devicePixelRatio || 1;
    let x0 = 0, x1 = W, note = "The timeline as the person sees it: row names, the ruler and marker lane, the visible rows.";
    if (t0 !== undefined && t1 !== undefined && t0 !== null && t1 !== null) {
      const a = v.x(t0), b = v.x(t1);
      if (b <= 0 || a >= W || b <= a) note = "The range asked for is outside the person's view, which you cannot move; this is their whole view. Link the range so they can go there.";
      else { x0 = Math.max(0, Math.floor(a)); x1 = Math.min(W, Math.ceil(b)); note = `The range asked for, as drawn${x0 === 0 || x1 === W ? " (cut at the edge of the view)" : ""}, with the row names.`; }
    }
    const cw = NW + (x1 - x0), ch = RH + H, scale = Math.min(1, 1568 / Math.max(cw, ch));
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(cw * scale)); c.height = Math.max(1, Math.round(ch * scale));
    const g = c.getContext("2d");
    g.scale(scale, scale);
    g.fillStyle = pal["--raised"]; g.fillRect(0, 0, NW, ch);
    g.font = "11px " + v.font();
    const top = v.scroller.scrollTop;
    for (const r of v.rows) {
      const y = RH + r.y - top;
      if (y + r.h < RH || y > ch) continue;
      g.save(); g.beginPath(); g.rect(0, RH, NW - 2, ch - RH); g.clip();
      if (r.kind === "group") { g.fillStyle = pal["--sunk"]; g.fillRect(0, y, NW, r.h); }
      g.fillStyle = r.kind === "group" ? pal["--ink"] : pal["--ink-2"];
      g.fillText(r.label, r.kind === "group" ? 8 : 22, y + r.h / 2 + 4, NW - 30);
      g.restore();
    }
    g.fillStyle = pal["--ink"]; g.fillText("markers", 8, RH - v.markers.laneH / 2 + 4);
    g.drawImage(v.ruler, x0 * dpr, 0, (x1 - x0) * dpr, RH * dpr, NW, 0, x1 - x0, RH);
    g.drawImage(v.cv, x0 * dpr, 0, (x1 - x0) * dpr, H * dpr, NW, RH, x1 - x0, H);
    const url = c.toDataURL("image/png");
    return { url, b64: url.slice(url.indexOf(",") + 1), note: note + ` View: ${fmtNs(v.t0)} to ${fmtNs(v.t1)}.` };
  }
  async answerShot(d) {
    let body;
    try { const c = this.capture(d.t0, d.t1); body = { id: d.id, png: c.b64, note: c.note }; }
    catch (e) { body = { id: d.id, png: null, note: `the page could not draw it: ${e.message || e}` }; }
    await fetch("/api/agent/screenshot", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).catch(() => {});
  }

  // -- links in answers ---------------------------------------------------------------------------
  async go(ref) {
    const v = this.v;
    let u;
    try { u = new URL(ref); } catch (e) { return; }
    const [kind, ...rest] = u.pathname.split("/").map(decodeURIComponent), proc = u.searchParams.get("proc");
    const show = (p) => { if (!p || !v.idx.metas[p]) return; if (v.collapsed.delete(p)) v.relayout(); const r = v.rows.find((x) => x.proc === p && x.kind === "group"); if (r) v.scroller.scrollTop = r.y; };
    if (kind === "step") { v.gotoStep(+rest[0], proc || undefined); return; }
    if (kind === "range") {
      const m = (rest[0] || "").match(/^(-?\d+)-(-?\d+)$/);
      if (!m) return;
      const a = +m[1], b = +m[2];
      v.range = [Math.min(a, b), Math.max(a, b)]; v.fit(v.range[0], v.range[1], 0.15); v.rangeSelected(true); show(proc);
      return;
    }
    if (kind === "kernel") {
      const p = rest[0], i = +rest[1];
      if (!v.idx.metas[p]) return;
      show(p);
      await v.select(p, "k", i);
      if (v.selSpan) v.fit(v.selSpan[0], v.selSpan[1], 2);
      return;
    }
    if (kind === "marker") {
      const id = rest[0], f = this.fate[id];
      if (f && f.id) v.markers.focusOn(f.id);
      else if (this.props.has(id)) v.markers.focusOn(id);
      else if (/^\d+$/.test(id)) v.markers.focusOn(+id);
      else v.status(f ? `that marker was ${f.state}` : "that marker is not here any more");
      return;
    }
    if (kind === "finding") { v.drawer.findings.cur = rest[0]; v.drawer.show("findings"); return; }
    if (kind === "tab") v.drawer.show(rest[0]);
  }
}
