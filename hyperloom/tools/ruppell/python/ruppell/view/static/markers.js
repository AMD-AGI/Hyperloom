// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// Markers: notes on the timeline, kept with the run (RUN/view/markers.json, server markers.py) and shared
// by everyone who opens it. A lane under the ruler; a line, a pair of lines or an outline across the tracks;
// the editor (M, or a right-click on a slice); and the Markers tab. People's markers are solid, the agent's
// dashed: ink either way, so they never compete with the kernels' colours.
import { $, api, esc, fmtNs, pal } from "./util.js";

const LANE_ROW = 15;
const POLL_MS = 10000;

async function call(method, path, body) {
  const r = await fetch(path, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined });
  let d;
  try { d = await r.json(); } catch (e) { d = { error: `${r.status} ${r.statusText}` }; }
  d.status = r.status;
  return d;
}
const line = (g, x0, y0, x1, y1) => { g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); };
const when = (iso) => {
  const d = new Date(iso);
  return isNaN(d) ? "" : d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
};
export const markerGlyph = (m) => m.author === "agent"
  ? `<svg class="mk-g" viewBox="0 0 12 12" aria-label="the agent's marker"><path d="M2 1.5h8v5.5l-4 3.8-4-3.8z" fill="none" stroke="currentColor" stroke-width="1.3" stroke-dasharray="2.2 1.6"/></svg>`
  : `<svg class="mk-g" viewBox="0 0 12 12" aria-label="a marker"><path d="M2 1.5h8v5.5l-4 3.8-4-3.8z" fill="currentColor"/></svg>`;

export class Markers {
  constructor(view) {
    this.v = view; this.list = []; this.version = null; this.saved = true; this.unsaved = null; this.who = "";
    this.focus = null; this.filter = "all"; this.hits = []; this.editing = null; this.confirm = null; this.loaded = false;
    this.proposed = [];   // the agent's proposals (ask.js): drawn faint, kept or dismissed by the person
    setInterval(() => { if (!document.hidden) this.load(true); }, POLL_MS);
  }
  // two rows once the run has markers, so overlapping ones keep their labels; one for the hint before that
  get laneH() { return (this.list.length || this.proposed.length ? 2 : 1) * LANE_ROW + 3; }
  byId(id) { return this.list.find((m) => m.id === id) || this.proposed.find((m) => m.id === id); }
  setProposed(ms) {
    const lane = this.laneH;
    this.proposed = ms;
    if (this.focus !== null && !this.byId(this.focus)) this.focus = null;
    if (this.laneH !== lane) this.v.relayout(); else this.v.draw();
    if (this.v.drawer && this.v.drawer.tab === "markers") this.render();
  }

  async load(poll) {
    const d = await call("GET", "/api/markers" + (poll && this.version !== null ? `?since=${this.version}` : ""));
    if (d.error || d.unchanged) return;
    const lane = this.laneH, first = !this.loaded;
    this.list = d.markers || []; this.version = d.version; this.saved = d.saved !== false; this.unsaved = d.unsaved || null; this.who = d.who || "";
    this.loaded = true;
    if (this.focus !== null && !this.byId(this.focus)) this.focus = null;
    this.count();
    if (this.laneH !== lane) this.v.relayout(); else this.v.draw();
    if (this.v.drawer && this.v.drawer.tab === "markers") this.render();
    // a link to the view can name a marker (#...&mk=3): select it, and fit it when the link names no view
    if (first && this.v._mk != null && this.byId(this.v._mk)) this.focusOn(this.v._mk, !this.v._hashView);
  }
  count() {
    const n = this.list.length, el = $("#mk-count");
    if (el) { el.textContent = n; el.hidden = !n; }
    const lab = $("#lanelabel");
    if (lab) lab.innerHTML = `markers <span class="n">${n ? n : '<span class="kbd">M</span> adds one'}</span>`;
  }
  pad(h) {
    const p = $("#rulerpad"), lab = $("#lanelabel");
    if (p) p.style.height = h + "px";
    if (lab) lab.style.height = this.laneH + "px";
  }

  // -- drawing ------------------------------------------------------------------------------------
  drawn() {
    const e = this.editing, all = [...this.list, ...this.proposed];
    return e && !e.m.id ? [...all, { ...e.m, ...e.scope(), preview: true }] : all;
  }
  // where a marker reaches across the tracks: every row, or its process's rows, or its track's row
  // (the process's group row when that track is folded or the process collapsed)
  span(m, top) {
    if (!m.proc) return [0, this.v.H];
    let rs = this.v.rows.filter((r) => r.proc === m.proc && !(r.pin && this.v.pinned.has(r.pin) && r.y < 0));
    if (m.track != null) { const t = rs.filter((r) => r.track === m.track && r.kind !== "group"); rs = t.length ? t : rs.filter((r) => r.kind === "group"); }
    if (!rs.length) return null;
    return [Math.min(...rs.map((r) => r.y)) - top, Math.max(...rs.map((r) => r.y + r.h)) - top];
  }
  drawAcross(g, top) {
    const v = this.v;
    for (const m of this.drawn()) {
      if (m.t1 < v.t0 || m.t0 > v.t1) continue;
      const s = this.span(m, top);
      if (!s) continue;
      const [ya, yb] = s, on = m.id === this.focus;
      g.save();
      g.strokeStyle = pal["--ink"]; g.lineWidth = on ? 2 : 1; g.globalAlpha = m.preview || m.state === "proposed" ? 0.5 : on ? 0.95 : 0.7;
      g.setLineDash(m.author === "agent" ? [4, 3] : []);
      const x0 = Math.round(v.x(m.t0)) + 0.5, x1 = Math.round(v.x(m.t1)) - 0.5;
      if (on && m.kind === "range") { g.fillStyle = pal["--wash"]; g.fillRect(x0, ya, x1 - x0, yb - ya); }
      if (m.kind === "point") line(g, x0, ya, x0, yb);
      else if (!m.proc) { line(g, x0, ya, x0, yb); line(g, x1, ya, x1, yb); }
      else g.strokeRect(x0, ya + 0.5, Math.max(x1 - x0, 1), yb - ya - 1);
      g.restore();
    }
  }
  drawLane(g, y0) {
    const v = this.v, W = v.W, H = this.laneH, rows = this.list.length ? 2 : 1;
    g.fillStyle = pal["--raised"]; g.fillRect(0, y0, W, H);
    g.fillStyle = pal["--grid"]; g.fillRect(0, y0, W, 1); g.fillRect(0, y0 + H - 1, W, 1);
    g.font = "500 10.5px " + v.font();
    this.hits = [];
    const end = [-1e9, -1e9];
    const vis = this.drawn().filter((m) => m.t1 >= v.t0 && m.t0 <= v.t1).sort((a, b) => a.t0 - b.t0 || (a.id || 1e9) - (b.id || 1e9));
    for (const m of vis) {
      const x0 = v.x(m.t0), x1 = m.kind === "point" ? x0 : v.x(m.t1), lx = m.kind === "point" ? x0 + 8 : Math.max(x0, 0) + 5;
      const lw = g.measureText(m.label || "new marker").width;
      // pack: the first row this marker clears, else the row that ends first
      let k = 0;
      if (rows > 1 && x0 <= end[0]) k = x0 > end[1] ? 1 : end[0] <= end[1] ? 0 : 1;
      end[k] = Math.max(x1, lx + lw) + 8;
      const top = y0 + 3 + k * LANE_ROW, on = m.id === this.focus;
      g.save();
      g.globalAlpha = m.preview || m.state === "proposed" ? 0.5 : 1;
      g.strokeStyle = g.fillStyle = pal["--ink"]; g.lineWidth = on ? 2 : 1.5;
      g.setLineDash(m.author === "agent" ? [3, 2] : []);
      if (m.kind === "point") {
        g.beginPath(); g.moveTo(x0 - 4, top); g.lineTo(x0 + 4, top); g.lineTo(x0 + 4, top + 6); g.lineTo(x0, top + 10); g.lineTo(x0 - 4, top + 6); g.closePath();
        if (m.author === "agent") g.stroke(); else g.fill();
      } else {
        const a = Math.round(x0) + 0.5, b = Math.max(Math.round(x1) - 0.5, a + 1);
        g.beginPath(); g.moveTo(a, top + 7); g.lineTo(a, top + 0.5); g.lineTo(b, top + 0.5); g.lineTo(b, top + 7); g.stroke();
      }
      g.setLineDash([]);
      g.font = (on ? "600" : "500") + " 10.5px " + v.font();
      g.fillText(m.label || "new marker", lx, top + 11);
      g.restore();
      if (!m.preview) this.hits.push({ id: m.id, x0: Math.min(x0, lx) - 5, x1: Math.max(x1, lx + lw) + 2, y0: top - 2, y1: top + LANE_ROW });
    }
    if (!this.list.length && !this.proposed.length && !this.editing) {
      g.fillStyle = pal["--muted"]; g.font = "10.5px " + v.font();
      g.fillText("Select a range or point at the timeline and press M to mark it; right-click a slice to mark that.", 8, y0 + 12);
    }
  }
  hit(x, y) {
    for (let i = this.hits.length - 1; i >= 0; i--) { const h = this.hits[i]; if (x >= h.x0 && x <= h.x1 && y >= h.y0 && y <= h.y1) return h.id; }
    return null;
  }

  // -- the card on hover --------------------------------------------------------------------------
  where(m) {
    if (!m.proc) return "every rank";
    const meta = this.v.idx.metas[m.proc];
    if (!meta) return esc(m.proc);
    const rank = meta.label.replace(/ \(.*\)$/, "");
    return m.track != null && meta.tracks[m.track] ? `${esc(rank)} · ${esc(meta.tracks[m.track].label)}` : esc(rank);
  }
  // the step a marker is on: the one under its middle (a range from a rank's step start can begin just before the table's)
  stepOf(m) { const i = this.v.stepAt(m.kind === "range" ? (m.t0 + m.t1) / 2 : m.t0); return i === null ? null : this.v.engineSteps[i].step; }
  card(id, ev) {
    const m = this.byId(id), card = $("#card");
    if (!m) return this.v.hideCard();
    const st = this.stepOf(m);
    const kv = [[m.kind === "point" ? "at" : "range", m.kind === "point" ? fmtNs(m.t0) : `${fmtNs(m.t0)} · ${fmtNs(m.t1 - m.t0)}`],
      ["on", this.where(m)], ...(st !== null ? [["step", st]] : []),
      ["by", `${m.state === "proposed" ? "the agent, proposed for " : ""}${esc(m.by)}${m.author === "agent" && m.state !== "proposed" ? " (the agent)" : ""}${m.edited_by ? `, edited by ${esc(m.edited_by)}` : ""} · ${when(m.updated)}`]];
    card.innerHTML = `<h4>${esc(m.label)}</h4><div class="kv">${kv.map(([a, b]) => `<div>${a}</div><div>${b}</div>`).join("")}</div>` +
      (m.note ? `<div class="mk-note">${esc(m.note)}</div>` : "") +
      `<div class="foot">${m.state === "proposed" ? "proposed by the agent: keep or dismiss it in its answer or the Markers tab" : "click to select · double-click to edit"}</div>`;
    card.hidden = false;
    const cw = card.offsetWidth, ch = card.offsetHeight;
    let x = ev.clientX + 16, y = ev.clientY + 14;
    if (x + cw > window.innerWidth - 8) x = ev.clientX - cw - 16;
    if (y + ch > window.innerHeight - 8) y = Math.max(8, window.innerHeight - ch - 8);
    card.style.left = Math.max(8, x) + "px"; card.style.top = y + "px";
  }

  // -- selecting ----------------------------------------------------------------------------------
  focusOn(id, fit = true) {
    const m = this.byId(id), v = this.v;
    if (!m) return;
    this.focus = id; this.confirm = null;
    if (fit) {
      if (m.kind === "range") v.fit(m.t0, m.t1, 0.25);
      else { const sp = v.t1 - v.t0; v.setView(m.t0 - sp / 2, m.t0 + sp / 2); }
    }
    if (m.proc) {
      const r = v.rows.find((x) => x.proc === m.proc && x.kind === "group"), top = v.scroller.scrollTop;
      if (r && (r.y < top || r.y > top + v.H - 40)) v.scroller.scrollTop = r.y;
    }
    v.toHash(); v.draw();
    if (v.drawer.tab === "markers") this.render(); else v.drawer.show("markers");
  }

  // -- the editor ---------------------------------------------------------------------------------
  // M: the selected range, else the point under the cursor (the centre of the view when the cursor is not
  // on the timeline). Every rank by default; the rank and row under the cursor are offered.
  newAt() {
    const v = this.v;
    const row = v.mouse ? (v.hitAt(v.mouse.x, v.mouse.y) || {}).row : null;
    const cand = row && row.proc ? { proc: row.proc, track: row.track !== undefined && row.kind !== "group" ? row.track : null } : {};
    if (v.range) this.open({ kind: "range", t0: Math.round(v.range[0]), t1: Math.round(v.range[1]), label: "", note: "" }, cand);
    else {
      const t = Math.round(v.t(v.mouse ? v.mouse.x : v.W / 2));
      this.open({ kind: "point", t0: t, t1: t, label: "", note: "" }, cand);
    }
  }
  // a right-click on a slice: its time, on its rank and row, labelled with its name
  async markSlice(row, k, i) {
    const d = await api(`/api/slice?p=${row.proc}&k=${k}&i=${i}`);
    if (!d || d.error) return;
    const track = row.kind !== "group" ? row.track : null, name = String(d.short || d.name || "");
    this.open({ kind: "range", t0: d.start, t1: d.end, label: name.length > 80 ? name.slice(0, 79) + "…" : name, note: "", proc: row.proc, track },
      { proc: row.proc, track });
  }
  edit(id) { const m = this.byId(id); if (m && m.state !== "proposed") this.open({ ...m }, { proc: m.proc, track: m.track }); }

  open(m, cand) {
    this.close();
    const v = this.v, proc = m.proc || cand.proc || null, track = m.track ?? cand.track ?? null;
    const meta = proc ? v.idx.metas[proc] : null, rank = meta ? meta.label.replace(/ \(.*\)$/, "") : null;
    const trackLabel = meta && track != null && meta.tracks[track] ? meta.tracks[track].label : null;
    const scope = m.proc ? (m.track != null ? "row" : "proc") : "all";
    const el = document.createElement("div");
    el.id = "medit"; el.className = "medit"; el.setAttribute("role", "dialog"); el.setAttribute("aria-label", m.id ? "Edit marker" : "New marker");
    const what = m.kind === "point" ? `point · ${fmtNs(m.t0)}` : `range · ${fmtNs(m.t1 - m.t0)} · from ${fmtNs(m.t0)}`;
    el.innerHTML = `
      <div class="mh"><b>${m.id ? "Marker" : "New marker"}</b><span class="small mono">${what}</span></div>
      <label class="mf">Label<input id="me-label" type="text" maxlength="200" value="${esc(m.label)}" placeholder="what happens here" autocomplete="off"></label>
      <label class="mf">Note <span class="small">markdown · Ctrl+Enter saves</span><textarea id="me-note" rows="3">${esc(m.note || "")}</textarea></label>
      <fieldset><legend>Applies to</legend>
        <label><input type="radio" name="me-scope" value="all" ${scope === "all" ? "checked" : ""}> every rank</label>
        ${rank ? `<label><input type="radio" name="me-scope" value="proc" ${scope === "proc" ? "checked" : ""}> ${esc(rank)}</label>` : ""}
        ${trackLabel ? `<label><input type="radio" name="me-scope" value="row" ${scope === "row" ? "checked" : ""}> ${esc(trackLabel)} only</label>` : ""}
      </fieldset>
      <p class="merr warn" hidden></p>
      <div class="mfoot"><span class="small">${this.saved ? "Kept with the run: everyone who opens it sees the marker." : `<span class="warn">Not saved:</span> ${esc(this.unsaved)}`}</span>
        <span>${m.id ? '<button class="btn" data-me="delete">Delete</button>' : ""}<button class="btn" data-me="cancel">Cancel</button><button class="btn primary" data-me="save">Save</button></span></div>`;
    $("#canvaswrap").appendChild(el);
    const pick = () => (el.querySelector('input[name="me-scope"]:checked') || {}).value || "all";
    this.editing = { m, el, scope: () => { const s = pick(); return { proc: s === "all" ? null : proc, track: s === "row" ? track : null }; } };
    const xc = (v.x(m.t0) + v.x(m.t1)) / 2;
    el.style.left = Math.max(8, Math.min(v.W - el.offsetWidth - 8, xc - el.offsetWidth / 2)) + "px";
    el.style.top = v.rulerH + 8 + "px";
    el.addEventListener("click", (e) => {
      const b = e.target.closest("[data-me]");
      if (!b) return;
      if (b.dataset.me === "save") this.save();
      else if (b.dataset.me === "cancel") this.close();
      else if (b.dataset.me === "delete") {
        if (b.dataset.sure) this.remove(this.byId(m.id) || m);
        else { b.dataset.sure = "1"; b.textContent = "Delete for everyone"; b.classList.add("danger"); }
      }
    });
    el.addEventListener("change", () => v.draw());
    el.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); this.close(); }
      else if (e.key === "Enter" && (e.target.tagName === "INPUT" || e.ctrlKey || e.metaKey)) { e.preventDefault(); e.stopPropagation(); this.save(); }
    });
    v.draw();
    $("#me-label").focus();
  }
  close() {
    if (!this.editing) return;
    this.editing.el.remove(); this.editing = null; this.v.draw();
  }
  err(s) { const p = this.editing && this.editing.el.querySelector(".merr"); if (p) { p.textContent = s; p.hidden = false; } }
  async save() {
    const e = this.editing;
    if (!e) return;
    const label = $("#me-label").value.trim(), note = $("#me-note").value;
    if (!label) return this.err("Give it a label: the lane shows it.");
    const body = { kind: e.m.kind, t0: e.m.t0, t1: e.m.t1, label, note: note || null, ...e.scope() };
    const d = e.m.id ? await call("PATCH", `/api/markers/${e.m.id}`, { ...body, rev: e.m.rev }) : await call("POST", "/api/markers", body);
    if (d.status === 409 && d.marker) {
      e.m = { ...d.marker };
      await this.load();
      return this.err(`${d.marker.edited_by || d.marker.by} saved it while you edited. Their version is loaded under this editor; Save again to replace it with yours.`);
    }
    if (d.error) return this.err(d.error);
    this.close();
    await this.load();
    this.focusOn(d.marker.id, false);
    if (!this.saved) this.v.status(this.unsaved);
  }
  async remove(m) {
    const d = await call("DELETE", `/api/markers/${m.id}` + (m.rev ? `?rev=${m.rev}` : ""));
    if (d.error) {
      if (this.editing) this.err(d.status === 409 ? `${d.marker.edited_by || d.marker.by} changed it since; it was not deleted.` : d.error);
      else this.v.status(d.error);
      await this.load();
      return;
    }
    if (this.focus === m.id) this.focus = null;
    this.confirm = null;
    this.close();
    await this.load();
    this.v.toHash();
  }

  // -- the Markers tab ----------------------------------------------------------------------------
  render() {
    const el = $("#tab-markers");
    if (!el) return;
    const v = this.v, L = this.list, P = this.proposed;
    const n = { all: L.length + P.length, user: L.filter((m) => m.author !== "agent").length, agent: L.filter((m) => m.author === "agent").length + P.length };
    if (this.filter === "agent" && !n.agent) this.filter = "all";
    const rows = [...P, ...L.slice().sort((a, b) => a.t0 - b.t0 || a.id - b.id)]
      .filter((m) => this.filter === "all" || (this.filter === "agent") === (m.author === "agent"));
    const fb = (k, label) => `<button data-mf="${k}" class="${this.filter === k ? "on" : ""}">${label} ${n[k]}</button>`;
    const acts = (m) => m.state === "proposed"
      ? `<button class="btn primary" data-mk="accept" data-id="${esc(m.id)}">Keep</button><button class="btn" data-mk="reject" data-id="${esc(m.id)}">Dismiss</button>`
      : this.confirm === m.id
      ? `<span class="small">Delete for everyone?</span><button class="btn danger" data-mk="delete" data-id="${m.id}">Delete</button><button class="btn" data-mk="keep" data-id="${m.id}">Keep</button>`
      : `<button class="btn" data-mk="edit" data-id="${m.id}">Edit</button><button class="btn" data-mk="ask" data-id="${m.id}">Delete</button>`;
    el.innerHTML = `
      <div class="toolbar">
        ${L.length ? `<span class="seg" role="group" aria-label="whose markers">${fb("all", "All")}${fb("user", "People")}${n.agent ? fb("agent", "Agent") : ""}</span>` : ""}
        <span class="small">${this.saved ? `Kept in <span class="mono">RUN/view/markers.json</span>: everyone who opens this run sees them.` : `<span class="warn">Not saved:</span> ${esc(this.unsaved)}`}</span>
        <button class="btn" data-mk="add" style="margin-left:auto">Add marker <span class="kbd">M</span></button>
      </div>
      ${rows.length ? `<table class="grid mk-table">
        <tr><th class="l"></th><th class="l">Label</th><th class="l">On</th><th>Start</th><th>Span</th><th>Step</th><th class="l">By</th><th class="l">Updated</th><th></th></tr>
        ${rows.map((m) => { const st = this.stepOf(m); return `<tr data-m="${esc(m.id)}" class="${m.id === this.focus ? "sel" : ""}${m.state === "proposed" ? " prop" : ""}">
          <td class="l">${markerGlyph(m)}</td>
          <td class="l mk-lab"><b>${esc(m.label)}</b>${m.state === "proposed" ? ' <span class="pill">proposed</span>' : ""}${m.note ? `<div class="mk-nt">${esc(m.note)}</div>` : ""}</td>
          <td class="l">${this.where(m)}</td><td class="m">${fmtNs(m.t0)}</td><td class="m">${m.kind === "point" ? "point" : fmtNs(m.t1 - m.t0)}</td>
          <td class="m">${st === null ? "" : st}</td>
          <td class="l">${m.state === "proposed" ? "the agent, for " : ""}${esc(m.by)}${m.author === "agent" && m.state !== "proposed" ? " (agent)" : ""}${m.edited_by ? `<div class="small">edited by ${esc(m.edited_by)}</div>` : ""}</td>
          <td class="l small">${when(m.updated)}</td><td class="mk-acts">${acts(m)}</td></tr>`; }).join("")}
      </table>` : `<p class="hint">${L.length ? "No markers of this kind." : `No markers yet. Select a range (Alt+drag, or drag on the ruler) or point at the timeline and press <span class="kbd">M</span>; or right-click a slice. Markers are kept with the run, for everyone who opens it.`}</p>`}`;
    el.onclick = (e) => {
      const f = e.target.closest("[data-mf]");
      if (f) { this.filter = f.dataset.mf; return this.render(); }
      const b = e.target.closest("[data-mk]");
      const idOf = (x) => (/^\d+$/.test(x || "") ? +x : x);
      if (b) {
        const id = idOf(b.dataset.id), a = b.dataset.mk;
        if (a === "add") return this.newAt();
        if (a === "accept") return v.ask && v.ask.keep(id);
        if (a === "reject") return v.ask && v.ask.dismiss(id);
        if (a === "edit") { this.focusOn(id); return this.edit(id); }
        if (a === "ask") { this.confirm = id; return this.render(); }
        if (a === "keep") { this.confirm = null; return this.render(); }
        if (a === "delete") return this.remove(this.byId(id));
        return;
      }
      const r = e.target.closest("tr[data-m]");
      if (r) this.focusOn(idOf(r.dataset.m));
    };
    el.ondblclick = (e) => { const r = e.target.closest("tr[data-m]"); if (r && !e.target.closest("button")) this.edit(/^\d+$/.test(r.dataset.m) ? +r.dataset.m : r.dataset.m); };
  }
}
