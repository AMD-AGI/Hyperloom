// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// ruppell view: the timeline.
// Plain ES modules, no build step.
import { $, api, fmtNs, fmtBytes, esc, pal, readPalette, catColor, kindColor, hashColor, hatch, LEGEND, legendKey, collLine, opArgs } from "./util.js";
import { Drawer } from "./drawer.js";
import { Markers } from "./markers.js";
import { Ask } from "./ask.js";

// /api/index arrives columnar (server_wire.py `wire`): rebuild the step rows, each rank's steps and
// scope classes the rest of the UI reads. Step fields and scope names come with /api/slice.
const undelta = (xs) => { let a = 0; return xs.map((d) => (a += d)); };
function expand(w) {
  if (!(w.wire >= 2)) return w;
  const S = w.steps, ids = undelta(S.step), starts = undelta(S.start);
  const at = (names, i) => (names && i >= 0 ? names[i] : null);
  const counted = new Set(S.counted || []);
  w.steps = ids.map((step, j) => ({
    step, start: starts[j], period_ns: S.period[j], kind: at(S.kinds, S.kind[j]), phase: at(S.phases, S.phase[j]),
    top: at(S.tops, S.top[j]), rows: S.rows[j], running: S.running[j], ctx_max: S.ctx_max[j], busy: S.busy[j], skew: S.skew[j],
    kernel_max: S.kernel_max[j], wait_max: S.wait_max[j], idle_max: S.idle_max ? S.idle_max[j] : 0,
    last: S.last ? at(S.lasts, S.last[j]) : null, counted: counted.has(step),
    comm_refused: S.refused[step] || null, host_blocks: S.host_blocks[step] || {},
  }));
  for (const m of Object.values(w.metas)) {
    const sids = undelta(m.scope_ids);
    m.scopes = Object.fromEntries(sids.map((id, j) => { const c = at(m.scope_classes, m.scope_cls[j]); return [id, { op: c, name: c }]; }));
    // a rank's step bounds come as offsets from the step table's row with the same id
    const byId = new Map(w.steps.map((s) => [s.step, s]));
    const ms = m.steps, mids = undelta(ms.step);
    m.steps = mids.map((step, j) => {
      const b = ms.rel[j] ? byId.get(step) : null;
      const start = (b ? b.start : 0) + ms.start[j], len = (b ? b.period_ns : 0) + ms.len[j];
      return { step, start, end: start + len, fields: { kind: at(ms.kinds, ms.kind[j]), phase: at(ms.phases, ms.phase[j]) } };
    });
  }
  return w;
}

const ROW_H = { group: 22, steps: 18, gpu: 28, host: 18, opslane: 12, rangelane: 13, copies: 14, fold: 16, off: 16, counter: 30 };
const DPR = window.devicePixelRatio || 1;
const RULER_BASE = 38; // the ruler's ticks; the marker lane is under them, and #names is offset by both (View.rulerH)
const K = { gpu: "k", host: "a", ops: "o", ranges: "r", copies: "c" };

class View {
  constructor() {
    this.idx = null; this.rows = []; this.tiles = new Map();
    this.t0 = 0; this.t1 = 1; this.sel = null; this.range = null; this.colorBy = "cat";
    this.hidden = new Set(); this.highlight = null; this.collapsed = new Set(); this.expanded = new Set(); this.pinned = new Set();
    this.history = []; this.hpos = -1; this.hover = null; this.selInfo = null; this.cardCache = new Map();
    this.cv = $("#tracks"); this.ctx = this.cv.getContext("2d");
    this.ruler = $("#ruler"); this.rctx = this.ruler.getContext("2d");
    this.ov = $("#overview"); this.octx = this.ov.getContext("2d");
    this.scroller = $("#scroller"); this.names = $("#names");
    this.overview = {}; this.frame = 0;
  }

  async load() {
    readPalette();
    this.idx = expand(await api("/api/index"));
    const run = this.idx.run_json || {};
    $("#runlabel").textContent = `${this.idx.run.split("/").slice(-2).join("/")} · ${this.idx.processes.length} ranks · ${this.idx.steps.length} steps` + (run.synthetic ? " · synthetic" : "");
    this.engineSteps = this.idx.steps.filter((s) => s.phase === "engine" || !s.phase).map((s) => ({ ...s, end: s.start + s.period_ns }));
    this.stepById = new Map(this.idx.steps.map((s) => [s.step, s]));
    // a run with many ranks opens with all but the first two collapsed to their busy strips
    this.idx.processes.forEach((p, i) => { if (i >= 2 && this.idx.processes.length > 2) this.collapsed.add(p.dir); });
    this.markers = new Markers(this);
    this.layout();
    this.legend();
    // open on the serving: a served run spends its first minutes (often most of its span) loading and capturing
    const es = this.engineSteps;
    if (!this.fromHash()) es.length ? this.fit(es[0].start, es[es.length - 1].end, 0.01) : this.setView(0, this.idx.t1 * 1.002, false);
    this.drawer = new Drawer(this);
    this.ask = new Ask(this);
    this.bind();
    this.resize();
    this.fetchOverview();
    this.markers.load();
  }
  get rulerH() { return RULER_BASE + (this.markers ? this.markers.laneH : 0); }

  // -- layout -----------------------------------------------------------------------------------
  compute(m) { const i = m.tracks.findIndex((t) => t.kind === "gpu" && t.compute); return i >= 0 ? i : m.tracks.findIndex((t) => t.kind === "gpu"); }
  layout() {
    const rows = []; let y = 0;
    const add = (r, h, gap = 2) => { rows.push({ ...r, y, h }); y += h + gap; };
    const trackRow = (p, m, t, i, prefix = "") => {
      const h = t.kind === "gpu" ? ROW_H.gpu : t.kind === "host" ? ROW_H.host : t.kind === "copies" ? ROW_H.copies : t.kind === "counter" ? ROW_H.counter :
        t.kind === "ranges" ? ROW_H.rangelane * Math.min(t.depth || 1, 4) : ROW_H.opslane * Math.min(t.depth || 1, 8);
      const share = (t.kind === "gpu" || t.kind === "copies") && t.ns !== undefined && m._gpuTotal ? `${(100 * t.ns / m._gpuTotal).toFixed(t.ns / m._gpuTotal < 0.01 ? 2 : 1)}%` :
        t.kind === "counter" ? t.unit || "" : "";
      add({ proc: p.dir, kind: t.kind, track: i, label: prefix + (t.kind === "counter" ? `counter · ${t.label}` : t.label), share, pin: p.dir + "/" + i }, h);
    };
    // pinned rows stay on top
    if (this.pinned.size) {
      for (const key of this.pinned) {
        const [pd, ti] = key.split("/"), m = this.idx.metas[pd];
        if (m && m.tracks[+ti]) trackRow({ dir: pd }, m, m.tracks[+ti], +ti, `${m.label.replace(/ \(.*\)$/, "")} · `);
      }
      y += 6;
    }
    for (const p of this.idx.processes) {
      const m = this.idx.metas[p.dir];
      const gpu = m.tracks.map((t, i) => [t, i]).filter(([t]) => t.kind === "gpu");
      m._gpuTotal = gpu.reduce((a, [t]) => a + (t.ns || 0), 0) || 1;
      const coll = this.collapsed.has(p.dir);
      add({ proc: p.dir, kind: "group", label: m.label, collapsed: coll, track: coll ? this.compute(m) : undefined }, ROW_H.group + (coll ? 2 : 0));
      if (coll) continue;
      add({ proc: p.dir, kind: "steps", label: "steps · kind, rows" }, ROW_H.steps);
      m.tracks.forEach((t, i) => { if (t.kind === "ranges") trackRow(p, m, t, i); });
      // a served model can have hundreds of streams, most with a handful of kernels: show the
      // compute stream and those with >= 0.5% of the kernel time (at most 8), fold the rest
      const shown = new Set(gpu.filter(([t]) => t.compute || (t.ns || 0) >= 0.005 * m._gpuTotal)
        .sort((a, b) => (b[0].compute - a[0].compute) || (b[0].ns || 0) - (a[0].ns || 0)).slice(0, 8).map(([, i]) => i));
      const minor = gpu.filter(([, i]) => !shown.has(i));
      gpu.filter(([, i]) => shown.has(i)).forEach(([t, i]) => trackRow(p, m, t, i));
      if (minor.length) {
        const open = this.expanded.has(p.dir);
        const ns = minor.reduce((a, [t]) => a + (t.ns || 0), 0);
        add({ proc: p.dir, kind: "fold", label: `${open ? "▾" : "▸"} ${minor.length} more streams`, share: `${(100 * ns / m._gpuTotal).toFixed(2)}%` }, ROW_H.fold);
        if (open) minor.forEach(([t, i]) => trackRow(p, m, t, i));
      }
      m.tracks.forEach((t, i) => { if (t.kind === "copies") trackRow(p, m, t, i); });
      m.tracks.forEach((t, i) => { if (t.kind === "counter") trackRow(p, m, t, i); });
      m.tracks.forEach((t, i) => { if (t.kind === "host") trackRow(p, m, t, i); });
      m.tracks.forEach((t, i) => { if (t.kind === "ops") trackRow(p, m, t, i); });
      const rec = m.recorded || {};
      if (rec.cpu_ops === false) add({ proc: p.dir, kind: "off", label: "CPU ops · not recorded", note: "not recorded: RUPPELL_CPU_OPS was off, so host time outside runtime calls cannot be named" }, ROW_H.off);
      y += 4;
    }
    this.rows = rows; this.totalH = y;
    this.names.innerHTML = "";
    for (const r of rows) {
      const d = document.createElement("div");
      d.className = "row" + (r.kind === "group" ? " group" + (r.collapsed ? " collapsed" : "") : "") + (r.kind === "fold" ? " fold" : "") +
        (r.kind === "off" ? " off" : "") + (r.pin && this.pinned.has(r.pin) ? " pinned" : "");
      d.style.top = r.y + this.rulerH + "px"; d.style.height = r.h + "px"; d.title = r.note || r.label;
      d.innerHTML = `<span>${esc(r.label)}</span>` + (r.share ? `<span class="sh">${r.share}</span>` : "") +
        (r.kind === "group" ? `<span class="peer" data-peer="${esc(r.proc)}"></span>` : "") +
        (r.pin && (r.kind === "gpu" || r.kind === "host") ? `<span class="pin" title="pin this row to the top">📌</span>` : "");
      if (r.kind === "group") d.onclick = () => { this.collapsed.has(r.proc) ? this.collapsed.delete(r.proc) : this.collapsed.add(r.proc); this.relayout(); };
      if (r.kind === "fold") d.onclick = () => { this.expanded.has(r.proc) ? this.expanded.delete(r.proc) : this.expanded.add(r.proc); this.relayout(); };
      const pin = d.querySelector(".pin");
      if (pin) pin.onclick = (e) => { e.stopPropagation(); this.pinned.has(r.pin) ? this.pinned.delete(r.pin) : this.pinned.add(r.pin); this.relayout(); };
      this.names.appendChild(d);
    }
    this.markPeers();
  }
  relayout() { this.layout(); this.resize(); this.fetchVisible(); }

  legend() {
    const el = $("#legend"); el.innerHTML = "";
    for (const [k, label] of LEGEND) {
      const s = document.createElement("span");
      s.innerHTML = `<i style="background:${catColor(k)}"></i>${label}`;
      s.className = this.hidden.has(k) ? "off" : "";
      s.title = "click: hide · hover: highlight";
      s.onclick = () => { this.hidden.has(k) ? this.hidden.delete(k) : this.hidden.add(k); this.legend(); this.draw(); };
      s.onmouseenter = () => { this.highlight = { cat: k }; this.draw(); };
      s.onmouseleave = () => { this.highlight = this.pinnedHighlight || null; this.draw(); };
      el.appendChild(s);
    }
  }

  resize() {
    const w = this.scroller.clientWidth, h = Math.max(this.scroller.clientHeight, 50);
    for (const [c, ww, hh] of [[this.cv, w, h], [this.ruler, w, this.rulerH], [this.ov, this.ov.clientWidth, 50]]) {
      c.width = ww * DPR; c.height = hh * DPR; c.style.width = ww + "px"; c.style.height = hh + "px";
      c.getContext("2d").setTransform(DPR, 0, 0, DPR, 0, 0);
    }
    this.cv.style.position = "sticky"; this.cv.style.top = "0";
    this.markers.pad(this.rulerH);
    let sp = $("#spacer");
    if (!sp) { sp = document.createElement("div"); sp.id = "spacer"; this.scroller.appendChild(sp); }
    sp.style.height = Math.max(0, this.totalH - h) + "px";
    this.W = w; this.H = h;
    this.ovCache = null;
    this.draw();
  }

  setTheme(t) {
    if (t === "system") delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = t;
    try { localStorage.setItem("ruppell.theme", t); } catch (e) { /* storage refused: the choice lasts this page */ }
    this.themeChanged();
  }
  themeChanged() {
    readPalette();
    const t = document.documentElement.dataset.theme || "system";
    document.querySelectorAll("#theme button").forEach((b) => b.classList.toggle("on", b.dataset.t === t));
    this.ovCache = null; this.legend(); this.draw();
    if (this.drawer) this.drawer.themeChanged();
  }

  // -- view and history -------------------------------------------------------------------------
  setView(t0, t1, push = true) {
    const span = Math.max(t1 - t0, 1000);
    const lo = -0.05 * this.idx.t1, hi = this.idx.t1 * 1.05;
    t0 = Math.max(lo, Math.min(t0, hi - span)); t1 = t0 + Math.min(span, hi - lo);
    this.t0 = t0; this.t1 = t1;
    if (push) this.push();
    this.schedule();
  }
  push() {
    this.history = this.history.slice(0, this.hpos + 1);
    const last = this.history[this.history.length - 1];
    if (!last || last[0] !== this.t0 || last[1] !== this.t1) this.history.push([this.t0, this.t1]);
    this.hpos = this.history.length - 1;
    this.toHash();
  }
  back(d) {
    const i = this.hpos + d;
    if (i < 0 || i >= this.history.length) return;
    this.hpos = i; [this.t0, this.t1] = this.history[i]; this.toHash(); this.schedule();
  }
  toHash() {
    clearTimeout(this._ht);
    this._ht = setTimeout(() => {
      const h = new URLSearchParams({ t0: Math.round(this.t0), t1: Math.round(this.t1), c: this.colorBy });
      if (this.sel) h.set("sel", `${this.sel.proc}:${this.sel.k}:${this.sel.i}`);
      if (this.range) h.set("r", this.range.map(Math.round).join(":"));
      if (this.drawer) h.set("tab", this.drawer.tab);
      if (this.collapsed.size) h.set("col", [...this.collapsed].join(","));
      if (this.pinned.size) h.set("pin", [...this.pinned].join(","));
      if (this.markers && this.markers.focus !== null) h.set("mk", this.markers.focus);
      history.replaceState(null, "", "#" + h.toString());
    }, 200);
  }
  fromHash() {
    const h = new URLSearchParams(location.hash.slice(1));
    if (h.get("c")) { this.colorBy = h.get("c"); $("#colorby").value = this.colorBy; }
    if (h.get("sel")) { const [proc, k, i] = h.get("sel").split(":"); this.sel = { proc, k, i: +i }; }
    if (h.get("r")) { const [a, b] = h.get("r").split(":").map(Number); this.range = [a, b]; }
    if (h.has("col")) { this.collapsed = new Set(h.get("col").split(",").filter(Boolean)); this.layout(); }
    if (h.get("pin")) { this.pinned = new Set(h.get("pin").split(",")); this.layout(); }
    this._tab = h.get("tab");
    this._mk = h.get("mk") ? +h.get("mk") : null;
    this._hashView = !!(h.get("t0") && h.get("t1"));
    if (h.get("t0") && h.get("t1")) { this.setView(+h.get("t0"), +h.get("t1")); return true; }
    return false;
  }
  x(t) { return ((t - this.t0) / (this.t1 - this.t0)) * this.W; }
  t(x) { return this.t0 + (x / this.W) * (this.t1 - this.t0); }

  zoomAt(x, f) {
    const tm = this.t(x), span = (this.t1 - this.t0) * f;
    const a = x / this.W;
    this.setView(tm - a * span, tm + (1 - a) * span, false);
    clearTimeout(this._zt); this._zt = setTimeout(() => this.push(), 400);
  }
  pan(dx) {
    const dt = (dx / this.W) * (this.t1 - this.t0);
    this.setView(this.t0 - dt, this.t1 - dt, false);
  }
  fit(t0, t1, pad = 0.04) { const p = (t1 - t0) * pad; this.setView(t0 - p, t1 + p); }
  gotoStep(id, proc) {
    const s = this.stepById.get(id);
    if (!s) { this.status(`no step ${id}`); return; }
    this.fit(s.start, s.start + s.period_ns, 0.08);
    this.status(`step ${id}: ${s.kind}, ${fmtNs(s.period_ns)}`);
    if (proc) { const r = this.rows.find((x) => x.proc === proc && x.kind === "group"); if (r) this.scroller.scrollTop = r.y; }
    this.drawer.markStep(id);
  }
  stepAt(t) {
    const st = this.engineSteps; let lo = 0, hi = st.length - 1, best = null;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (st[m].start <= t) { best = m; lo = m + 1; } else hi = m - 1; }
    return best;
  }

  // -- tiles ------------------------------------------------------------------------------------
  schedule() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => { this.frame = 0; this.draw(); this.fetchVisible(); });
  }
  visibleRows() {
    const top = this.scroller.scrollTop, bot = top + this.H;
    return this.rows.filter((r) => r.y + r.h >= top && r.y <= bot);
  }
  fetchVisible() {
    clearTimeout(this._ft);
    this._ft = setTimeout(() => {
      const span = this.t1 - this.t0;
      for (const r of this.visibleRows()) {
        if (r.track === undefined || r.track < 0) continue;
        const key = r.proc + "/" + r.track;
        const tl = this.tiles.get(key);
        const ok = tl && tl.t0 <= this.t0 && tl.t1 >= this.t1 && Math.abs(Math.log(((tl.t1 - tl.t0) / 2) / span)) < 0.45;
        if (ok || (tl && tl.pending && tl.want === `${Math.round(this.t0)}`)) continue;
        // half a view either side for panning: at tens of KB/s over a jump host, bytes are the wait
        const t0 = Math.round(this.t0 - span / 2), t1 = Math.round(this.t1 + span / 2), px = Math.min(Math.round(this.W * 2), 8192);
        const want = `${Math.round(this.t0)}`;
        const ent = tl || {}; ent.pending = true; ent.want = want; this.tiles.set(key, ent);
        api(`/api/tile?p=${r.proc}&t=${r.track}&t0=${t0}&t1=${t1}&px=${px}`).then((d) => {
          const cur = this.tiles.get(key);
          if (cur && cur.want !== want) return;
          this.tiles.set(key, { t0, t1, px, d, pending: false });
          this.schedule();
        });
      }
    }, 40);
  }
  fetchOverview() {
    const W = Math.max(200, Math.round(this.ov.clientWidth));
    for (const p of this.idx.processes) {
      const m = this.idx.metas[p.dir], t = this.compute(m);
      if (t < 0) continue;
      api(`/api/tile?p=${p.dir}&t=${t}&t0=0&t1=${Math.round(this.idx.t1)}&px=${W}`)
        .then((d) => { this.overview[p.dir] = d; this.ovCache = null; this.drawOverview(); });
    }
  }

  // -- drawing ----------------------------------------------------------------------------------
  colorOf(proc, c, n, m, h) {
    const meta = this.idx.metas[proc];
    const cat = meta.categories[c] || "other";
    if (this.colorBy === "cat") return catColor(cat);
    if (this.colorBy === "module") { const s = meta.scopes[String(m)]; return s ? hashColor(s.op || s.name) : pal["--c-other"]; }
    if (this.colorBy === "kernel") return hashColor(meta.kernels[n] ? meta.kernels[n].short : n);
    if (this.colorBy === "how") return h === 2 ? pal["--c-attn"] : h === 1 ? pal["--c-comm"] : h === 3 ? pal["--c-mem"] : pal["--c-other"];
    return pal["--c-other"];
  }
  dimmed(proc, c, n, m) {
    const meta = this.idx.metas[proc];
    const cat = legendKey(meta.categories[c]);
    if (this.hidden.has(cat)) return true;
    const hl = this.highlight;
    if (!hl) return false;
    if (hl.cat) return cat !== hl.cat;
    let hit = false;
    if (hl.names && hl.names[proc] && hl.names[proc].has(n)) hit = true;
    if (hl.module) { const s = meta.scopes[String(m)]; if (s && (s.op || s.name) === hl.module) hit = true; }
    if (hl.modules && hl.modules[proc] && hl.modules[proc].has(m)) hit = true;
    return !hit;
  }

  draw() {
    if (!this.idx || !this.W) return;
    const g = this.ctx, top = this.scroller.scrollTop;
    g.clearRect(0, 0, this.W, this.H);
    g.fillStyle = pal["--surface"]; g.fillRect(0, 0, this.W, this.H);
    this.names.style.transform = `translateY(${-top}px)`;
    for (const r of this.visibleRows()) {
      const y = r.y - top;
      if (r.kind === "group") { g.fillStyle = pal["--sunk"]; g.fillRect(0, y, this.W, r.h); if (r.collapsed) this.drawStrip(g, r, y); continue; }
      if (r.kind === "fold") continue;
      if (r.kind === "off") { g.fillStyle = pal["--muted"]; g.font = "italic 10.5px " + this.font(); g.fillText(r.note, 8, y + 12); continue; }
      if (r.kind === "steps") this.drawSteps(g, r, y);
      else this.drawTrack(g, r, y);
    }
    // range selection
    if (this.range) {
      const a = this.x(this.range[0]), b = this.x(this.range[1]);
      g.fillStyle = pal["--wash"]; g.fillRect(a, 0, b - a, this.H);
      g.strokeStyle = pal["--ink"]; g.globalAlpha = 0.45; g.beginPath(); g.moveTo(a + .5, 0); g.lineTo(a + .5, this.H); g.moveTo(b + .5, 0); g.lineTo(b + .5, this.H); g.stroke(); g.globalAlpha = 1;
    }
    this.markers.drawAcross(g, top);
    this.drawFlows(g, top);
    this.drawRuler(); this.drawOverview(); this.drawReadout();
    if (this.ask) this.ask.syncChips();
  }
  font() { return getComputedStyle(document.body).fontFamily; }

  drawSteps(g, r, y) {
    const meta = this.idx.metas[r.proc];
    const st = meta.steps;
    // steps are in time order: start at the first in view, draw at most one per pixel
    let lo = 0, hi = st.length - 1;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (st[m].start <= this.t0) lo = m; else hi = m - 1; }
    let lastX = -1;
    const f10 = "500 10.5px " + this.font();
    for (let i = Math.max(0, lo - 1); i < st.length && st[i].start <= this.t1; i++) {
      const s = st[i];
      if (s.end < this.t0) continue;
      const x0 = this.x(s.start), x1 = Math.max(this.x(s.end), x0 + 1);
      if (x1 < lastX + 1) continue;
      lastX = x1;
      const f = s.fields || {};
      const kind = f.phase === "engine" ? (f.kind || "decode") : null;
      const row = this.stepById.get(s.step) || {};
      g.fillStyle = kind ? kindColor(kind) : pal["--k-other"];
      g.fillRect(x0, y + 1, x1 - x0, r.h - 2);
      // a counter step: gray-parrot serialized its kernels, so its times are not the program's
      if (row.counted) { hatch(g, x0, y + 1, x1 - x0, r.h - 2, pal["--ink"], 0.08); g.strokeStyle = pal["--ink"]; g.setLineDash([2, 2]); g.strokeRect(x0 + 0.5, y + 1.5, Math.max(x1 - x0 - 1, 1), r.h - 3); g.setLineDash([]); }
      if (x1 - x0 > 40) {
        g.fillStyle = kind === "mixed" ? pal["--plane"] : pal["--k-text"]; g.font = f10;
        const lab = kind ? `${s.step} ${kind}` + (row.counted ? " · counted" : "") + (x1 - x0 > 220 ? ` · ${fmtNs(s.end - s.start)}` + (row.rows != null ? ` · ${row.rows.toLocaleString()} rows` : "") + (row.running != null ? ` · ${row.running} running` : "") : "") : (f.phase || String(s.step));
        const lx = Math.max(x0, 0);
        g.fillText(lab, lx + 4, y + r.h - 5, Math.min(x1, this.W) - lx - 8);
      }
    }
    if (this.drawer && this.drawer.markedStep !== null) {
      const s = meta.steps.find((q) => q.step === this.drawer.markedStep);
      if (s) { g.strokeStyle = pal["--sel"]; g.lineWidth = 2; g.strokeRect(this.x(s.start), y + 1, this.x(s.end) - this.x(s.start), r.h - 2); g.lineWidth = 1; }
    }
  }

  // a collective drawn as its wait (hatched) then its transfer (solid)
  drawColl(g, x0, x1, y, h, dur, wait, fill) {
    const w = Math.max(x1 - x0, 1);
    if (wait > 0 && dur > 0) {
      const xw = x0 + w * Math.min(1, wait / dur);
      hatch(g, x0, y, xw - x0, h, pal["--c-comm"]);
      g.fillStyle = fill; g.fillRect(xw, y, Math.max(x1 - xw, 1.5), h);
    } else { g.fillStyle = fill; g.fillRect(x0, y, w, h); }
  }

  label(g, x0, x1, y, h, text, color) {
    const lx = Math.max(x0, 0), lw = Math.min(x1, this.W) - lx;
    if (text && lw > 38) { g.fillStyle = color || pal["--ink"]; g.font = "10.5px " + this.font(); g.fillText(text, lx + 4, y + h - Math.max(3, (h - 9) / 2), lw - 8); }
  }

  drawTrack(g, r, y) {
    const tl = this.tiles.get(r.proc + "/" + r.track);
    if (!tl || !tl.d) { g.fillStyle = pal["--wash"]; g.fillRect(0, y + 2, this.W, r.h - 4); return; }
    const d = tl.d, meta = this.idx.metas[r.proc], kind = r.kind;
    if (d.mode === "series") return this.drawSeries(g, r, y, tl);
    const name = (n) => kind === "gpu" ? meta.kernels[n].short : kind === "host" ? (meta.api_ops[String(n)] || n) :
      kind === "copies" ? (meta.copy_names || [])[n] : kind === "ranges" ? ((meta.range_names || {})[String(n)] || n) :
      ((meta.op_sigs[String(n)] || {}).name || ((meta.scopes[String(n)] || {}).name) || n);
    const sel = this.sel && this.sel.proc === r.proc && this.sel.k === K[kind] ? this.sel.i : -1;
    const marks = this.markSet(r.proc, r.track);
    const hit = []; r.hit = hit;
    const lane = kind === "ranges" ? ROW_H.rangelane : ROW_H.opslane;
    const outline = (x0, w, yy, hh, strong) => { g.strokeStyle = pal["--sel"]; g.lineWidth = strong ? 2 : 1.2; if (!strong) g.setLineDash([3, 2]); g.strokeRect(x0 - 0.5, yy - 0.5, Math.max(w, 1) + 1, hh + 1); g.setLineDash([]); g.lineWidth = 1; };
    if (d.mode === "raw") {
      for (let j = 0; j < d.s.length; j++) {
        const s = tl.t0 + d.s[j], e = tl.t0 + d.e[j];
        if (e < this.t0 || s > this.t1) continue;
        const x0 = this.x(s), x1 = Math.max(this.x(e), x0 + 1), n = d.n[j], c = d.c[j], i = d.i[j];
        let yy = y + 2, hh = r.h - 4;
        if (kind === "ops" || kind === "ranges") { yy = y + (d.d[j] % (kind === "ranges" ? 4 : 8)) * lane; hh = lane - 1; }
        const dim = kind === "gpu" && this.dimmed(r.proc, c, n, d.m ? d.m[j] : 0);
        g.globalAlpha = dim ? 0.12 : 1;
        let text = name(n), tcol = pal["--ink"];
        if (kind === "gpu") {
          const fill = this.colorOf(r.proc, c, n, d.m ? d.m[j] : 0, d.h ? d.h[j] : 0);
          const wn = d.wn ? d.wn[j] : 0;
          this.drawColl(g, x0, x1, yy, hh, e - s, wn, fill);
          if (wn) text += ` · wait ${fmtNs(wn)}`;
        } else if (kind === "host") {
          const long = e - s >= 50e6;
          g.fillStyle = long ? pal["--s-crit"] : pal["--muted"];
          g.fillRect(x0, long ? yy : yy + hh * 0.4, x1 - x0, long ? hh : hh * 0.6);
          if (long) { text = `▲ ${text} · ${fmtNs(e - s)} · host blocked`; tcol = pal["--on-status"]; }
        } else if (kind === "copies") {
          g.fillStyle = catColor("memcpy"); g.fillRect(x0, yy, x1 - x0, hh);
          if (d.b) text += ` · ${fmtBytes(d.b[j])}`;
        } else if (kind === "ranges") {
          g.fillStyle = pal["--ink"]; g.globalAlpha = 0.12 + 0.08 * Math.min(d.d[j], 3); g.fillRect(x0, yy, x1 - x0, hh); g.globalAlpha = 1;
        } else {
          g.fillStyle = c === 2 ? pal["--c-samp"] : pal["--c-gemm"]; g.globalAlpha = 0.75; g.fillRect(x0, yy, x1 - x0, hh); g.globalAlpha = 1;
        }
        this.label(g, x0, x1, yy, hh, text, tcol);
        g.globalAlpha = 1;
        if (i === sel) outline(x0, x1 - x0, yy, hh, true);
        else if (marks && marks.has(i)) outline(x0, x1 - x0, yy, hh, false);
        hit.push([x0, Math.max(x1, x0 + 2), yy - y, yy - y + hh, i]);
      }
      return;
    }
    // level of detail: a max band (anything ran in this pixel) behind the busy share per
    // pixel in its dominant category, then the longest slices drawn whole
    const nb = d.busy.length, bw = (tl.t1 - tl.t0) / nb;
    const b0 = Math.max(0, Math.floor((this.t0 - tl.t0) / bw)), b1 = Math.min(nb, Math.ceil((this.t1 - tl.t0) / bw) + 1);
    const paths = new Map(), band = new Path2D();
    for (let b = b0; b < b1; b++) {
      if (!d.busy[b]) continue;
      const bt = tl.t0 + b * bw, x0 = this.x(bt), x1 = this.x(bt + bw), w = Math.max(x1 - x0, 1);
      if (kind === "ranges") { band.rect(x0, y + 1, w, r.h - 2); continue; }
      band.rect(x0, y + 2, w, r.h - 4);
      const hh = Math.max(2, d.busy[b] / 100 * (r.h - 4));
      let pth = paths.get(d.top[b]);
      if (!pth) { pth = new Path2D(); paths.set(d.top[b], pth); }
      pth.rect(x0, y + r.h - 2 - hh, w, hh);
    }
    g.fillStyle = pal["--ink"]; g.globalAlpha = kind === "ranges" ? 0.14 : 0.06; g.fill(band); g.globalAlpha = 1;
    for (const [c, pth] of paths) {
      const cat = meta.categories[c];
      g.fillStyle = kind === "gpu" ? catColor(cat) : kind === "host" ? pal["--muted"] : kind === "copies" ? catColor("memcpy") : pal["--c-gemm"];
      g.globalAlpha = kind === "gpu" && (this.hidden.has(legendKey(cat)) || (this.highlight && this.highlight.cat && this.highlight.cat !== legendKey(cat))) ? 0.12 : 0.92;
      g.fill(pth);
    }
    g.globalAlpha = 1;
    const L = d.long;
    for (let j = 0; j < L.i.length; j++) {
      const s = tl.t0 + L.s[j], e = s + L.d[j];
      const x0 = this.x(s), x1 = this.x(e);
      if (x1 - x0 < 3 || e < this.t0 || s > this.t1) continue;
      const i = L.i[j];
      let text = "", tcol = pal["--ink"];
      if (kind === "gpu") {
        const m = L.m ? L.m[j] : 0, wn = L.wn ? L.wn[j] : 0;
        g.globalAlpha = this.dimmed(r.proc, L.c[j], L.n[j], m) ? 0.12 : 1;
        this.drawColl(g, x0, x1, y + 2, r.h - 4, e - s, wn, this.colorOf(r.proc, L.c[j], L.n[j], m, 0));
        text = `${meta.kernels[L.n[j]].short} · ${fmtNs(e - s)}` + (wn ? ` · wait ${fmtNs(wn)}` : "");
      } else if (kind === "host") {
        const long = e - s >= 50e6;
        g.fillStyle = long ? pal["--s-crit"] : pal["--muted"]; g.fillRect(x0, y + 1, x1 - x0, r.h - 2);
        text = (long ? "▲ " : "") + `${L.n ? (meta.api_ops[String(L.n[j])] || "") : ""} · ${fmtNs(e - s)}` + (long ? " · host blocked" : "");
        if (long) tcol = pal["--on-status"];
      } else {
        g.fillStyle = kind === "copies" ? catColor("memcpy") : pal["--ink"]; g.globalAlpha = kind === "copies" ? 1 : 0.2;
        g.fillRect(x0, y + 2, x1 - x0, r.h - 4); g.globalAlpha = 1;
        text = `${L.n ? name(L.n[j]) : ""} · ${fmtNs(e - s)}`;
      }
      this.label(g, x0, x1, y + 2, r.h - 4, text, tcol);
      g.globalAlpha = 1;
      if (i === sel) outline(x0, x1 - x0, y + 2, r.h - 4, true);
      else if (marks && marks.has(i)) outline(x0, x1 - x0, y + 2, r.h - 4, false);
      hit.push([x0, x1, 2, r.h - 2, i]);
    }
  }

  // a counter row (gray-parrot's device samples): the mean per pixel as an area, the pixel's largest
  // sample as a faint line; gaps where nothing was sampled. Percentages on 0-100, others on the view's max
  drawSeries(g, r, y, tl) {
    const d = tl.d, n = d.v.length, bw = (tl.t1 - tl.t0) / n, top = y + 3, h = r.h - 6;
    const b0 = Math.max(0, Math.floor((this.t0 - tl.t0) / bw)), b1 = Math.min(n, Math.ceil((this.t1 - tl.t0) / bw) + 1);
    let mx = 0;
    for (let b = b0; b < b1; b++) if (d.mx[b] != null) mx = Math.max(mx, d.mx[b]);
    const scale = d.scale === "percent" ? 100 : mx || 1;
    const Y = (v) => top + h - Math.min(1, v / scale) * h;
    const area = new Path2D(), line = new Path2D(), peak = new Path2D();
    let open = false;
    for (let b = b0; b < b1; b++) {
      const v = d.v[b], x = this.x(tl.t0 + (b + 0.5) * bw);
      if (v == null) { open = false; continue; }
      const xl = this.x(tl.t0 + b * bw), xr = this.x(tl.t0 + (b + 1) * bw);
      area.rect(xl, Y(v), Math.max(xr - xl, 1), top + h - Y(v));
      if (!open) { line.moveTo(x, Y(v)); peak.moveTo(x, Y(d.mx[b])); open = true; } else { line.lineTo(x, Y(v)); peak.lineTo(x, Y(d.mx[b])); }
    }
    g.fillStyle = pal["--ink"]; g.globalAlpha = 0.12; g.fill(area);
    g.strokeStyle = pal["--ink"]; g.globalAlpha = 0.25; g.lineWidth = 1; g.stroke(peak);
    g.globalAlpha = 0.8; g.stroke(line); g.globalAlpha = 1;
    g.font = "10px " + this.font();
    const lab = d.scale === "percent" ? "0–100 %" : `0–${mx >= 100 ? mx.toFixed(0) : mx.toPrecision(3)} ${d.unit || ""}`;
    const lw = g.measureText(lab).width;
    g.fillStyle = pal["--surface"]; g.globalAlpha = 0.85; g.fillRect(this.W - lw - 10, top, lw + 8, 12); g.globalAlpha = 1;
    g.fillStyle = pal["--muted"]; g.fillText(lab, this.W - lw - 6, top + 9);
    r.series = { tl, scale };
  }
  seriesAt(r, px) {
    const s = r.series; if (!s) return null;
    const d = s.tl.d, n = d.v.length, b = Math.floor((this.t(px) - s.tl.t0) / ((s.tl.t1 - s.tl.t0) / n));
    return b >= 0 && b < n ? d.v[b] : null;
  }

  // a collapsed rank: its compute stream as one neutral busy strip, with waits, host blocks and peers
  drawStrip(g, r, y) {
    const tl = this.tiles.get(r.proc + "/" + r.track);
    const yy = y + 4, hh = r.h - 8;
    if (!tl || !tl.d) return;
    const d = tl.d;
    r.hit = [];
    if (d.mode === "raw") {
      for (let j = 0; j < d.s.length; j++) {
        const s = tl.t0 + d.s[j], e = tl.t0 + d.e[j], x0 = this.x(s), x1 = Math.max(this.x(e), x0 + 1);
        if (e < this.t0 || s > this.t1) continue;
        const wn = d.wn ? d.wn[j] : 0;
        if (wn) hatch(g, x0, yy, x1 - x0, hh, pal["--c-comm"]); else { g.fillStyle = pal["--ink"]; g.globalAlpha = 0.5; g.fillRect(x0, yy, x1 - x0, hh); g.globalAlpha = 1; }
        r.hit.push([x0, x1, 4, r.h - 4, d.i[j]]);
      }
    } else {
      const nb = d.busy.length, bw = (tl.t1 - tl.t0) / nb, p = new Path2D();
      const b0 = Math.max(0, Math.floor((this.t0 - tl.t0) / bw)), b1 = Math.min(nb, Math.ceil((this.t1 - tl.t0) / bw) + 1);
      for (let b = b0; b < b1; b++) {
        if (!d.busy[b]) continue;
        const x0 = this.x(tl.t0 + b * bw), x1 = this.x(tl.t0 + (b + 1) * bw), hb = Math.max(1.5, d.busy[b] / 100 * hh);
        p.rect(x0, yy + hh - hb, Math.max(x1 - x0, 1), hb);
      }
      g.fillStyle = pal["--ink"]; g.globalAlpha = 0.5; g.fill(p); g.globalAlpha = 1;
      const L = d.long;
      for (let j = 0; j < L.i.length; j++) {
        const s = tl.t0 + L.s[j], e = s + L.d[j], x0 = this.x(s), x1 = this.x(e);
        if (x1 - x0 < 3 || e < this.t0 || s > this.t1) continue;
        if (L.wn && L.wn[j]) hatch(g, x0, yy, x1 - x0, hh, pal["--c-comm"]);
        r.hit.push([x0, x1, 4, r.h - 4, L.i[j]]);
      }
    }
    const marks = this.markSet(r.proc, r.track);
    if (marks) for (const [x0, x1, , , i] of r.hit) if (marks.has(i)) { g.strokeStyle = pal["--sel"]; g.setLineDash([3, 2]); g.lineWidth = 1.2; g.strokeRect(x0 - 1, yy - 1, Math.max(x1 - x0, 2) + 2, hh + 2); g.setLineDash([]); g.lineWidth = 1; }
    // host blocks of the steps in view, as a red rule under the strip
    const m = this.idx.metas[r.proc];
    for (const s of m.steps) {
      if (s.end < this.t0 || s.start > this.t1) continue;
      const row = this.stepById.get(s.step);
      const hb = row && row.host_blocks && row.host_blocks[r.proc];
      if (hb && hb.length) { g.fillStyle = pal["--s-crit"]; g.fillRect(this.x(s.start), y + r.h - 3, Math.max(this.x(s.end) - this.x(s.start), 2), 3); }
    }
  }

  // which slices on a track the current selection marks: a kernel's peers on other ranks, or
  // what an API call launched
  markSet(proc, track) {
    const si = this.selInfo;
    if (!si) return null;
    const out = new Set();
    if (si.peers) for (const p of si.peers) if (p.p === proc && p.track === track && !(p.p === this.sel.proc && p.i === this.sel.i)) out.add(p.i);
    if (si.launched && si.launched.tracks && proc === this.sel.proc) for (const t of si.launched.tracks) if (t.track === track) t.i.forEach((i) => out.add(i));
    return out.size ? out : null;
  }
  markPeers() {
    const peers = (this.selInfo && this.selInfo.peers) || [];
    this.names.querySelectorAll(".peer").forEach((el) => {
      const p = peers.find((q) => q.p === el.dataset.peer && q.p !== (this.sel || {}).proc);
      el.textContent = p ? `◆ peer${p.wait_ns > 1e6 ? " · wait " + fmtNs(p.wait_ns) : ""}` : "";
    });
  }

  // the launch arrow: from the API call on the host row to the kernel it launched
  drawFlows(g, top) {
    const si = this.selInfo;
    if (!si || !si.launch || si.launch.track == null) return;
    const host = this.rows.find((r) => r.proc === this.sel.proc && r.track === si.launch.track);
    const kr = this.rows.find((r) => r.proc === this.sel.proc && r.track === si.kernelTrack);
    if (!host || !kr) return;
    const xa = this.x(si.launch.start), ya = host.y - top + 2, xb = this.x(si.start), yb = kr.y - top + kr.h - 2;
    if (Math.max(xa, xb) < -50 || Math.min(xa, xb) > this.W + 50) return;
    g.strokeStyle = pal["--ink"]; g.lineWidth = 1.5; g.globalAlpha = 0.9;
    g.beginPath(); g.moveTo(xa, ya); g.bezierCurveTo(xa, ya - 30, xb, yb + 30, xb, yb); g.stroke();
    g.fillStyle = pal["--ink"]; g.beginPath(); g.moveTo(xb, yb); g.lineTo(xb - 4, yb + 7); g.lineTo(xb + 4, yb + 7); g.closePath(); g.fill();
    g.fillRect(xa - 1.5, ya, 3, host.h - 4);
    g.globalAlpha = 1; g.lineWidth = 1;
  }

  drawRuler() {
    const g = this.rctx, W = this.W;
    const RH = this.rulerH;
    g.clearRect(0, 0, W, RH); g.fillStyle = pal["--raised"]; g.fillRect(0, 0, W, RH);
    const st = this.engineSteps;
    let i0 = this.stepAt(this.t0); if (i0 === null) i0 = 0;
    let lastX = -1e9, lastTick = -1e9;
    const f10 = "10.5px " + this.font();
    g.font = f10;
    for (let i = i0; i < st.length && st[i].start <= this.t1; i++) {
      const x = this.x(st[i].start);
      if (x - lastTick < 2) continue;
      lastTick = x;
      g.fillStyle = pal["--axis"]; g.fillRect(x, 0, 1, 17);
      const w = this.x(st[i].end) - x;
      if (x - lastX > 44) {
        g.fillStyle = pal["--ink"];
        g.fillText(w > 160 ? `${st[i].step} · ${st[i].kind || ""} · ${fmtNs(st[i].period_ns)}` : String(st[i].step), x + 3, 12, Math.max(40, w - 6));
        lastX = x + (w > 160 ? Math.min(w, 220) : 0);
      }
    }
    // the step the view starts inside, pinned to the left edge
    if (st[i0] && st[i0].start < this.t0) {
      const lab = `step ${st[i0].step} ${st[i0].kind || ""}`, w = g.measureText(lab).width + 10;
      const next = i0 + 1 < st.length ? this.x(st[i0 + 1].start) : W;
      if (next > w) { g.fillStyle = pal["--sunk"]; g.fillRect(0, 1, w, 15); g.fillStyle = pal["--ink"]; g.fillText(lab, 5, 12); }
    }
    // time ticks: from the marked step when one is marked and in view, else the run's time
    const span = this.t1 - this.t0, target = span / (W / 110);
    let tick = 1;
    for (let p = 1; p < 1e13; p *= 10) { const s = [1, 2, 5].find((k) => k * p >= target); if (s) { tick = s * p; break; } }
    const ms_ = this.drawer && this.drawer.markedStep !== null ? this.stepById.get(this.drawer.markedStep) : null;
    const origin = ms_ && ms_.start > this.t0 - span && ms_.start < this.t1 ? ms_.start : null;
    g.fillStyle = pal["--ink-2"]; g.font = "10.5px " + this.font();
    if (origin !== null) {
      for (let t = origin + Math.ceil((this.t0 - origin) / tick) * tick; t <= this.t1; t += tick) {
        const x = this.x(t); g.fillRect(x, 26, 1, 12);
        g.fillText(t === origin ? `+0 · step ${ms_.step} (${(origin / 1e9).toFixed(3)} s)` : `${t > origin ? "+" : ""}${fmtNs(t - origin)}`, x + 3, 35);
      }
    } else {
      // deep in a long run, "269.4 s" on every tick says nothing: the first tick carries the
      // full time with enough digits, the others their offset from it
      const first = Math.ceil(this.t0 / tick) * tick, rel = this.t0 > 1000 * tick;
      const digits = Math.min(9, Math.max(1, Math.ceil(-Math.log10(tick / 1e9))));
      for (let t = first; t <= this.t1; t += tick) {
        const x = this.x(t); g.fillRect(x, 26, 1, 12);
        g.fillText(t === first ? (rel ? (t / 1e9).toFixed(digits) + " s" : fmtNs(t)) : rel ? "+" + fmtNs(t - first) : fmtNs(t), x + 3, 35);
      }
    }
    g.fillStyle = pal["--grid"]; g.fillRect(0, 18, W, 1);
    this.markers.drawLane(g, RULER_BASE);
    if (this.range) {
      const a = this.x(this.range[0]), b = this.x(this.range[1]);
      g.fillStyle = pal["--ink"]; g.globalAlpha = 0.12; g.fillRect(a, 0, b - a, RH); g.globalAlpha = 1;
    }
  }

  drawReadout() {
    const el = $("#readout");
    if (!this.range) { el.hidden = true; return; }
    const [a, b] = this.range;
    const i0 = this.stepAt(a), i1 = this.stepAt(b), st = this.engineSteps;
    const steps = i0 !== null && i1 !== null ? (st[i0].step === st[i1].step ? `step ${st[i0].step}` : `steps ${st[i0].step}–${st[i1].step}`) : "";
    const extra = this.rangeStats && this.rangeStats.key === `${a}:${b}` ? this.rangeStats.text : "";
    el.textContent = `selection · ${fmtNs(b - a)}${steps ? " · " + steps : ""}${extra ? " · " + extra : ""} · F fit · Z zoom`;
    el.hidden = false;
    el.style.left = Math.max(4, Math.min(this.x(a) + 4, this.W - el.offsetWidth - 4)) + "px";
  }

  drawOverview() {
    const g = this.octx, W = this.ov.clientWidth, H = 50;
    const T = this.idx.t1, P = this.idx.processes;
    // the whole-run picture changes only with the width, the data or the theme: drawn once, then copied
    if (!this.ovCache || this.ovCache.W !== W) {
      const c = document.createElement("canvas"); c.width = W * DPR; c.height = H * DPR;
      const o = c.getContext("2d"); o.setTransform(DPR, 0, 0, DPR, 0, 0);
      o.fillStyle = pal["--surface"]; o.fillRect(0, 0, W, H);
      const rowH = Math.max(3, Math.min(10, (H - 10) / P.length));
      P.forEach((p, k) => {
        const d = this.overview[p.dir];
        if (!d || !d.busy) return;
        const n = d.busy.length;
        o.fillStyle = pal["--ink"];
        for (let b = 0; b < n; b++) {
          if (!d.busy[b]) continue;
          o.globalAlpha = 0.06 + 0.5 * d.busy[b] / 100;
          o.fillRect((b / n) * W, 8 + k * rowH, Math.max(W / n, 1), rowH - 1);
        }
        o.globalAlpha = 1;
      });
      // where to look first: steps with a host block (red) or that left the GPU mostly idle (amber)
      for (const s of this.idx.steps) {
        const x = (s.start / T) * W;
        if (Object.keys(s.host_blocks || {}).length) { o.fillStyle = pal["--s-crit"]; o.fillRect(x, 0, 2, 6); }
        else if (s.phase === "engine" && s.busy < 0.6 && s.period_ns > 20e6) { o.fillStyle = pal["--s-warn"]; o.fillRect(x, 0, 2, 4); }
      }
      this.ovCache = { W, c };
    }
    g.setTransform(1, 0, 0, 1, 0, 0); g.drawImage(this.ovCache.c, 0, 0); g.setTransform(DPR, 0, 0, DPR, 0, 0);
    const a = (this.t0 / T) * W, b = (this.t1 / T) * W;
    g.fillStyle = pal["--wash"]; g.fillRect(a, 0, Math.max(b - a, 3), H);
    g.strokeStyle = pal["--sel"]; g.lineWidth = 1.5; g.strokeRect(a, 0.75, Math.max(b - a, 3), H - 1.5); g.lineWidth = 1;
  }

  // -- input ------------------------------------------------------------------------------------
  hitAt(px, py) {
    const y = py + this.scroller.scrollTop;
    const r = this.rows.find((q) => y >= q.y && y < q.y + q.h);
    if (!r) return null;
    if (r.kind === "steps") {
      const meta = this.idx.metas[r.proc], t = this.t(px);
      const s = meta.steps.find((q) => q.start <= t && q.end >= t);
      return s ? { row: r, step: s } : { row: r };
    }
    if (!r.hit) return { row: r };
    const yy = y - r.y;
    let best = null;
    for (const [x0, x1, a, b, i] of r.hit) if (px >= x0 - 1 && px <= x1 + 1 && yy >= a && yy <= b) best = { row: r, i };
    return best || { row: r };
  }
  kOf(row) { return row.kind === "group" ? "k" : K[row.kind]; }

  async select(proc, k, i) {
    this.sel = { proc, k, i };
    this.selInfo = null;
    this.toHash(); this.draw();
    const d = await this.drawer.showSlice(proc, k, i);
    if (!d || this.sel.i !== i || this.sel.proc !== proc) return;
    this.selInfo = { launch: d.launch, start: d.start, kernelTrack: d.stream ? d.stream.track : null, launched: d.launched, peers: d.peers };
    this.markPeers(); this.draw();
  }

  async showCard(h, ev) {
    const key = `${h.row.proc}:${this.kOf(h.row)}:${h.i}`;
    this._cardKey = key;
    let d = this.cardCache.get(key);
    if (!d) {
      d = await api(`/api/slice?p=${h.row.proc}&k=${this.kOf(h.row)}&i=${h.i}`);
      if (this.cardCache.size > 300) this.cardCache.clear();
      this.cardCache.set(key, d);
    }
    if (this._cardKey !== key || d.error) return;
    const card = $("#card"), kv = [];
    const tags = [];
    if (d.kind === "kernel") {
      if (d.wait_ns >= 1e6) tags.push(`<span class="status st-serious">◆ waited ${fmtNs(d.wait_ns)}</span>`);
      if (d.attribution) tags.push(`<span class="status st-info">${esc(d.attribution)}</span>`);
      kv.push(["duration", fmtNs(d.end - d.start)]);
      if (d.collective) kv.push(["collective", collLine(d.collective)]);
      if (d.wait_ns > 0) kv.push(["wait", `${fmtNs(d.wait_ns)} · transfer ${fmtNs(Math.max(0, d.end - d.start - d.wait_ns))}`]);
      kv.push(["launched by", d.scope ? `${esc(d.scope.name)}${d.scope.op ? " ▸ " + esc(d.scope.op) : ""}${d.op ? " ▸ " + esc(d.op.name) : ""}` : '<span class="warn">unattributed</span>']);
      if (d.op && d.op.dims && d.op.dims.length) kv.push(["inputs", `<span class="mono">${esc(opArgs(d.op))}</span>`]);
      if (d.captured && d.captured.length) kv.push(["captured under", esc(d.captured.map((o) => o.name).join(" ▸ "))]);
      if (d.eager_op) kv.push(["eager break of", esc(d.eager_op.name)]);
      if (d.ranges && d.ranges.length) kv.push(["ranges", esc(d.ranges.join(" ▸ "))]);
      if (d.graph) kv.push(["graph", `${esc(typeof d.graph.key === "string" ? d.graph.key : JSON.stringify(d.graph.key))} · replay ${d.graph.replay} · node ${d.graph.node}`]);
      if (d.launch) kv.push(["launch", `${esc(d.launch.op)} · latency ${fmtNs(d.launch.latency_ns)}`]);
      if (d.step >= 0) { const f = d.step_fields || {}; kv.push(["step", `${d.step} ${esc(f.kind || f.phase || "")}${f.rows != null ? " · " + f.rows.toLocaleString() + " rows" : ""}${f.running_requests != null ? " · " + f.running_requests + " running" : ""}`]); }
      kv.push(["grid × block", `(${d.grid.join(",")}) × (${d.block.join(",")})`]);
    } else if (d.kind === "api") {
      if (d.host_block) tags.push(`<span class="status st-critical">▲ host blocked</span>`);
      kv.push(["duration", fmtNs(d.end - d.start)], ["launched", d.launched && d.launched.kernels ? `${d.launched.kernels} kernel(s)` : "no kernel"], ["correlation", d.corr]);
    } else if (d.kind === "copy") {
      kv.push(["duration", fmtNs(d.end - d.start)], ["bytes", fmtBytes(d.bytes)], ["rate", `${(d.bytes / Math.max(1, d.end - d.start)).toFixed(2)} GB/s`], ["step", d.step]);
      if (d.scope) kv.push(["module", esc(d.scope.name)]);
    } else if (d.kind === "range") {
      kv.push(["duration", fmtNs(d.end - d.start)], ["path", esc((d.path || []).join(" ▸ "))]);
    } else {
      kv.push(["duration", fmtNs(d.end - d.start)]);
      if (d.dims && d.dims.length) kv.push(["inputs", `<span class="mono">${esc(opArgs(d))}</span>`]);
    }
    card.innerHTML = `<h4>${esc(d.name || d.short)}</h4>${tags.length ? `<div class="tags">${tags.join("")}</div>` : ""}
      <div class="kv">${kv.map(([a, b]) => `<div>${a}</div><div>${b}</div>`).join("")}</div>
      <div class="foot">click to select · double-click to zoom · <span class="kbd">E</span> events</div>`;
    card.hidden = false;
    const cw = card.offsetWidth, ch = card.offsetHeight;
    let x = ev.clientX + 16, y = ev.clientY + 14;
    if (x + cw > window.innerWidth - 8) x = ev.clientX - cw - 16;
    if (y + ch > window.innerHeight - 8) y = Math.max(8, window.innerHeight - ch - 8);
    card.style.left = Math.max(8, x) + "px"; card.style.top = y + "px";
  }
  hideCard() { this._cardKey = null; clearTimeout(this._ct); $("#card").hidden = true; }

  bind() {
    const cv = this.cv;
    let drag = null;
    cv.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      this.hideCard();
      drag = { x: e.offsetX, y: e.offsetY, t0: this.t0, t1: this.t1, alt: e.altKey, moved: false };
      if (!e.altKey) cv.classList.add("dragging");
    });
    window.addEventListener("mousemove", (e) => {
      if (!drag) return;
      const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
      if (Math.abs(x - drag.x) > 3) drag.moved = true;
      if (drag.alt) { this.range = [this.t(Math.min(x, drag.x)), this.t(Math.max(x, drag.x))]; this.draw(); }
      else if (drag.moved) {
        const dt = ((x - drag.x) / this.W) * (drag.t1 - drag.t0);
        this.setView(drag.t0 - dt, drag.t1 - dt, false);
        this.scroller.scrollTop -= e.movementY;
      }
    });
    window.addEventListener("mouseup", () => {
      if (!drag) return;
      cv.classList.remove("dragging");
      const d = drag; drag = null;
      if (d.alt && d.moved) { this.rangeSelected(); return; }
      if (d.moved) { this.push(); return; }
      const h = this.hitAt(d.x, d.y);
      if (h && h.i !== undefined) this.select(h.row.proc, this.kOf(h.row), h.i);
      else if (h && h.step) this.drawer.markStep(h.step.step);
    });
    cv.addEventListener("dblclick", (e) => {
      const h = this.hitAt(e.offsetX, e.offsetY);
      if (h && h.step) return this.fit(h.step.start, h.step.end, 0.05);
      if (h && h.i !== undefined) {
        const tl = this.tiles.get(h.row.proc + "/" + h.row.track);
        if (!tl || !tl.d) return;
        const k = tl.d.mode === "raw" ? tl.d.i.indexOf(h.i) : -1;
        if (k >= 0) this.fit(tl.t0 + tl.d.s[k], tl.t0 + tl.d.e[k], 0.3);
        else { const L = tl.d.long, j = L.i.indexOf(h.i); if (j >= 0) this.fit(tl.t0 + L.s[j], tl.t0 + L.s[j] + L.d[j], 0.3); }
      }
    });
    cv.addEventListener("wheel", (e) => {
      e.preventDefault(); this.hideCard();
      const mouseWheel = e.deltaMode !== 0 || (e.deltaX === 0 && Math.abs(e.deltaY) >= 50 && Number.isInteger(e.deltaY));
      if (e.ctrlKey || (mouseWheel && !e.shiftKey)) {
        const f = Math.exp(Math.sign(e.deltaY) * Math.min(Math.abs(e.deltaY), e.ctrlKey ? 40 : 300) * (e.ctrlKey ? 0.01 : 0.0025));
        this.zoomAt(e.offsetX, f);
      } else if (e.shiftKey) this.pan(-(e.deltaY || e.deltaX));
      else { this.pan(-e.deltaX); this.scroller.scrollTop += e.deltaY; }
    }, { passive: false });
    cv.addEventListener("mousemove", (e) => {
      this.mouse = { x: e.offsetX, y: e.offsetY };
      if (drag) return;
      const h = this.hitAt(e.offsetX, e.offsetY);
      const st = this.stepAt(this.t(e.offsetX));
      const s = st !== null ? this.engineSteps[st] : null;
      let val = "";
      if (h && h.row.kind === "counter") {
        const v = this.seriesAt(h.row, e.offsetX), t = this.idx.metas[h.row.proc].tracks[h.row.track];
        val = v == null ? ` · ${t.label}: not sampled here` : ` · ${t.label}: ${v >= 100 ? v.toFixed(0) : v.toPrecision(3)} ${t.unit || ""}`;
      }
      this.status((s ? `step ${s.step} ${s.kind}${s.counted ? " (counted)" : ""} · ` : "") + fmtNs(this.t(e.offsetX)) + val);
      clearTimeout(this._ct);
      if (h && h.i !== undefined) this._ct = setTimeout(() => this.showCard(h, e), 140);
      else this.hideCard();
    });
    cv.addEventListener("mouseleave", () => { this.mouse = null; this.hideCard(); });
    // a right-click on a slice marks it
    cv.addEventListener("contextmenu", (e) => {
      const h = this.hitAt(e.offsetX, e.offsetY);
      if (!h || h.i === undefined) return;
      e.preventDefault(); this.hideCard(); this.markers.markSlice(h.row, this.kOf(h.row), h.i);
    });
    this.names.addEventListener("wheel", (e) => { this.scroller.scrollTop += e.deltaY; e.preventDefault(); }, { passive: false });
    this.scroller.addEventListener("scroll", () => { this.hideCard(); this.schedule(); });
    // ruler: drag selects a range, click clears
    let rd = null;
    // in the marker lane under it, a click selects a marker, a double-click edits it, hovering shows it
    this.ruler.addEventListener("mousedown", (e) => {
      const id = e.offsetY >= RULER_BASE ? this.markers.hit(e.offsetX, e.offsetY) : null;
      if (id !== null) { this.hideCard(); this.markers.focusOn(id, false); return; }
      rd = e.offsetX;
    });
    this.ruler.addEventListener("mousemove", (e) => {
      if (rd !== null) { this.range = [this.t(Math.min(rd, e.offsetX)), this.t(Math.max(rd, e.offsetX))]; this.draw(); return; }
      const id = e.offsetY >= RULER_BASE ? this.markers.hit(e.offsetX, e.offsetY) : null;
      this.ruler.style.cursor = id !== null ? "pointer" : "";
      if (id !== null) this.markers.card(id, e); else this.hideCard();
    });
    this.ruler.addEventListener("mouseleave", () => this.hideCard());
    this.ruler.addEventListener("dblclick", (e) => {
      const id = e.offsetY >= RULER_BASE ? this.markers.hit(e.offsetX, e.offsetY) : null;
      if (id !== null) { this.hideCard(); this.markers.edit(id); }
    });
    this.ruler.addEventListener("mouseup", (e) => {
      if (rd === null) return;
      if (Math.abs(e.offsetX - rd) > 3) this.rangeSelected(); else { this.range = null; this.toHash(); this.draw(); }
      rd = null;
    });
    // overview: click or drag moves the view
    let od = false;
    const ovMove = (e) => { const T = this.idx.t1, c = (e.offsetX / this.ov.clientWidth) * T, sp = this.t1 - this.t0; this.setView(c - sp / 2, c + sp / 2, false); };
    this.ov.addEventListener("mousedown", (e) => { od = true; ovMove(e); });
    this.ov.addEventListener("mousemove", (e) => { if (od) ovMove(e); });
    window.addEventListener("mouseup", () => { if (od) { od = false; this.push(); } });
    new ResizeObserver(() => { this.resize(); this.fetchVisible(); }).observe(this.scroller);
    window.addEventListener("resize", () => this.fetchOverview());
    window.addEventListener("mouseup", (e) => { if (e.button === 3) this.back(-1); if (e.button === 4) this.back(1); });
    // theme: the bar's control, and the system's when following it
    document.querySelectorAll("#theme button").forEach((b) => (b.onclick = () => this.setTheme(b.dataset.t)));
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.themeChanged());
    this.themeChanged();
    // keys
    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA") { if (e.key === "Escape") e.target.blur(); return; }
      const span = this.t1 - this.t0, c = (this.t0 + this.t1) / 2;
      const k = e.key.toLowerCase();
      if (e.altKey && e.key === "ArrowLeft") return this.back(-1);
      if (e.altKey && e.key === "ArrowRight") return this.back(1);
      if (e.key === "Backspace") this.back(-1);
      else if (k === "w") this.zoomAt(this.W / 2, 0.8);
      else if (k === "s") this.zoomAt(this.W / 2, 1.25);
      else if (k === "a" || e.key === "ArrowLeft") this.pan(this.W * 0.15);
      else if (k === "d" || e.key === "ArrowRight") this.pan(-this.W * 0.15);
      else if (k === "f") { if (this.range) this.fit(...this.range); else if (this.selSpan) this.fit(...this.selSpan, 0.3); }
      else if (k === "z") { if (this.range) { this.fit(...this.range, 0); this.range = null; } }
      else if (k === "e") this.drawer.eventsForSelection();
      else if (k === "r") this.drawer.ranksForSelection();
      else if (e.key === "]" || e.key === "[") {
        let i = this.stepAt(c); if (i === null) i = 0;
        i = Math.max(0, Math.min(this.engineSteps.length - 1, i + (e.key === "]" ? 1 : -1)));
        this.gotoStep(this.engineSteps[i].step);
      } else if (e.key === "/") { e.preventDefault(); $("#omni").focus(); }
      else if (k === "m" && !e.ctrlKey && !e.metaKey) this.markers.newAt();
      else if (k === "q" && !e.ctrlKey && !e.metaKey && this.ask && this.ask.enabled) this.ask.toggle();
      else if (e.key === "Escape" && this.markers.editing) this.markers.close();
      else if (e.key === "Escape") { this.markers.focus = null; this.range = null; this.highlight = this.pinnedHighlight = null; this.sel = null; this.selInfo = null; this.markPeers(); this.hideCard(); this.toHash(); this.draw(); }
      else if (e.key === "?") $("#keys").hidden = !$("#keys").hidden;
      else return;
      e.preventDefault();
      if (span !== this.t1 - this.t0 && !"wsWS".includes(e.key)) this.push();
    });
    $("#help").onclick = () => { $("#keys").hidden = !$("#keys").hidden; };
    $("#colorby").onchange = (e) => { this.colorBy = e.target.value; this.toHash(); this.draw(); };
    $("#omni").addEventListener("keydown", (e) => { if (e.key === "Enter") { this.omni(e.target.value.trim()); e.target.blur(); } });
    // drawer resize
    let dd = null;
    $("#divider").addEventListener("mousedown", (e) => { dd = { y: e.clientY, h: $("#drawer").offsetHeight }; e.preventDefault(); });
    window.addEventListener("mousemove", (e) => { if (dd) { $("#drawer").style.height = Math.max(80, dd.h - (e.clientY - dd.y)) + "px"; this.resize(); } });
    window.addEventListener("mouseup", () => { dd = null; });
    if (this.sel) this.select(this.sel.proc, this.sel.k, this.sel.i);
    if (this.range) this.rangeSelected(true);
    if (this._tab) this.drawer.show(this._tab);
  }

  rangeSelected(quiet) {
    const r = this.range;
    if (!r) return;
    this.toHash(); this.draw();
    // the readout's busy share and collectives: the first rank's analysis of the range
    const key = `${r[0]}:${r[1]}`, p = this.idx.processes[0].dir;
    api("/api/analysis", { group: "category", procs: [p], t0: Math.round(r[0]), t1: Math.round(r[1]) }).then((d) => {
      const pr = (d.processes || {})[p];
      if (!pr || !this.range || `${this.range[0]}:${this.range[1]}` !== key) return;
      const comm = pr.rows.find((x) => x.key === "comm");
      const busy = pr.kernel_ns / Math.max(1, r[1] - r[0]);
      this.rangeStats = { key, text: `${this.idx.metas[p].label.replace(/ \(.*\)$/, "")} kernels ${(100 * Math.min(busy, 9.99)).toFixed(0)}% of the range` + (comm ? ` · ${comm.count} collectives` + (comm.wait_ns > 1e6 ? `, wait ${fmtNs(comm.wait_ns)}` : "") : "") };
      this.drawReadout();
    });
    this.drawer.rangeSelected(r, quiet);
  }

  async omni(q) {
    let m;
    if (!q) return;
    if ((m = q.match(/^step\s*(\d+)$/i)) || (m = q.match(/^(\d+)$/))) return this.gotoStep(+m[1]);
    if ((m = q.match(/^t\s*=\s*([\d.]+)\s*(s|ms)?$/i))) {
      const t = +m[1] * (m[2] === "ms" ? 1e6 : 1e9), sp = this.t1 - this.t0;
      return this.setView(t - sp / 2, t + sp / 2);
    }
    if ((m = q.match(/^rank\s*(\d+)$/i))) {
      const p = this.idx.processes.find((x) => String(x.rank) === m[1]);
      if (p) { this.collapsed.delete(p.dir); this.relayout(); const r = this.rows.find((x) => x.proc === p.dir && x.kind === "group"); if (r) this.scroller.scrollTop = r.y; }
      return;
    }
    // a kernel or module name: highlight every kernel whose name or module contains it
    const ql = q.toLowerCase(), names = {}, modules = {}; let n = 0, nm = 0;
    for (const p of this.idx.processes) {
      const meta = this.idx.metas[p.dir], set = new Set(), mset = new Set();
      meta.kernels.forEach((k, i) => { if (k.name.toLowerCase().includes(ql)) set.add(i); });
      for (const [id, s] of Object.entries(meta.scopes)) if (String(s.op || s.name || "").toLowerCase().includes(ql)) mset.add(+id);
      names[p.dir] = set; modules[p.dir] = mset; n += set.size; nm += mset.size;
    }
    this.highlight = this.pinnedHighlight = n || nm ? { names, modules } : null;
    this.status(n || nm ? `"${q}": ${n} kernel names, ${nm} modules (Esc clears)` : `nothing matches "${q}"`);
    this.draw();
  }

  status(s) { $("#status").textContent = s; }
}

const view = new View();
view.load();
window.ruppellView = view;
