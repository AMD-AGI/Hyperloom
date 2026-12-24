// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// The drawer under the timeline: Details, Steps and Stats here; Events, Findings, Ranks and Run in
// panels.js; Markers in markers.js.
import { $, api, esc, fmtNs, fmtBytes, ms, pct, pal, catColor, legendKey, kindPill, copyText, collLine, opInputs, thr } from "./util.js";
import { Events, Findings, Ranks, RunTab, Compare } from "./panels.js";

// a counter's value: large counts in engineering form, the rest with four significant digits
const fmtVal = (v) => (v == null ? "–" : Math.abs(v) >= 1e6 ? v.toExponential(3) : Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(4));

export class Drawer {
  constructor(view) {
    this.v = view; this.tab = "details"; this.markedStep = null;
    this.stepSort = { key: "step", dir: 1 }; this.stepFilter = ""; this.stepSet = null;
    this.group = "category"; this.statsMode = "sheets"; this.sheet = "kernel_summary";
    this.events = new Events(this); this.findings = new Findings(this); this.ranks = new Ranks(this); this.run = new RunTab(this);
    this.compare = new Compare(this);
    for (const b of document.querySelectorAll("#tabs button")) b.onclick = () => this.show(b.dataset.tab);
    const nf = (view.idx.findings || []).length;
    if (nf) document.querySelector('#tabs button[data-tab="findings"]').innerHTML = `Findings<span class="n">${nf}</span>`;
    this.renderSteps();
  }

  show(tab) {
    if (tab === "selection") tab = "details";
    if (tab === "analysis") tab = "stats";
    this.tab = tab;
    for (const b of document.querySelectorAll("#tabs button")) b.classList.toggle("on", b.dataset.tab === tab);
    for (const t of document.querySelectorAll(".tab")) t.classList.toggle("on", t.id === "tab-" + tab);
    if (tab === "stats" && !this.statsLoaded) this.renderStats();
    if (tab === "steps") this.drawScatter();
    if (tab === "events") this.events.render();
    if (tab === "findings") this.findings.render();
    if (tab === "ranks") this.ranks.render();
    if (tab === "run") this.run.render();
    if (tab === "compare") this.compare.render();
    if (tab === "markers") this.v.markers.render();
    this.v.toHash();
  }
  themeChanged() { if (this.tab === "steps") this.drawScatter(); if (this.tab === "ranks") this.ranks.draw(); if (this.tab === "compare") this.compare.render(); }

  // -- details -----------------------------------------------------------------------------------
  async showSlice(proc, k, i) {
    const d = await api(`/api/slice?p=${proc}&k=${k}&i=${i}`);
    const el = $("#tab-details");
    if (d.error) { el.innerHTML = `<p class="warn">${esc(d.error)}</p>`; return null; }
    this.v.selSpan = [d.start, d.end];
    this.selTrack = { proc, track: d.stream ? d.stream.track : (d.launch && k === "a" ? d.launch.track : null) };
    const meta = this.v.idx.metas[proc];
    const rankLabel = meta.label;
    const col1 = [], col3 = [];
    let col2 = "";
    if (d.kind === "kernel") {
      // a C++ template's full name runs to twenty lines and hides the rows below: its short name, the full one a click away
      col1.push(["kernel", d.name.length > 160 ? `<details><summary class="mono">${esc(d.short)}</summary><span class="mono small">${esc(d.name)}</span></details>` :
        `<span class="mono">${esc(d.name)}</span>`], ["category", esc(d.category)]);
      col1.push(["module", d.scope ? `<span class="mono">${esc(d.scope.name)}</span>` : '<span class="warn">unattributed</span>']);
      if (d.scope && d.scope.op) col1.push(["class", esc(d.scope.op)]);
      // the CPU op tree: the aten op that launched it (for a replayed kernel, the op open at its capture), with
      // its inputs; the ops around it at capture; an eager break's op, which its replays do not call
      const opLink = (o) => `<a href="#" data-op="${o.i}" class="mono">${esc(o.name)}</a>`;
      if (d.op) {
        col1.push(["op", `${opLink(d.op)} · ${fmtNs(d.op.ns)} on the host${d.graph ? " at capture" : ""}`]);
        const t = opInputs(d.op);
        if (t) col1.push(["inputs", t]);
      }
      if (d.captured && d.captured.length) col1.push(["captured under", d.captured.map(opLink).join(" ▸ ")]);
      if (d.eager_op) {
        col1.push(["eager break of", `${opLink(d.eager_op)} <span class="small">the op it was captured in: its replays call the op's Python function, not the op</span>`]);
        const t = opInputs(d.eager_op);
        if (t) col1.push(["its inputs at capture", t]);
      }
      if (d.ranges && d.ranges.length) col1.push(["NVTX ranges", esc(d.ranges.join(" ▸ "))]);
      if (d.collective) col1.push(["collective", collLine(d.collective)]);
      if (d.graph) col1.push(["graph", `<span class="mono">${esc(typeof d.graph.key === "string" ? d.graph.key : JSON.stringify(d.graph.key))}</span> · replay ${d.graph.replay} · node ${d.graph.node}`]);
      if (d.nccl) {
        const n = d.nccl, kdur = d.end - d.start;
        // NCCL (and RCCL) can attach another launch's channel events to a task: a span far longer than
        // the kernel cannot be this kernel's (a 100 ms all-reduce can show a span of minutes)
        const span = n.gpu_span_ns == null ? "" : n.gpu_span_ns > 2 * kdur + 1e6 ?
          ` · <span class="warn" title="NCCL's channel events for this task span far longer than the kernel ran: they include another launch's">channel span ${fmtNs(n.gpu_span_ns)}, not this kernel's</span>` :
          ` · channels ran ${fmtNs(n.gpu_span_ns)}`;
        col1.push(["NCCL", `${esc(n.func)} · ${esc(n.algo || "?")} / ${esc(n.proto || "?")} · ${n.channels} channels${n.warps ? ` · ${n.warps} warps` : ""}` +
          `${n.bytes ? ` · ${fmtBytes(n.bytes)}` : ""} ${esc(n.dtype || "")} · seq ${n.seq ?? "–"}${n.parts > 1 ? ` · ${n.parts} tasks` : ""}` +
          `${n.comm ? ` · communicator of ${n.comm.ranks} ranks on ${n.comm.nodes} node(s)` : ""}${span}`]);
      }
      if (d.counters) col1.push(["counters", Object.entries(d.counters).map(([n, x]) => `<span class="mono">${esc(n)}</span> ${fmtVal(x.value)} ${esc(x.unit || "")}`).join("<br>")]);
      col1.push(["attributed by", esc(d.attribution ?? "–")]);
      if (d.launch) col1.push(["launch", `${esc(d.launch.op)} · ${fmtNs(d.launch.end - d.launch.start)} on the host · latency ${fmtNs(d.launch.latency_ns)}`]);
      col1.push(["timing", `${fmtNs(d.end - d.start)} · ${d.stream ? esc(d.stream.label) : ""}`], ["grid × block", `(${d.grid.join(",")}) × (${d.block.join(",")})`]);
      if (d.step >= 0) {
        d.peers = await api(`/api/peers?p=${proc}&i=${i}`);
        if (d.peers.length > 1) {
          const lo = Math.min(...d.peers.map((p) => p.end - p.start));
          const coll = d.category === "comm" || d.collective;
          col2 = `<h3>This kernel on every rank</h3><table class="grid"><tr><th class="l">rank</th><th>at</th><th>duration</th><th>wait</th><th class="l"></th></tr>` +
            d.peers.map((p) => `<tr data-p="${esc(p.p)}" data-i="${p.i}" class="${p.p === proc ? "sel" : ""}"><td class="l">${esc(p.label)}</td><td>${p.at_ns != null ? "+" + fmtNs(p.at_ns) : ""}</td><td>${fmtNs(p.end - p.start)}</td>` +
              `<td class="${p.wait_ns >= 1e6 ? "warn" : ""}">${fmtNs(p.wait_ns)}</td><td class="l small">${coll && p.end - p.start === lo && d.peers.some((q) => q.wait_ns >= 1e6) ? "last to arrive" : ""}</td></tr>`).join("") +
            `</table><div class="small">"at": from the step's begin marker on each rank. Click a rank to select its copy.</div>`;
        }
        const row = this.v.stepById.get(d.step) || {}, f = d.step_fields || {};
        const hb = (row.host_blocks || {})[proc] || [];
        col3.push(["kind", `${kindPill(row.kind || f.kind)} ${f.rows != null ? f.rows.toLocaleString() + " rows" : ""}${f.running_requests != null ? " · " + f.running_requests + " running" : ""}`]);
        col3.push(["period", `${fmtNs(row.period_ns || 0)} · GPU busy ${pct(row.busy || 0)} (lowest rank)`]);
        if (hb.length) col3.push(["host blocks", hb.map((b) => `<span class="warn">${esc(b.op)} ${b.ms} ms</span>`).join(", ")]);
        if (row.wait_max) col3.push(["comm wait", `${fmtNs(row.wait_max)} (most on one rank)`]);
        if (row.idle_max) col3.push(["GPU idle", `${fmtNs(row.idle_max)} in gaps ≥ ${thr(this.v.idx.thresholds.gap_ms)} ms`]);
        if (row.last) col3.push(["waited for", esc((this.v.idx.metas[row.last] || {}).label || row.last)]);
        const sc = d.step_counters;
        if (sc && sc.counted) col3.push(["counted", "by gray-parrot: its kernels were serialized, so its times are left out of every table and rule"]);
        if (sc && Object.keys(sc.readings || {}).length) col3.push(["readings", Object.entries(sc.readings).map(([n, x]) => `<span class="mono">${esc(n)}</span> ${fmtVal(x.value)} ${esc(x.unit || "")}`).join("<br>")]);
      }
      if (d.wait_ns > 0) col1.splice(2, 0, ["waiting", `<span class="warn">${fmtNs(d.wait_ns)} longer than on the fastest rank</span>`]);
    } else if (d.kind === "api") {
      col1.push(["call", `<span class="mono">${esc(d.name)}</span>`], ["duration", fmtNs(d.end - d.start)], ["correlation", d.corr]);
      if (d.host_block) col1.push(["", `<span class="warn">▲ host blocked ≥ ${thr(this.v.idx.thresholds.block_ms)} ms</span>`]);
      if (d.launched && d.launched.kernels) col1.push(["launched", `${d.launched.kernels} kernel(s), ${fmtNs(d.launched.end - d.launched.start)} on the GPU; outlined on the timeline`]);
    } else if (d.kind === "copy") {
      col1.push(["copy", esc(d.name)], ["bytes", fmtBytes(d.bytes)], ["duration", fmtNs(d.end - d.start)], ["rate", `${(d.bytes / Math.max(1, d.end - d.start)).toFixed(2)} GB/s`],
        ["stream", d.stream], ["step", d.step >= 0 ? `<a href="#" data-step="${d.step}">${d.step}</a>` : "–"]);
      if (d.scope) col1.push(["module", `<span class="mono">${esc(d.scope.name)}</span>`]);
      if (d.launch) col1.push(["launch", `${esc(d.launch.op)} · latency ${fmtNs(d.launch.latency_ns)}`]);
    } else if (d.kind === "range") {
      col1.push(["range", esc(d.name)], ["kind", esc(d.range_kind || "")], ["duration", fmtNs(d.end - d.start)], ["path", esc((d.path || []).join(" ▸ "))]);
      col3.push(["", `<button class="btn" id="rangestats">Stats for this range</button>`]);
    } else {
      col1.push([d.kind, `<span class="mono">${esc(d.name)}</span>`], ["duration", fmtNs(d.end - d.start)]);
      const t = d.kind === "op" ? opInputs(d) : "";
      if (t) col1.push(["inputs", t]);
      else if (d.kind === "op") col1.push(["inputs", d.dims == null ? '<span class="small">not recorded (RUPPELL_CPU_OPS=names)</span>' : "none"]);
      if (d.scope) col1.push(["module", esc(d.scope.name)]);
    }
    const kv = (rows) => `<div class="kv">${rows.map(([a, b]) => `<div>${a}</div><div>${b}</div>`).join("")}</div>`;
    const stepCol = d.step >= 0 ? `<h3>Step ${d.step} on ${esc(rankLabel)}</h3>${kv(col3)}
      <div class="toolbar" style="margin-top:8px"><button class="btn" data-go="ranks">Open in Ranks</button><button class="btn" data-go="stats">Stats for this step</button><button class="btn" data-go="events">Events</button></div>` :
      (col3.length ? kv(col3) : "");
    el.innerHTML = `<div class="cols" style="grid-template-columns:1.3fr 1fr 1fr"><div><h3>${d.kind === "kernel" ? "Launched by" : esc(d.kind)} · ${esc(rankLabel)}</h3>${kv(col1)}</div><div>${col2 || '<p class="hint">Peers on other ranks appear here for a kernel inside a step.</p>'}</div><div>${stepCol}</div></div>`;
    el.querySelectorAll("a[data-step]").forEach((a) => (a.onclick = (e) => { e.preventDefault(); this.v.gotoStep(+a.dataset.step); }));
    el.querySelectorAll("a[data-op]").forEach((a) => (a.onclick = (e) => { e.preventDefault(); this.v.select(proc, "o", +a.dataset.op); }));
    el.querySelectorAll("tr[data-p]").forEach((tr) => (tr.onclick = () => this.v.select(tr.dataset.p, "k", +tr.dataset.i)));
    el.querySelectorAll("[data-go]").forEach((b) => (b.onclick = () => {
      this.markStep(d.step);
      if (b.dataset.go === "ranks") this.ranksForSelection();
      else if (b.dataset.go === "stats") { this.statsScope = { steps: [d.step], label: `step ${d.step}` }; this.statsLoaded = false; this.show("stats"); }
      else this.eventsForSelection();
    }));
    const rs = el.querySelector("#rangestats");
    if (rs) rs.onclick = () => { this.v.range = [d.start, d.end]; this.v.rangeSelected(); };
    this.show("details");
    return d;
  }

  eventsForSelection() {
    const s = this.v.sel;
    if (s && this.selTrack && this.selTrack.track != null) this.events.setTrack(s.proc, this.selTrack.track);
    this.show("events");
  }
  ranksForSelection() {
    const st = this.markedStep ?? (this.v.engineSteps[this.v.stepAt((this.v.t0 + this.v.t1) / 2) ?? 0] || {}).step;
    if (st != null) this.ranks.step = st;
    this.show("ranks");
  }

  rangeSelected(r, quiet) {
    if (!r) return;
    this.range = r;
    this.statsScope = { t0: Math.round(r[0]), t1: Math.round(r[1]), label: `the selected range (${fmtNs(r[1] - r[0])})` };
    this.statsLoaded = false;
    if (!quiet) { this.v.status(`range ${fmtNs(r[1] - r[0])} selected · F fits it · Z zooms in`); this.show("stats"); }
  }

  markStep(id) {
    this.markedStep = id;
    const tr = document.querySelector(`#steptable tr[data-step="${id}"]`);
    document.querySelectorAll("#steptable tr.sel").forEach((x) => x.classList.remove("sel"));
    if (tr) { tr.classList.add("sel"); tr.scrollIntoView({ block: "nearest" }); }
    this.drawScatter(); this.v.draw();
  }

  // -- steps -------------------------------------------------------------------------------------
  stepRows() {
    const idx = this.v.idx;
    let rows = idx.steps.map((s) => ({
      ...s,
      wait: s.wait_max || 0, idle: s.idle_max || 0,
      block: Math.max(0, ...Object.values(s.host_blocks || {}).flat().map((b) => b.ms)),
      kern: s.kernel_max || 0, period: s.period_ns / 1e6,
      lastLabel: s.last ? (idx.metas[s.last] || {}).label || s.last : "",
    }));
    if (this.stepSet) rows = rows.filter((r) => this.stepSet.ids.has(r.step));
    const f = this.stepFilter.trim();
    if (f) {
      // a filter is a JS-like predicate over the columns, e.g. "kind=='mixed' && period>100"
      try {
        const fn = new Function("r", `with (r) { return (${f.replace(/\band\b/g, "&&").replace(/\bor\b/g, "||").replace(/\bwait\b/g, "wait/1e6").replace(/\bidle\b/g, "idle/1e6")}); }`);
        rows = rows.filter((r) => { try { return fn(r); } catch { return false; } });
        this.filterError = null;
      } catch (e) { this.filterError = e.message; }
    }
    const { key, dir } = this.stepSort;
    rows.sort((a, b) => ((a[key] ?? -1) > (b[key] ?? -1) ? 1 : (a[key] ?? -1) < (b[key] ?? -1) ? -1 : 0) * dir);
    return rows;
  }

  renderSteps() {
    const el = $("#tab-steps");
    const kinds = {};
    for (const s of this.v.idx.steps) { const k = s.kind || "other"; (kinds[k] = kinds[k] || []).push(s); }
    const med = (a) => { const b = [...a].sort((x, y) => x - y); return b.length ? b[b.length >> 1] : 0; };
    const tiles = Object.entries(kinds).filter(([k]) => ["decode", "mixed", "prefill"].includes(k)).map(([k, a]) =>
      `<div class="stat"><span class="l">${esc(k)}</span><span class="v">${a.length.toLocaleString()} steps</span><span class="l">period p50 ${fmtNs(med(a.map((s) => s.period_ns)))} · GPU busy p50 ${pct(med(a.map((s) => s.busy)))}</span></div>`).join("");
    el.innerHTML = `<div class="stats-row">${tiles}<div class="stat"><span class="l">filter</span><span class="v" id="stepcount">–</span><span class="l" id="stepfilt">all steps</span></div></div>
      <div class="toolbar"><input id="stepfilter" placeholder="filter: kind=='mixed' and busy<0.6   (period, wait, idle in ms; block in ms)" value="${esc(this.stepFilter)}">
      <span id="stepset"></span><button class="btn" id="stepstats">Stats for these steps</button><span class="hint">click a row to open the step · Enter applies the filter</span></div>
      <div class="split"><div style="flex:1;overflow:auto;max-height:100%"><table class="grid" id="steptable"></table></div><canvas id="scatter"></canvas></div>`;
    $("#stepfilter").addEventListener("keydown", (e) => { if (e.key === "Enter") { this.stepFilter = e.target.value; this.fillSteps(); } });
    $("#stepstats").onclick = () => {
      const ids = (this.visibleSteps || []).map((s) => s.step);
      this.statsScope = { steps: ids, label: `${ids.length} steps in the Steps filter` }; this.statsLoaded = false; this.show("stats");
    };
    this.fillSteps();
  }

  setStepSet(ids, label) { this.stepSet = ids ? { ids: new Set(ids), label } : null; this.fillSteps(); this.show("steps"); }

  fillSteps() {
    const rows = this.stepRows();
    this.visibleSteps = rows;
    const cols = [["step", "step"], ["kind", "kind"], ["rows", "rows"], ["running", "running"], ["ctx_max", "max ctx"], ["period_ns", "period ms"],
      ["busy", "GPU busy"], ["kern", "kernel ms"], ["skew", "rank skew"], ["wait", "comm wait ms"], ["idle", "idle ms"], ["block", "host block ms"], ["lastLabel", "waited for"], ["top", "top module"]];
    const head = "<tr>" + cols.map(([k, l]) => `<th data-k="${k}" class="${["kind", "top", "lastLabel"].includes(k) ? "l" : ""}">${l}${this.stepSort.key === k ? (this.stepSort.dir > 0 ? " ▲" : " ▼") : ""}</th>`).join("") + "</tr>";
    const shown = rows.slice(0, 2000);
    const body = shown.map((s) => `<tr data-step="${s.step}" class="${s.step === this.markedStep ? "sel" : ""}">` +
      `<td class="m">${s.step}</td><td class="l">${kindPill(s.kind)}${s.counted ? ' <span class="pill" title="counted by gray-parrot: its kernels were serialized, so its times are left out">counted</span>' : ""}</td>` +
      `<td>${s.rows != null ? s.rows.toLocaleString() : ""}</td><td>${s.running ?? ""}</td><td>${s.ctx_max != null ? s.ctx_max.toLocaleString() : ""}</td><td>${ms(s.period_ns)}</td>` +
      `<td class="${s.busy < 0.6 ? "warn" : ""}">${pct(s.busy)}</td><td>${ms(s.kern)}</td><td>${pct(s.skew)}</td>` +
      (s.comm_refused ? `<td class="hint" title="collective counts differ across ranks: ${esc(JSON.stringify(s.comm_refused))}">refused</td>` : `<td class="${s.wait > 1e6 ? "warn" : ""}">${ms(s.wait)}</td>`) +
      `<td class="${s.idle > 0 ? "warn" : ""}">${s.idle ? ms(s.idle) : ""}</td><td class="${s.block ? "warn" : ""}">${s.block ? s.block.toFixed(1) : ""}</td>` +
      `<td class="l">${esc(s.lastLabel.replace(/ \(.*\)$/, ""))}</td><td class="l">${esc(s.top || "")}</td></tr>`).join("");
    const t = $("#steptable"); t.innerHTML = head + body;
    $("#stepcount").textContent = this.filterError ? "error" : `${rows.length.toLocaleString()} steps`;
    $("#stepfilt").textContent = this.filterError ? this.filterError : (this.stepFilter || (this.stepSet ? "" : "all steps")) + (rows.length > shown.length ? ` (first ${shown.length} shown)` : "");
    $("#stepset").innerHTML = this.stepSet ? `<span class="pill">${esc(this.stepSet.label)} <a href="#" id="clearset">✕</a></span>` : "";
    const cs = $("#clearset"); if (cs) cs.onclick = (e) => { e.preventDefault(); this.setStepSet(null); };
    t.querySelectorAll("th").forEach((th) => (th.onclick = () => {
      const k = th.dataset.k; this.stepSort = { key: k, dir: this.stepSort.key === k ? -this.stepSort.dir : (k === "step" ? 1 : -1) }; this.fillSteps();
    }));
    t.querySelectorAll("tr[data-step]").forEach((tr) => (tr.onclick = () => this.v.gotoStep(+tr.dataset.step)));
    this.drawScatter();
  }

  drawScatter() {
    const c = $("#scatter"); if (!c || this.tab !== "steps") return;
    const W = 380, H = Math.max(140, $("#drawer").offsetHeight - 150), dpr = window.devicePixelRatio || 1;
    c.width = W * dpr; c.height = H * dpr; c.style.width = W + "px"; c.style.height = H + "px";
    const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = pal["--raised"]; g.fillRect(0, 0, W, H);
    const rows = (this.visibleSteps || []).filter((s) => s.period_ns > 0);
    if (!rows.length) return;
    // x is time over the engine steps (step ids are not evenly spread: named steps have their own)
    const es = this.v.engineSteps.length ? this.v.engineSteps : this.v.idx.steps;
    const s0 = es[0].start, s1 = es[es.length - 1].start;
    const ps = rows.map((s) => Math.log10(s.period_ns / 1e6));
    const lo = Math.floor(Math.min(...ps)), hi = Math.ceil(Math.max(...ps) + 1e-6);
    const X = (s) => 34 + ((s - s0) / Math.max(1, s1 - s0)) * (W - 42), Y = (p) => H - 18 - ((p - lo) / Math.max(hi - lo, 1)) * (H - 30);
    g.font = "10px " + getComputedStyle(document.body).fontFamily;
    for (let p = lo; p <= hi; p++) { g.fillStyle = pal["--grid"]; g.fillRect(32, Y(p), W - 34, 1); g.fillStyle = pal["--muted"]; g.fillText(p >= 3 ? `${10 ** (p - 3)} s` : `${10 ** p} ms`, 2, Y(p) + 3); }
    g.fillStyle = pal["--muted"]; g.fillText("step period (log) over the run · ● decode ◆ prefill ▲ mixed", 34, H - 4);
    this.scatterPts = rows.map((s, j) => [X(s.start), Y(ps[j]), s.step]);
    const mark = (x, y, kind) => {
      if (kind === "mixed") { g.beginPath(); g.moveTo(x, y - 3.5); g.lineTo(x + 3.5, y + 2.5); g.lineTo(x - 3.5, y + 2.5); g.closePath(); g.fill(); }
      else if (kind === "prefill") { g.beginPath(); g.moveTo(x, y - 3.5); g.lineTo(x + 3.5, y); g.lineTo(x, y + 3.5); g.lineTo(x - 3.5, y); g.closePath(); g.fill(); }
      else g.fillRect(x - 1, y - 1, 2, 2);
    };
    // decode light and many, mixed and prefill darker and few: drawn in that order
    for (const kind of ["decode", "other", "prefill", "mixed"]) {
      g.fillStyle = kind === "decode" ? pal["--ink"] : kind === "mixed" ? pal["--ink"] : pal["--ink-2"];
      g.globalAlpha = kind === "decode" ? 0.3 : 0.85;
      rows.forEach((s, j) => { const k = ["decode", "prefill", "mixed"].includes(s.kind) ? s.kind : "other"; if (k === kind) mark(this.scatterPts[j][0], this.scatterPts[j][1], k); });
    }
    g.globalAlpha = 1;
    g.fillStyle = pal["--s-crit"];
    rows.forEach((s, j) => { if (s.block) mark(this.scatterPts[j][0], this.scatterPts[j][1], "mixed"); });
    const m = rows.findIndex((s) => s.step === this.markedStep);
    if (m >= 0) { g.strokeStyle = pal["--sel"]; g.lineWidth = 1.5; g.beginPath(); g.arc(this.scatterPts[m][0], this.scatterPts[m][1], 7, 0, 7); g.stroke(); g.lineWidth = 1; }
    c.onclick = (e) => {
      let best = null, bd = 64;
      for (const [x, y, id] of this.scatterPts) { const d = (x - e.offsetX) ** 2 + (y - e.offsetY) ** 2; if (d < bd) { bd = d; best = id; } }
      if (best !== null) this.v.gotoStep(best);
    };
  }

  // -- stats -------------------------------------------------------------------------------------
  scopeOf() {
    if (this.statsScope) return this.statsScope;
    if (this.markedStep !== null) return { steps: [this.markedStep], label: `step ${this.markedStep}` };
    return { label: "the whole run", whole: true };
  }

  async renderStats(force) {
    const el = $("#tab-stats"), v = this.v, sc = this.scopeOf();
    this.statsLoaded = true;
    const procs = v.idx.processes;
    this.statsRank = this.statsRank ?? procs[0].dir;
    const head = `<div class="toolbar"><span class="seg"><button data-mode="sheets" class="${this.statsMode === "sheets" ? "on" : ""}">birdeye tables</button><button data-mode="groups" class="${this.statsMode === "groups" ? "on" : ""}">by group, every rank</button></span>
      <span class="hint">over <b>${esc(sc.label)}</b></span>
      ${this.statsMode === "sheets" ? `<label class="ctl">rank <select id="statsrank">${procs.map((p) => `<option value="${esc(p.dir)}" ${p.dir === this.statsRank ? "selected" : ""}>${esc(v.idx.metas[p.dir].label)}</option>`).join("")}</select></label>` : ""}
      ${this.statsScope ? '<button class="btn" id="statswhole">whole run</button>' : ""}<span style="flex:1"></span><button class="btn" id="statscsv">Copy CSV</button></div>`;
    const bindHead = () => {
      el.querySelectorAll("[data-mode]").forEach((b) => (b.onclick = () => { this.statsMode = b.dataset.mode; this.renderStats(); }));
      const r = $("#statsrank"); if (r) r.onchange = () => { this.statsRank = r.value; this.renderStats(); };
      const w = $("#statswhole"); if (w) w.onclick = () => { this.statsScope = { label: "the whole run", whole: true }; this.v.range = null; this.v.draw(); this.renderStats(); };
      $("#statscsv").onclick = () => copyText(this.csv || "", (s) => this.v.status(s));
    };
    if (sc.whole && !force && v.idx.steps.length > 2000) {
      el.innerHTML = head + `<p class="hint">The whole run is ${v.idx.steps.length.toLocaleString()} steps on ${procs.length} ranks. Select a range or a step first, or <button class="btn" id="statsgo">compute for the whole run</button>.</p>`;
      bindHead(); $("#statsgo").onclick = () => this.renderStats(true); return;
    }
    el.innerHTML = head + `<p class="hint">computing over ${esc(sc.label)}…</p>`;
    bindHead();
    if (this.statsMode === "groups") return this.renderGroups(el, head, sc, bindHead);
    const req = { procs: procs.map((p) => p.dir), steps: sc.steps || [], rank: v.idx.metas[this.statsRank].rank };
    if (sc.t0 !== undefined) { req.t0 = sc.t0; req.t1 = sc.t1; }
    const d = await api("/api/stats", req);
    if (d.error) {
      el.innerHTML = head + `<p class="hint">${esc(d.error)}. The tables by group, every rank, need only the index: <button class="btn" id="togroups">show them</button></p>`;
      bindHead(); $("#togroups").onclick = () => { this.statsMode = "groups"; this.renderStats(true); }; return;
    }
    const order = ["kernel_summary", "ops_summary", "category_summary", "gpu_timeline", "gpu_timeline_by_step_kind", "coll_by_op", "coll_analysis", "GEMM", "short_kernels_summary", "short_kernel_histogram", "steps", "ops_summary_by_category"];
    const names = order.filter((k) => d.sheets[k]).concat(Object.keys(d.sheets).filter((k) => !order.includes(k)));
    if (!d.sheets[this.sheet]) this.sheet = names[0];
    const sh = d.sheets[this.sheet];
    const fmt = (x) => typeof x === "number" ? (Number.isInteger(x) ? x.toLocaleString() : Math.abs(x) >= 100 ? x.toFixed(1) : x.toPrecision(4)) : esc(x ?? "");
    const num = sh.rows.length ? sh.rows[0].map((x) => typeof x === "number") : [];
    this.csv = [sh.columns.join(","), ...sh.rows.map((r) => r.map((x) => (typeof x === "string" && /[",]/.test(x) ? `"${x.replace(/"/g, '""')}"` : x ?? "")).join(","))].join("\n");
    const sum = d.summary || {};
    el.innerHTML = head + `<div class="toolbar">${names.map((k) => `<button class="btn" data-sheet="${k}" style="${k === this.sheet ? "background:var(--ink);color:var(--plane)" : ""}">${esc(k)}</button>`).join("")}</div>
      <div class="small" style="margin-bottom:6px">${d.rows.toLocaleString()} kernels and copies in the selection · per-rank tables for ${esc(sum.rank || "")} · ${sum.kernels != null ? sum.kernels.toLocaleString() + " kernels, " + fmtNs(sum.kernel_time_ns || 0) + " kernel time" : ""} · ${d.seconds} s
      ${Object.keys(d.skipped || {}).length ? " · not computed: " + Object.entries(d.skipped).map(([k, why]) => `<span title="${esc(why)}">${esc(k)}</span>`).join(", ") : ""}</div>
      ${sh.note ? `<p class="small">${esc(sh.note)}</p>` : ""}
      <table class="grid"><tr>${sh.columns.map((c, j) => `<th class="${num[j] ? "" : "l"}">${esc(c)}</th>`).join("")}</tr>
      ${sh.rows.map((r) => `<tr class="click" data-key="${esc(r.find((x) => typeof x === "string") || "")}">${r.map((x, j) => `<td class="${num[j] ? "" : "l"} ${typeof x === "string" && x.length > 40 ? "m" : ""}">${fmt(x)}</td>`).join("")}</tr>`).join("")}</table>
      ${sh.n > sh.rows.length ? `<p class="small">first ${sh.rows.length} of ${sh.n} rows; Copy CSV takes these rows</p>` : ""}`;
    bindHead();
    el.querySelectorAll("[data-sheet]").forEach((b) => (b.onclick = () => { this.sheet = b.dataset.sheet; this.renderStats(true); }));
    // a row with a kernel name highlights it on the timeline
    el.querySelectorAll("tr[data-key]").forEach((tr) => (tr.onclick = () => this.highlightKey(tr.dataset.key)));
  }

  highlightKey(k) {
    const v = this.v, names = {}, modules = {};
    let n = 0;
    for (const p of v.idx.processes) {
      const meta = v.idx.metas[p.dir];
      names[p.dir] = new Set(meta.kernels.map((x, i) => (x.short === k || x.name === k ? i : -1)).filter((i) => i >= 0));
      modules[p.dir] = new Set(Object.entries(meta.scopes).filter(([, s]) => (s.op || s.name) === k).map(([id]) => +id));
      n += names[p.dir].size + modules[p.dir].size;
    }
    if (!n) { v.status(`"${k}" is not a kernel or module on the timeline`); return; }
    v.highlight = v.pinnedHighlight = { names, modules };
    v.status(`highlighting ${k} (Esc clears)`); v.draw();
  }

  async renderGroups(el, head, sc, bindHead) {
    const v = this.v, procs = v.idx.processes.map((p) => p.dir);
    const req = { group: this.group, procs, steps: sc.steps || [] };
    if (sc.t0 !== undefined) [req.t0, req.t1] = [sc.t0, sc.t1];
    const d = await api("/api/analysis", req);
    const groups = ["category", "module", "scope", "op", "kernel"];
    let html = head + `<div class="toolbar">group by ${groups.map((g) => `<label><input type="radio" name="grp" value="${g}" ${g === this.group ? "checked" : ""}> ${g}</label>`).join(" ")}
      <span class="hint">wait: a collective's time beyond the fastest rank's</span></div>`;
    const P = Object.entries(d.processes || {});
    if (!P.length) { el.innerHTML = html + `<p class="warn">${esc(d.error || "no data")}</p>`; bindHead(); return; }
    const keys = new Map();
    for (const [, pr] of P) for (const r of pr.rows) keys.set(r.key, (keys.get(r.key) || 0) + r.ns);
    const order = [...keys.entries()].sort((a, b) => b[1] - a[1]).slice(0, 200).map((x) => x[0]);
    const by = P.map(([pn, pr]) => [pn, pr, new Map(pr.rows.map((r) => [r.key, r]))]);
    const maxNs = Math.max(1, ...by.flatMap(([, , m]) => [...m.values()].map((r) => r.ns)));
    const swatch = (k) => this.group === "category" ? `<i style="display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px;background:${catColor(k)}"></i>` : "";
    html += `<table class="grid"><tr><th class="l">${this.group}</th>` + by.map(([, pr]) => `<th>${esc(pr.label.replace(/ \(.*\)$/, ""))} ms</th><th>share</th><th>count</th><th>mean</th><th>wait ms</th>`).join("") + "</tr>";
    html += `<tr><td><b>total</b></td>` + by.map(([, pr]) => `<td><b>${ms(pr.kernel_ns)}</b></td><td></td><td>${pr.kernels.toLocaleString()}</td><td></td><td></td>`).join("") + "</tr>";
    const csv = [[this.group, ...by.flatMap(([, pr]) => [`${pr.label} ms`, "share", "count", "mean ns", "wait ms"])].join(",")];
    for (const k of order) {
      html += `<tr data-key="${esc(k)}"><td class="l">${swatch(k)}${esc(k)}</td>` + by.map(([, , m]) => {
        const r = m.get(k);
        if (!r) return "<td></td><td></td><td></td><td></td><td></td>";
        return `<td><span class="bar-in" style="background:${this.group === "category" ? catColor(k) : pal["--ink-2"]};width:${Math.round(40 * r.ns / maxNs)}px"></span> ${ms(r.ns)}</td><td>${pct(r.share)}</td><td>${r.count.toLocaleString()}</td>` +
          `<td>${fmtNs(r.mean_ns)}</td><td class="${r.wait_ns > 1e6 ? "warn" : ""}">${r.wait_ns ? ms(r.wait_ns) : ""}</td>`;
      }).join("") + "</tr>";
      csv.push([`"${k.replace(/"/g, '""')}"`, ...by.flatMap(([, , m]) => { const r = m.get(k); return r ? [ms(r.ns), r.share.toFixed(4), r.count, Math.round(r.mean_ns), ms(r.wait_ns)] : ["", "", "", "", ""]; })].join(","));
    }
    this.csv = csv.join("\n");
    el.innerHTML = html + "</table>";
    bindHead();
    el.querySelectorAll("input[name=grp]").forEach((r) => (r.onchange = () => { this.group = r.value; this.renderStats(true); }));
    el.querySelectorAll("tr[data-key]").forEach((tr) => (tr.onclick = () => {
      const k = tr.dataset.key;
      el.querySelectorAll("tr.sel").forEach((x) => x.classList.remove("sel")); tr.classList.add("sel");
      if (this.group === "category") { v.highlight = v.pinnedHighlight = { cat: legendKey(k) }; v.status(`highlighting ${k} (Esc clears)`); v.draw(); }
      else this.highlightKey(k);
    }));
  }
}
