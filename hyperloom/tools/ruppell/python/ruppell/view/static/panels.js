// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// The drawer's other tabs: Events, Findings, Ranks and Run.
import { $, api, esc, fmtNs, fmtBytes, pct, pal, catColor, hatch, kindPill, sevPill, copyText, thr } from "./util.js";

const shortRank = (l) => String(l || "").replace(/ \(.*\)$/, "");

// -- Events: one row's events in the selection or the view, as a table ------------------------------
export class Events {
  constructor(d) { this.d = d; this.v = d.v; this.q = ""; this.sort = "start"; this.proc = null; this.track = null; this.scope = "view"; }
  setTrack(proc, track) { this.proc = proc; this.track = track; }
  async render() {
    const v = this.v, el = $("#tab-events");
    if (this.proc === null) {
      const p = v.idx.processes[0].dir;
      this.proc = p; this.track = v.compute(v.idx.metas[p]);
    }
    const opts = [];
    for (const p of v.idx.processes) {
      const m = v.idx.metas[p.dir];
      m.tracks.forEach((t, i) => opts.push(`<option value="${esc(p.dir)}|${i}" ${p.dir === this.proc && i === this.track ? "selected" : ""}>${esc(shortRank(m.label))} · ${esc(t.label)}</option>`));
    }
    const span = this.scope === "range" && v.range ? v.range : [v.t0, v.t1];
    el.innerHTML = `<div class="toolbar"><select id="evtrack">${opts.join("")}</select>
      <input id="evq" placeholder="name contains…" value="${esc(this.q)}">
      <span class="seg"><button data-sc="view" class="${this.scope === "view" ? "on" : ""}">in view</button><button data-sc="range" class="${this.scope === "range" ? "on" : ""}" ${v.range ? "" : "disabled"}>in the selected range</button></span>
      <span class="seg"><button data-so="start" class="${this.sort === "start" ? "on" : ""}">by time</button><button data-so="dur" class="${this.sort === "dur" ? "on" : ""}">longest first</button></span>
      <span id="evcount" class="hint"></span><span style="flex:1"></span><button class="btn" id="evcsv">Copy CSV</button></div><div id="evbody"><p class="hint">loading…</p></div>`;
    $("#evtrack").onchange = (e) => { const [p, t] = e.target.value.split("|"); this.proc = p; this.track = +t; this.render(); };
    $("#evq").addEventListener("keydown", (e) => { if (e.key === "Enter") { this.q = e.target.value; this.render(); } });
    el.querySelectorAll("[data-sc]").forEach((b) => (b.onclick = () => { this.scope = b.dataset.sc; this.render(); }));
    el.querySelectorAll("[data-so]").forEach((b) => (b.onclick = () => { this.sort = b.dataset.so; this.render(); }));
    const d = await api(`/api/events?p=${encodeURIComponent(this.proc)}&t=${this.track}&t0=${Math.round(span[0])}&t1=${Math.round(span[1])}&q=${encodeURIComponent(this.q)}&sort=${this.sort}&limit=1000`);
    if (d.error) { $("#evbody").innerHTML = `<p class="warn">${esc(d.error)}</p>`; return; }
    const extra = { gpu: [["step", "step"], ["module", "module"], ["wait", "wait"]], host: [["corr", "correlation"]], copies: [["bytes", "bytes"], ["step", "step"]], ranges: [["depth", "depth"]], ops: [["depth", "depth"]] }[d.kind] || [];
    const cell = (r, k) => k === "wait" ? (r.wait >= 1e6 ? `<span class="warn">${fmtNs(r.wait)}</span>` : r.wait ? fmtNs(r.wait) : "") : k === "bytes" ? fmtBytes(r.bytes) : esc(r[k] ?? "");
    $("#evcount").textContent = `${d.total.toLocaleString()} events${d.total > d.rows.length ? `, ${d.rows.length} shown` : ""} · ${fmtNs(span[1] - span[0])}`;
    $("#evbody").innerHTML = `<table class="grid"><tr><th>start</th><th>duration</th><th class="l">name</th>${extra.map(([, l]) => `<th class="${l === "module" ? "l" : ""}">${l}</th>`).join("")}</tr>
      ${d.rows.map((r) => `<tr data-i="${r.i}"><td>${(r.start / 1e9).toFixed(6)} s</td><td>${fmtNs(r.dur)}</td><td class="l m">${esc(r.name)}</td>${extra.map(([k]) => `<td class="${k === "module" ? "l m" : ""}">${cell(r, k)}</td>`).join("")}</tr>`).join("")}</table>`;
    this.csv = ["start_s,duration_ns,name," + extra.map(([k]) => k).join(","), ...d.rows.map((r) => [(r.start / 1e9).toFixed(9), r.dur, `"${String(r.name).replace(/"/g, '""')}"`, ...extra.map(([k]) => r[k] ?? "")].join(","))].join("\n");
    $("#evcsv").onclick = () => copyText(this.csv, (s) => v.status(s));
    el.querySelectorAll("tr[data-i]").forEach((tr) => (tr.onclick = () => {
      const r = d.rows.find((x) => x.i === +tr.dataset.i);
      v.fit(r.start, r.start + Math.max(r.dur, 1000), 2);
      v.select(this.proc, d.k, r.i).then(() => this.d.show("events"));
    }));
  }
}

// -- Findings: the index's rules, each with every occurrence -----------------------------------------
export class Findings {
  constructor(d) { this.d = d; this.v = d.v; this.cur = null; this.cache = {}; }
  async render() {
    const v = this.v, el = $("#tab-findings"), fs = v.idx.findings || [], t = v.idx.thresholds;
    if (!fs.length) { el.innerHTML = `<p class="hint">No rule fired on this run: no host blocks of ${thr(t.block_ms)} ms or more in a step, no collective waits of ${thr(t.wait_ms)} ms or more, no GPU gaps of ${thr(t.gap_ms)} ms or more inside a step, and no step whose ranks differ by ${thr(100 * t.skew)}% or more.</p>`; return; }
    this.cur = this.cur || fs[0].id;
    const sevLabel = { critical: "Critical", serious: "Serious", warning: "Warning", info: "Note" };
    const notRun = (v.idx.findings_not_run || []).map((r) => `<div class="rule" style="cursor:default"><span class="status st-info">–</span><span class="what">${esc(r.title || r.id)}</span><span class="imp">not run</span><span class="sub">${esc(r.why)}</span></div>`).join("");
    const left = fs.map((f) => `<div class="rule ${f.id === this.cur ? "on" : ""}" data-f="${f.id}">${sevPill(f.severity, sevLabel[f.severity] || f.severity)}<span class="what">${esc(f.title)}</span><span class="imp">${esc(f.impact)}</span><span class="sub">${esc(f.summary)}</span></div>`).join("") + notRun;
    el.innerHTML = `<div class="cols" style="grid-template-columns:400px 1fr"><div style="padding:0">${left}</div><div id="fbody"><p class="hint">loading…</p></div></div>`;
    el.querySelectorAll("[data-f]").forEach((r) => (r.onclick = () => { this.cur = r.dataset.f; this.render(); }));
    const f = this.cache[this.cur] || (this.cache[this.cur] = await api(`/api/findings?id=${this.cur}`));
    const label = (p) => shortRank((v.idx.metas[p] || {}).label || p);
    const col = {
      rank: ["rank", (o) => esc(shortRank(o.rank))], step: ["step", (o) => `<span class="m">${o.step}</span>`], kind: ["kind", (o) => kindPill(o.kind)],
      at_ms: ["at, from the step's GPU start", (o) => (o.at_ns < 0 ? "−" : "+") + fmtNs(Math.abs(o.at_ns))], ms: ["length", (o) => fmtNs(o.ns)], call: ["call", (o) => `<span class="m">${esc(o.what)}</span>`],
      others_wait_ms: ["others waited", (o) => (o.others_wait_ns ? fmtNs(o.others_wait_ns) : "")], wait_ms: ["wait", (o) => fmtNs(o.ns)],
      collective: ["collective", (o) => `#${o.ordinal}`], last: ["waited for", (o) => esc(shortRank(o.last))], host: ["host during the gap", (o) => esc(o.host)],
      skew: ["spread", (o) => pct(o.skew)], min_ms: ["fastest rank ms", (o) => o.min_ms.toFixed(1)], max_ms: ["slowest rank ms", (o) => o.max_ms.toFixed(1)],
      kernel: ["kernel", (o) => `<span class="m">${esc(o.kernel)}</span>`], count: ["count", (o) => o.count.toLocaleString()],
      total_ms: ["total", (o) => fmtNs(o.ns)], mean_us: ["mean", (o) => fmtNs(o.mean_ns)], share: ["share of the kind's kernel time", (o) => pct(o.share)],
      module: ["module", (o) => esc(o.module)], scheduler: ["preparing kernel", (o) => `<span class="m">${esc(o.scheduler)}</span>`],
      sched_us: ["its mean", (o) => fmtNs(o.sched_ns)], work: ["main kernel", (o) => `<span class="m">${esc(o.work)}</span>`],
      work_us: ["its mean", (o) => fmtNs(o.work_ns)], ratio: ["ratio", (o) => `${o.ratio.toFixed(2)}×`], sched_ms: ["preparing, total", (o) => fmtNs(o.ns)],
      op: ["op", (o) => `<span class="m">${esc(o.op)}</span>`], shape: ["shape (M×N×K)", (o) => `<span class="m">${esc(o.shape)}</span>`],
      dtype: ["dtype", (o) => esc(o.dtype)], weight_gbps: ["weights read at", (o) => (o.gbps ? `${o.gbps.toFixed(0)} GB/s` : "–")],
    };
    const cols = f.columns.map((c) => col[c] || [c, (o) => esc(o[c])]);
    const occ = f.occurrences || [];
    $("#fbody").innerHTML = `<div class="toolbar"><h3 style="margin:0">${esc(f.title)}</h3><span class="small">${occ.length.toLocaleString()} occurrences · ${esc(f.impact)}</span><span style="flex:1"></span>
      <button class="btn" id="fsteps">Steps with this finding</button></div>
      <p style="max-width:none;margin:0 0 8px;color:var(--ink-2)">${esc(f.why)} <b>Try:</b> ${esc(f.advice)}</p>
      <table class="grid"><tr>${cols.map(([l]) => `<th class="l">${l}</th>`).join("")}</tr>
      ${occ.slice(0, 1000).map((o, j) => `<tr data-j="${j}">${cols.map(([, fn]) => `<td class="l">${fn(o)}</td>`).join("")}</tr>`).join("")}</table>
      ${occ.length > 1000 ? `<p class="small">first 1,000 of ${occ.length.toLocaleString()}</p>` : ""}<p class="small">${occ.length && occ[0].step === undefined ?
        `This rule is over ${esc(shortRank((v.idx.metas[v.idx.processes[0].dir] || {}).label))}'s kernels in its engine steps. Click a row to highlight the kernel on the timeline.` :
        "Click a row to open its step on the timeline."}</p>`;
    const stepsOf = occ.filter((o) => o.step !== undefined);
    $("#fsteps").hidden = !stepsOf.length;
    $("#fsteps").onclick = () => this.d.setStepSet([...new Set(stepsOf.map((o) => o.step))], `${f.title}: ${new Set(stepsOf.map((o) => o.step)).size} steps`);
    el.querySelectorAll("tr[data-j]").forEach((tr) => (tr.onclick = () => {
      const o = occ[+tr.dataset.j];
      // rules over kernels have no step: their rows highlight the kernel on the timeline instead
      if (o.step === undefined) {
        el.querySelectorAll("tr.sel").forEach((x) => x.classList.remove("sel")); tr.classList.add("sel");
        const key = o.scheduler || o.kernel;
        if (key) this.d.highlightKey(key);
        else if (o.op) v.status(`${o.op} ${o.shape}: GEMMs with this shape; the Stats tab's GEMM table lists them per op`);
        return;
      }
      el.querySelectorAll("tr.sel").forEach((x) => x.classList.remove("sel")); tr.classList.add("sel");
      if (o.proc) v.collapsed.delete(o.proc), v.relayout();
      v.gotoStep(o.step, o.proc);
      if (o.i !== undefined && f.id === "host_block") v.select(o.proc, "a", o.i).then(() => this.d.show("findings"));
      if (f.id === "gpu_idle" && o.start !== undefined) { v.range = [o.start, o.start + o.ns]; v.draw(); }
    }));
    void label;
  }
}

// -- Ranks: one step on every rank, aligned at its begin marker --------------------------------------
export class Ranks {
  constructor(d) { this.d = d; this.v = d.v; this.step = null; this.data = null; }
  async render() {
    const v = this.v, el = $("#tab-ranks");
    if (this.step === null) {
      const worst = [...v.idx.steps].filter((s) => s.wait_max).sort((a, b) => b.wait_max - a.wait_max)[0];
      this.step = this.d.markedStep ?? (worst ? worst.step : (v.engineSteps[0] || {}).step);
    }
    el.innerHTML = `<div class="toolbar"><label class="ctl">step <input id="rkstep" value="${this.step ?? ""}" style="min-width:90px;width:90px"></label>
      <button class="btn" id="rkworst">the step with the longest wait</button><span id="rkhead" class="hint"></span></div>
      <div class="cols" style="grid-template-columns:1fr 360px"><div><canvas id="rkcv"></canvas><p id="rkpath" style="max-width:none"></p></div><div id="rkstrag"></div></div>`;
    $("#rkstep").addEventListener("keydown", (e) => { if (e.key === "Enter") { this.step = +e.target.value; this.render(); } });
    $("#rkworst").onclick = () => { const w = [...v.idx.steps].filter((s) => s.wait_max).sort((a, b) => b.wait_max - a.wait_max)[0]; if (w) { this.step = w.step; this.render(); } };
    if (this.step == null) return;
    $("#rkhead").textContent = `loading step ${this.step} on every rank…`;
    this.data = await api(`/api/rankstep?step=${this.step}`);
    if (this.data.error) { $("#rkhead").textContent = this.data.error; return; }
    const r = this.data;
    $("#rkhead").innerHTML = `${kindPill(r.kind)} ${fmtNs(r.period_ns)} · aligned at each rank's begin marker`;
    this.draw();
    // the critical path, in words: the rank everyone waited for, and what held it
    const last = r.ranks.find((x) => x.p === r.last);
    if (last) {
      const held = last.blocks.length ? `a host block (${last.blocks.map((b) => `${b.op} ${fmtNs(b.ns)}`).join(", ")})` :
        last.idle.length ? `${fmtNs(last.idle.reduce((a, b) => a + b.ns, 0))} of GPU idle with ${last.blocks.length ? "" : "no long runtime call on the host"}` : "more work";
      const waits = r.ranks.filter((x) => x.p !== r.last).map((x) => `${shortRank(x.label)} ${fmtNs(Math.max(0, ...x.colls.map((c) => c.wait)))}`);
      $("#rkpath").innerHTML = `<b>Critical path:</b> ${esc(shortRank(last.label))} arrived last at the step's longest-waiting collective, after ${esc(held)}. The others waited: ${esc(waits.join(", "))}.`;
    } else $("#rkpath").innerHTML = `<span class="hint">No collective in this step waited ${thr(this.v.idx.thresholds.wait_ms)} ms or more.</span>`;
    const run = this.d.run.facts || (this.d.run.facts = await api("/api/run"));
    const st = run.stragglers || [];
    $("#rkstrag").innerHTML = `<h3>Over the run: who made the others wait</h3><table class="grid"><tr><th class="l">rank</th><th>last to arrive</th><th>wait it caused</th><th>wait it spent</th></tr>
      ${st.map((s) => `<tr><td class="l">${esc(shortRank(s.rank))}</td><td>${s.last.toLocaleString()}</td><td>${fmtNs(s.caused_ns)}</td><td>${fmtNs(s.spent_ns)}</td></tr>`).join("")}</table>
      <p class="small">"Last to arrive": collectives where this rank came last and another waited ${thr(this.v.idx.thresholds.wait_ms)} ms or more. Collectives are matched by their order in the step; steps whose ranks ran different numbers of them are left out.</p>`;
  }
  draw() {
    const r = this.data, c = $("#rkcv");
    if (!r || !c || r.error) return;
    const W = Math.max(400, c.parentElement.clientWidth - 4), lane = 46, H = 26 + r.ranks.length * lane + 6, dpr = window.devicePixelRatio || 1;
    c.width = W * dpr; c.height = H * dpr; c.style.width = W + "px"; c.style.height = H + "px";
    const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = pal["--surface"]; g.fillRect(0, 0, W, H);
    const L = 96, PW = W - L - 8, T = r.longest || r.period_ns, X = (t) => L + (t / T) * PW;
    const font = getComputedStyle(document.body).fontFamily;
    g.font = "10px " + font;
    let tick = 1; const target = T / (PW / 90);
    for (let p = 1; p < 1e13; p *= 10) { const s = [1, 2, 5].find((k) => k * p >= target); if (s) { tick = s * p; break; } }
    for (let t = 0; t <= T; t += tick) { g.fillStyle = pal["--grid"]; g.fillRect(X(t), 14, 1, H - 16); g.fillStyle = pal["--muted"]; g.fillText(fmtNs(t), X(t) + 3, 10); }
    // the longest-waiting collective: its end on every rank
    let maxw = null;
    for (const k of r.ranks) for (const cl of k.colls) if (!maxw || cl.wait > maxw.wait) maxw = cl;
    r.ranks.forEach((k, j) => {
      const y = 22 + j * lane, m = this.v.idx.metas[k.p];
      g.fillStyle = pal["--ink"]; g.font = "600 11.5px " + font; g.fillText(shortRank(k.label), 4, y + 14);
      g.font = "10px " + font; g.fillStyle = pal["--ink-2"];
      const wait = Math.max(0, ...k.colls.map((cl) => cl.wait));
      g.fillText(k.p === r.last ? "last to arrive" : wait ? `wait ${fmtNs(wait)}` : "", 4, y + 28);
      const n = k.busy.length, bw = k.len / n;
      for (let b = 0; b < n; b++) {
        if (!k.busy[b]) continue;
        const hh = Math.max(2, k.busy[b] / 100 * 24);
        g.fillStyle = catColor(m.categories[k.top[b]] || "other");
        g.fillRect(X(b * bw), y + 2 + 24 - hh, Math.max(X((b + 1) * bw) - X(b * bw), 1), hh);
      }
      for (const id of k.idle) hatch(g, X(id.at), y + 2, X(id.at + id.ns) - X(id.at), 24, pal["--muted"], 0.15);
      for (const cl of k.colls) hatch(g, X(cl.at), y + 2, Math.max(X(cl.at + cl.wait) - X(cl.at), 2), 24, pal["--c-comm"]);
      for (const bl of k.blocks) {
        g.fillStyle = pal["--s-crit"]; g.fillRect(X(Math.max(0, bl.at)), y + 29, Math.max(X(bl.at + bl.ns) - X(Math.max(0, bl.at)), 2), 6);
        g.fillStyle = pal["--ink-2"]; g.fillText(`host blocked ${fmtNs(bl.ns)} (${bl.op})`, X(Math.max(0, bl.at)) + 2, y + 44);
      }
      if (k.idle.length && !k.blocks.length) { g.fillStyle = pal["--ink"]; g.fillText(`GPU idle ${fmtNs(k.idle.reduce((a, b) => a + b.ns, 0))}`, X(k.idle[0].at) + 4, y + 17); }
    });
    if (maxw) {
      const end = maxw.at + maxw.ns;
      g.strokeStyle = pal["--ink"]; g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(end), 16); g.lineTo(X(end), H - 4); g.stroke(); g.lineWidth = 1;
      g.fillStyle = pal["--ink"]; g.fillText(`collective #${maxw.ordinal} ends`, Math.min(X(end) + 4, W - 120), H - 6);
    }
  }
}

// -- Run: facts, checks, what was recorded ------------------------------------------------------------
export class RunTab {
  constructor(d) { this.d = d; this.v = d.v; this.facts = null; }
  async render() {
    const v = this.v, el = $("#tab-run");
    const f = this.facts || (this.facts = await api("/api/run"));
    const rj = f.run_json || {};
    const facts = [["run", esc(v.idx.run)], ["platform", esc(f.platform || "")], ["processes", (f.processes || []).length], ["steps", (f.steps || 0).toLocaleString()],
      ["index", `version ${f.version} · built in ${f.built_s} s`], ["Stats tab", f.stats ? "birdeye's table indexed" : `<span class="warn">not indexed</span> ${esc(f.stats_error || "")}`],
      ["tiles", f.native ? "C++ bucketing" : `<span class="warn">numpy: zoomed-out tiles of a large run take seconds</span>; build <code class="mono">runtime/build_view.sh</code> on this node`]];
    for (const k of ["command", "model", "image", "commit", "ruppell", "tool_digest", "synthetic"]) if (rj[k] !== undefined) facts.push([k, `<span class="mono">${esc(Array.isArray(rj[k]) ? rj[k].join(" ") : typeof rj[k] === "object" ? JSON.stringify(rj[k]) : rj[k])}</span>`]);
    const P = f.processes || [];
    const kinds = [["cpu_ops", "CPU op tree", "RUPPELL_CPU_OPS"], ["copies", "copies and fills", "RUPPELL_COPIES"], ["ranges", "NVTX / ROCTX ranges", "RUPPELL_NVTX"],
      ["collectives", "collective calls", "an adapter's collectives"], ["nccl", "NCCL / RCCL record", "ruppell's NCCL plugin"], ["counters", "hardware counters", "gray-parrot"]];
    const yes = '<span class="pass">✓</span>', no = '<span class="hint">—</span>';
    // counters: recorded only where a sample, a per-kernel value or a counter step exists (a refused
    // session leaves an empty file); the reason it was refused, from the tool's meta
    const ctrInfo = (p) => {
      const c = p.counters || {}, m = c.meta || {};
      const has = (c.device_samples || 0) > 0 || (c.per_kernel || 0) > 0 || (c.counter_steps || []).length > 0;
      const why = (m.device && m.device.refused) || m.refused || null;
      return { has, why };
    };
    const cell = (p, k) => {
      if (k === "counters") {
        const c = ctrInfo(p);
        if (c.has) return yes;
        return c.why ? `<span class="warn" title="${esc(c.why)}">refused</span>` : no;
      }
      return (p.recorded || {})[k] ? yes : no;
    };
    const refused = P.map((p) => ctrInfo(p).why).filter(Boolean);
    const rec = `<table class="grid"><tr><th class="l">record</th>${P.map((p) => `<th>${esc(shortRank(p.label))}</th>`).join("")}<th class="l">turned on by</th></tr>
      ${kinds.map(([k, l, how]) => `<tr><td class="l">${l}</td>${P.map((p) => `<td>${cell(p, k)}</td>`).join("")}<td class="l small">${esc(how)}</td></tr>`).join("")}</table>
      ${refused.length ? `<p class="small"><span class="warn">Counters were asked for and refused</span>: ${esc([...new Set(refused)].join("; "))}</p>` : ""}
      <p class="small">An empty row on the timeline is idle only where its record was on.</p>`;
    const chk = (ok) => (ok === true ? '<span class="status st-good">✓ pass</span>' : ok === false ? '<span class="status st-warning">● check</span>' : no);
    const rows = [];
    for (const p of P) {
      const r = p.report || {}, g = r.graph_summary || {}, s = r.steps || {}, dsp = r.dispatches || {};
      const oneStep = s.kernels_inside_more_than_one_step === undefined ? null : !s.kernels_inside_more_than_one_step && !s.kernels_straddling_a_step_end;
      rows.push(`<tr><td class="l">${esc(shortRank(p.label))}</td><td>${(dsp.work ?? dsp.total ?? 0).toLocaleString()}</td><td>${r.attributed_share != null ? r.attributed_share.toFixed(5) : ""}</td>
        <td>${r.dropped_records ?? ""}</td><td>${chk(r.records_complete)}</td><td>${g.replays != null ? `${(g.replays_joined ?? 0).toLocaleString()} of ${g.replays.toLocaleString()}` : ""}</td>
        <td>${chk(oneStep)}</td><td>${(s.kernels_outside_any_step ?? "").toLocaleString()}</td></tr>`);
    }
    // NCCL's record and gray-parrot's counters, per rank, when the run has them
    const nc = P.filter((p) => p.nccl);
    const ncHtml = nc.length ? `<h3 style="margin-top:12px">NCCL / RCCL record</h3><table class="grid"><tr><th class="l">rank</th><th>launches</th><th>paired</th><th>by</th><th>names agree</th><th>unpaired kernels</th></tr>
      ${nc.map((p) => { const n = p.nccl; return `<tr><td class="l">${esc(shortRank(p.label))}</td><td>${(n.eager_tasks ?? 0).toLocaleString()}</td><td>${(n.paired ?? 0).toLocaleString()}</td><td>${esc(n.paired_by || "")}</td><td>${n.names_agree ?? ""}</td><td class="${n.unpaired_kernels ? "warn" : ""}">${n.unpaired_kernels ?? ""}</td></tr>`; }).join("")}</table>` : "";
    const gc = P.filter((p) => p.counters);
    const gcHtml = gc.length ? `<h3 style="margin-top:12px">Counters (gray-parrot)</h3><table class="grid"><tr><th class="l">rank</th><th class="l">scope</th><th>device samples</th><th>per-kernel values</th><th>counter steps</th></tr>
      ${gc.map((p) => { const c = p.counters, m = c.meta || {}; return `<tr><td class="l">${esc(shortRank(p.label))}</td><td class="l">${esc(m.scope || "")}${m.device ? ` · samples at ${((m.device.rate_hz || 0) / 1000).toFixed(0)} kHz` : ""}</td><td>${(c.device_samples || 0).toLocaleString()}</td><td>${(c.per_kernel || 0).toLocaleString()}</td><td>${(c.counter_steps || []).length}</td></tr>`; }).join("")}</table>
      <p class="small">Counter steps are left out of every time, table and rule: counting serialized their kernels.</p>` : "";
    const merge = f.merge || {};
    const agree = merge.step_ids_identical_across_ranks === undefined ? "not checked (fewer than two ranks with engine steps)" :
      merge.step_ids_identical_across_ranks && !merge.fingerprint_mismatches ? '<span class="pass">✓</span> step ids and fingerprints are identical on every rank' :
      `<span class="warn">differ</span>: ${merge.fingerprint_mismatches || 0} fingerprint mismatches, first divergent step ${esc(merge.first_divergent_step ?? "–")}`;
    el.innerHTML = `<div class="cols" style="grid-template-columns:minmax(0,1fr) minmax(0,1.5fr) minmax(0,1fr)"><div><h3>Run</h3><div class="kv">${facts.map(([a, b]) => `<div>${a}</div><div>${b}</div>`).join("")}</div></div>
      <div style="overflow-x:auto"><h3>Checks</h3><table class="grid"><tr><th class="l">rank</th><th>kernels</th><th>attributed</th><th>dropped</th><th>complete</th><th>replays joined</th><th>one step each</th><th>outside steps</th></tr>${rows.join("")}</table>
      <p class="small">Across ranks: ${agree}.</p>${ncHtml}</div>
      <div style="overflow-x:auto"><h3>What was recorded</h3>${rec}${gcHtml}</div></div>`;
  }
}

// -- Compare: this run against another (--compare), by kind of step and batch -----------------------
export class Compare {
  constructor(d) { this.d = d; this.v = d.v; this.data = null; }
  async render() {
    const el = $("#tab-compare");
    if (!this.v.idx.compare) {
      el.innerHTML = `<p class="hint">Compare puts two runs side by side, by kind of step and by batch rather than by time (two servers share no clock).</p>
        <p>Start the viewer with a second indexed run: <code class="mono">python -m ruppell view RUN --compare OTHER_RUN</code></p>`;
      return;
    }
    el.innerHTML = `<p class="hint">comparing…</p>`;
    const c = this.data || (this.data = await api("/api/compare"));
    if (c.error) { el.innerHTML = `<p class="warn">${esc(c.error)}</p>`; return; }
    const A = c.a.label, B = c.b.label;
    const pctd = (a, b) => (a && b ? `${b >= a ? "+" : ""}${(100 * (b - a) / a).toFixed(1)}%` : "");
    const row = (label, a, b, f, delta = true) => `<tr><td class="l">${label}</td><td>${a == null ? "–" : f(a)}</td><td>${b == null ? "–" : f(b)}</td><td>${delta && a != null && b != null ? pctd(a, b) : ""}</td></tr>`;
    const kinds = c.kinds.map((k) => {
      const a = k.a || {}, b = k.b || {};
      return `<tr><td class="l" colspan="4" style="padding-top:8px">${kindPill(k.kind)}</td></tr>` +
        row("steps", a.steps, b.steps, (x) => x.toLocaleString(), false) +
        row("share of step time", a.share, b.share, pct, false) +
        row("period p50", a.period_p50_ns, b.period_p50_ns, fmtNs) + row("period p90", a.period_p90_ns, b.period_p90_ns, fmtNs) +
        row("GPU busy p50", a.busy_p50, b.busy_p50, pct, false) + row("rows p50", a.rows_p50, b.rows_p50, (x) => x.toLocaleString()) +
        row("collective wait, total", a.wait_ns, b.wait_ns, fmtNs) + row("GPU idle in gaps, total", a.idle_ns, b.idle_ns, fmtNs) +
        row("steps with a host block", a.host_blocks, b.host_blocks, (x) => x.toLocaleString(), false);
    }).join("");
    const batches = c.batches.filter((x) => x.a_steps || x.b_steps).map((x) => `<tr><td class="l">${kindPill(x.kind)}</td><td>${esc(x.rows)}</td><td>${x.a_steps}</td><td>${x.b_steps}</td>
      <td>${x.a_p50_ns != null ? fmtNs(x.a_p50_ns) : "–"}</td><td>${x.b_p50_ns != null ? fmtNs(x.b_p50_ns) : "–"}</td><td>${x.a_p50_ns && x.b_p50_ns ? pctd(x.a_p50_ns, x.b_p50_ns) : ""}</td></tr>`).join("");
    const mods = Object.entries(c.modules).map(([k, m]) => {
      const mx = Math.max(0.001, ...m.rows.flatMap((r) => [(r.a || {}).share || 0, (r.b || {}).share || 0]));
      return `<h3 style="margin-top:10px">${kindPill(k)} GPU time by module, first rank <span class="small">(${m.steps[0]} and ${m.steps[1]} steps)</span></h3>
        <table class="grid"><tr><th class="l">module</th><th class="l">${esc(A)} · ${esc(B)}</th><th>${esc(A)}</th><th>${esc(B)}</th><th>per step</th></tr>
        ${m.rows.map((r) => { const a = (r.a || {}).share || 0, b = (r.b || {}).share || 0, na = (r.a || {}).ns_per_step, nb = (r.b || {}).ns_per_step;
          return `<tr data-key="${esc(r.key)}"><td class="l">${esc(r.key)}</td><td class="l"><span class="bar-in" style="background:${pal["--ink-2"]};opacity:.45;width:${Math.round(110 * a / mx)}px"></span><br><span class="bar-in" style="background:${pal["--ink"]};width:${Math.round(110 * b / mx)}px"></span></td>
            <td>${pct(a)}</td><td>${pct(b)}</td><td>${na != null && nb != null ? `${fmtNs(na)} → ${fmtNs(nb)}` : ""}</td></tr>`; }).join("")}</table>`;
    }).join("");
    el.innerHTML = `<div class="toolbar"><span><b>${esc(A)}</b> <span class="small">${esc(c.a.run)} · ${c.a.ranks} ranks · ${c.a.steps.toLocaleString()} steps</span></span>
      <span>against <b>${esc(B)}</b> <span class="small">${esc(c.b.run)} · ${c.b.ranks} ranks · ${c.b.steps.toLocaleString()} steps</span></span>
      <span class="hint">counter steps left out · change is ${esc(B)} against ${esc(A)}</span></div>
      <div class="cols" style="grid-template-columns:minmax(0,1fr) minmax(0,1fr) minmax(0,1.2fr)">
      <div><h3>By kind of step</h3><table class="grid"><tr><th class="l"></th><th>${esc(A)}</th><th>${esc(B)}</th><th>change</th></tr>${kinds}</table></div>
      <div><h3>By batch: step period at the same rows</h3><table class="grid"><tr><th class="l">kind</th><th>rows</th><th>${esc(A)} steps</th><th>${esc(B)} steps</th><th>${esc(A)} p50</th><th>${esc(B)} p50</th><th>change</th></tr>${batches}</table>
        <p class="small">Steps of one kind with the same number of rows (in powers of two) do comparable work, so their periods compare directly.</p></div>
      <div>${mods || '<p class="hint">No kind of step is in both runs.</p>'}<p class="small">light bar ${esc(A)} · solid bar ${esc(B)}; click a module to highlight it on the timeline</p></div></div>`;
    el.querySelectorAll("tr[data-key]").forEach((tr) => (tr.onclick = () => this.d.highlightKey(tr.dataset.key)));
  }
}
