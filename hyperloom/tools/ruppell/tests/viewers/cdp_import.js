// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
(function () {
  const data = __TRACE__;
  const m = new tr.Model();
  const opts = new tr.importer.ImportOptions();
  opts.showImportWarnings = false;
  const imp = new tr.importer.Import(m, opts);
  imp.importTraces([data]);
  let slices = 0, threads = 0;
  const cats = {};
  for (const t of m.getAllThreads()) {
    threads++;
    slices += t.sliceGroup.slices.length;
    for (const s of t.sliceGroup.slices) cats[s.category] = (cats[s.category] || 0) + 1;
  }
  return JSON.stringify({
    importer: 'chrome://tracing (Catapult trace viewer)',
    processes: Object.keys(m.processes).length,
    threads: threads,
    slices: slices,
    slices_by_category: cats,
    flows: m.flowEvents.length,
    warning_count: m.importWarnings.length,
    warnings: m.importWarnings.map(w => w.type + ': ' + w.message).slice(0, 10),
  });
})()
