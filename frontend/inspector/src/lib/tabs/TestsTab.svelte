<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<script lang="ts">
  import { fmtTime } from "../format";
  import { healthLabel, testTone, toneClass } from "../health";
  import type { InspectorStore } from "../store.svelte";
  import type { Test } from "../types";
  import type { UiState } from "../ui.svelte";
  import DataTable from "./DataTable.svelte";
  import { shortId, testRows, type Col } from "./rows";

  let { store, ui }: { store: InspectorStore; ui: UiState } = $props();

  const tests = $derived(testRows(store.view!.tests, ui.filter));
  const ended = (t: Test) => t.measured_at ?? t.withdrawn_at;

  const cols: Col<Test>[] = [
    { head: "test", text: (t) => shortId(t.request_id), cls: "mono" },
    { head: "branch", text: (t) => t.branch },
    { head: "kind", text: (t) => t.kind },
    { head: "purpose", text: (t) => t.purpose },
    { head: "health", text: (t) => healthLabel(t.health), cls: (t) => toneClass(testTone(t.health)) },
    { head: "state", text: (t) => t.state },
    { head: "conclusion", text: (t) => t.conclusion },
    { head: "requested", text: (t) => fmtTime(t.requested_at) },
    { head: "measured / withdrawn", text: (t) => (ended(t) == null ? "" : fmtTime(ended(t))) },
    { head: "why", text: (t) => t.failure_reason || t.withdrawal_reason, cls: "trunc" },
  ];
</script>

<p class="muted">{tests.length} test(s), newest first</p>
<DataTable
  testid="tests-table"
  rows={tests}
  {cols}
  key={(t) => t.request_id}
  onpick={(t) => ui.select({ kind: "test", id: t.request_id })}
  selected={(t) => ui.selection?.kind === "test" && ui.selection.id === t.request_id}
/>

<style>
  p {
    margin: 0.4rem 0;
    font-size: 12px;
  }
</style>
