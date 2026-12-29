<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<script lang="ts">
  import { fmtTime } from "../format";
  import type { InspectorStore } from "../store.svelte";
  import type { Decision } from "../types";
  import type { UiState } from "../ui.svelte";
  import DataTable from "./DataTable.svelte";
  import { decisionRows, type Col } from "./rows";

  let { store, ui }: { store: InspectorStore; ui: UiState } = $props();

  const rows = $derived(decisionRows(store.streams.decision, ui.filter));
  const cols: Col<Decision>[] = [
    { head: "time", text: (d) => fmtTime(d.at) },
    { head: "kind", text: (d) => d.kind },
    { head: "branch", text: (d) => d.branch },
    { head: "reason", text: (d) => d.reason, cls: "trunc" },
  ];
</script>

<p class="muted">{rows.length} decision(s) of the scheduler, newest first</p>
<DataTable
  testid="decisions-table"
  {rows}
  {cols}
  onpick={(d) => ui.select({ kind: "decision", item: d })}
  selected={(d) => ui.selection?.kind === "decision" && ui.selection.item === d}
/>

<style>
  p {
    margin: 0.4rem 0;
    font-size: 12px;
  }
</style>
