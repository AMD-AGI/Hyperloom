<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<script lang="ts">
  import { fmtTime } from "../format";
  import type { InspectorStore } from "../store.svelte";
  import type { JudgeCall } from "../types";
  import type { UiState } from "../ui.svelte";
  import DataTable from "./DataTable.svelte";
  import { judgeRows, type Col } from "./rows";

  let { store, ui }: { store: InspectorStore; ui: UiState } = $props();

  const rows = $derived(judgeRows(store.view!.judge_calls));
  const cols: Col<JudgeCall>[] = [
    { head: "call", text: (c) => c.call_id },
    { head: "time", text: (c) => fmtTime(c.at) },
    { head: "outcome", text: (c) => (c.failed ? "failed" : "answered"), cls: (c) => (c.failed ? "h-crashed" : "") },
  ];
</script>

<p class="muted">{rows.length} judge call(s), newest first; pick one to read its prompt and reply</p>
<DataTable
  testid="judge-calls"
  {rows}
  {cols}
  key={(c) => c.call_id}
  onpick={(c) => ui.select({ kind: "judge", id: c.call_id })}
  selected={(c) => ui.selection?.kind === "judge" && ui.selection.id === c.call_id}
/>

<style>
  p {
    margin: 0.4rem 0;
    font-size: 12px;
  }
</style>
