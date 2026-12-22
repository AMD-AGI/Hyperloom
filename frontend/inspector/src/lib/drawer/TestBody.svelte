<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<script lang="ts">
  import { fmtTime } from "../format";
  import { healthLabel, testTone, toneClass } from "../health";
  import JsonTree from "../JsonTree.svelte";
  import type { InspectorStore } from "../store.svelte";
  import DataTable from "../tabs/DataTable.svelte";
  import type { Col } from "../tabs/rows";
  import type { Decision, Test } from "../types";
  import type { UiState } from "../ui.svelte";
  import ArtifactLinks from "./ArtifactLinks.svelte";
  import { artifactsNaming, decisionsNaming } from "./related";
  import Section from "./Section.svelte";

  let { test, store, ui }: { test: Test; store: InspectorStore; ui: UiState } = $props();

  const decisions = $derived(decisionsNaming(store.streams.decision, test.request_id));
  const files = $derived(artifactsNaming(store.artifacts, test.request_id));
  const times = $derived(
    (
      [
        ["requested", test.requested_at],
        ["started", test.started_at],
        ["finished", test.finished_at],
        ["measured", test.measured_at],
        ["judged", test.judged_at],
        ["withdrawn", test.withdrawn_at],
      ] as const
    ).filter(([, t]) => t != null),
  );
  const why = $derived([test.failure_class, test.failure_reason, test.withdrawal_reason].filter(Boolean).join(" · "));

  const decisionCols: Col<Decision>[] = [
    { head: "time", text: (d) => fmtTime(d.at) },
    { head: "kind", text: (d) => d.kind },
    { head: "reason", text: (d) => d.reason, cls: "trunc" },
  ];
</script>

<p class="head">
  <b class={toneClass(testTone(test.health))}>{healthLabel(test.health)}</b>
  <span>{test.kind} · {test.purpose} · {test.state}{test.validity ? ` (${test.validity})` : ""}</span>
  <span
    >on <button class="link" onclick={() => ui.follow({ kind: "branch", id: test.branch })}>{test.branch}</button></span
  >
</p>
{#if why}<p data-testid="dr-why">{why}</p>{/if}
<p class="muted mono">parent {test.parent_commit}</p>
{#if test.conclusion}
  <p>
    concluded <b>{test.conclusion}</b>{#if test.commit_id}, commit <span class="mono">{test.commit_id}</span>{/if}
  </p>
{/if}
<p class="muted">{times.map(([what, t]) => `${what} ${fmtTime(t)}`).join(" · ")}</p>
<Section title="Record" open={false} testid="dr-record"><JsonTree value={test} /></Section>
<Section title="Decisions naming it ({decisions.length})">
  <DataTable rows={decisions} cols={decisionCols} onpick={(d) => ui.follow({ kind: "decision", item: d })} />
</Section>
<Section title="Artifacts ({files.length})" testid="dr-artifacts"><ArtifactLinks list={files} {ui} /></Section>

<style>
  .head {
    display: flex;
    gap: 0.6rem;
    align-items: baseline;
  }
  p {
    margin: 0.3rem 0;
    font-size: 12.5px;
  }
</style>
