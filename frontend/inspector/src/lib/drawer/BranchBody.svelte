<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<script lang="ts">
  import { fmtNum, fmtTime } from "../format";
  import { branchTone, healthLabel, testTone, toneClass } from "../health";
  import JsonTree from "../JsonTree.svelte";
  import type { InspectorStore } from "../store.svelte";
  import DataTable from "../tabs/DataTable.svelte";
  import { shortId, type Col } from "../tabs/rows";
  import type { Branch, BranchEdge, Commit, Decision, Test } from "../types";
  import type { UiState } from "../ui.svelte";
  import { branchLine, quietUntil } from "../graph/nodes";
  import { sessionTick } from "../now.svelte";
  import ArtifactLinks from "./ArtifactLinks.svelte";
  import { artifactsNaming, branchRelated } from "./related";
  import Section from "./Section.svelte";

  let { branch, store, ui }: { branch: Branch; store: InspectorStore; ui: UiState } = $props();

  const rel = $derived(branchRelated(branch.branch, store.view!, store.streams.decision));
  const files = $derived(artifactsNaming(store.artifacts, branch.branch));
  const tick = sessionTick(() => store);

  const testCols: Col<Test>[] = [
    { head: "test", text: (t) => shortId(t.request_id), cls: "mono" },
    { head: "purpose", text: (t) => t.purpose },
    { head: "health", text: (t) => healthLabel(t.health), cls: (t) => toneClass(testTone(t.health)) },
    { head: "conclusion", text: (t) => t.conclusion },
  ];
  const edgeCols: Col<BranchEdge>[] = [
    { head: "time", text: (e) => fmtTime(e.at) },
    { head: "kind", text: (e) => e.kind },
    { head: "from", text: (e) => e.source },
    { head: "to", text: (e) => e.target },
    { head: "commit", text: (e) => shortId(e.commit), cls: "mono" },
  ];
  const commitCols: Col<Commit>[] = [
    { head: "commit", text: (c) => shortId(c.commit_id), cls: "mono" },
    { head: "gain", text: (c) => `${fmtNum(c.gain_pct, 2)}%` },
    { head: "merged into", text: (c) => shortId(c.merged_into), cls: "mono" },
    { head: "last merge", text: (c) => c.last_merge?.outcome },
  ];
  const decisionCols: Col<Decision>[] = [
    { head: "time", text: (d) => fmtTime(d.at) },
    { head: "kind", text: (d) => d.kind },
    { head: "reason", text: (d) => d.reason, cls: "trunc" },
  ];
</script>

<p>
  {#if ui.filter === branch.branch}
    The timeline and tabs are filtered to this branch; pick it in the graph again to clear.
  {:else}
    <button class="link" onclick={() => ui.toggleFilter(branch.branch)}
      >Filter the timeline and tabs to this branch</button
    >
  {/if}
</p>
<p>
  <b class={toneClass(branchTone(branch))}>{branchLine(branch, rel.tests, quietUntil(store.view!, tick.current))}</b>
</p>
<p class="muted">
  {branch.origin} branch, opened {fmtTime(branch.opened_at)}{#if branch.stopped_at != null}, stopped {fmtTime(
      branch.stopped_at,
    )}{/if}; head <span class="mono">{shortId(branch.head_commit)}</span>
</p>
{#if branch.crashed_out}<p class="h-crashed">Its specialist gave up after crashing again and again.</p>{/if}
{#if branch.last_output_at != null}
  <p class="muted">
    The log quiet time is how long its specialist has written neither its process log nor its dsh session log; a
    specialist waiting for a test or on a long tool call writes nothing meanwhile.
  </p>
{/if}
{#if branch.probations}<p>Held through {branch.probations} stall(s) on probation.</p>{/if}
<Section title="Record" open={false} testid="dr-record"><JsonTree value={branch} /></Section>
<Section title="Tests ({rel.tests.length})">
  <DataTable
    rows={rel.tests}
    cols={testCols}
    key={(t) => t.request_id}
    onpick={(t) => ui.follow({ kind: "test", id: t.request_id })}
  />
</Section>
<Section title="Forks and merges ({rel.edges.length})">
  <DataTable rows={rel.edges} cols={edgeCols} key={(e) => `${e.kind}|${e.source}|${e.target}|${e.commit}`} />
</Section>
{#if rel.commits.length}
  <Section title="Commits ({rel.commits.length})">
    <DataTable
      rows={rel.commits}
      cols={commitCols}
      key={(c) => c.commit_id}
      onpick={(c) => ui.follow({ kind: "raw", title: `Commit ${shortId(c.commit_id)}`, data: c })}
    />
  </Section>
{/if}
<Section title="Decisions ({rel.decisions.length})">
  <DataTable rows={rel.decisions} cols={decisionCols} onpick={(d) => ui.follow({ kind: "decision", item: d })} />
</Section>
<Section title="Artifacts ({files.length})" testid="dr-artifacts"><ArtifactLinks list={files} {ui} /></Section>

<style>
  p {
    margin: 0.3rem 0;
    font-size: 12.5px;
  }
</style>
