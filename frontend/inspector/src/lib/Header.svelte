<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<script lang="ts">
  import { flip } from "svelte/animate";
  import { fly } from "svelte/transition";
  import { fmtNum, fmtTime } from "./format";
  import { ms } from "./motion";
  import { sessionClock } from "./now.svelte";
  import { runEnd, schedulerStatus } from "./run";
  import { theme } from "./theme.svelte";
  import RunInfo from "./RunInfo.svelte";
  import type { InspectorStore } from "./store.svelte";

  let { store }: { store: InspectorStore } = $props();

  const view = $derived(store.view);
  const clock = $derived(view?.clock);
  const replay = $derived(clock?.mode === "replay");
  const mode = $derived(
    clock?.mode === "replay" ? `replay ×${clock.speed}${clock.paused ? " (paused)" : ""}` : clock ? "live" : "",
  );
  const scheduler = $derived(view ? schedulerStatus(view.run, replay) : null);
  const end = $derived(view ? runEnd(view.run, replay) : null);
  const spend = $derived.by(() => {
    const sm = view?.summary;
    if (!sm || sm.llm_usd == null) return "–";
    return `$${fmtNum(sm.llm_usd, 2)} LLM · ${fmtNum(sm.gpu_hours, 2)} GPU h · ${fmtNum(sm.held_card_hours, 2)} held card h`;
  });

  // The clock line runs on its own between server updates.
  const clockNow = sessionClock(() => store);
</script>

<header>
  <div class="row">
    <span class="title">Hyperloom Inspector</span>
    {#if mode}<span class="pill">{mode}</span>{/if}
    <span class="muted" data-testid="connection">{store.connection}</span>
    <span class="kv">session <b class="mono">{view?.run.session_id ?? "–"}</b></span>
    <span class="kv">phase <b data-testid="phase">{view?.summary.phase || "–"}</b></span>
    <span class="kv">scheduler <b class={scheduler?.cls} data-testid="scheduler">{scheduler?.text ?? "–"}</b></span>
    <span class="kv">run end <b class={end?.cls} data-testid="run-end">{end?.text ?? "–"}</b></span>
    <span class="kv" title="LLM dollars, GPU hours of the tests and card hours held outside them"
      >spend <b data-testid="spend">{spend}</b></span
    >
    <span class="kv">clock <b class="mono">{fmtTime(clockNow.current)}</b></span>
    <button
      class="theme"
      data-testid="theme"
      title="Colour theme: follow the system, light or dark (remembered in this browser)"
      onclick={() => theme.cycle()}>theme: {theme.current === "system" ? "auto" : theme.current}</button
    >
  </div>
  {#if store.badges.length}
    <div class="row badges" data-testid="badges">
      {#each store.badges as b (b.text)}
        <span class="badge {b.level}" in:fly={{ y: -6, duration: ms(250) }} animate:flip={{ duration: ms(250) }}
          >{b.text}</span
        >
      {/each}
    </div>
  {/if}
  {#if view}<RunInfo {view} />{/if}
</header>

<style>
  header {
    padding: 8px 12px;
    background: var(--panel);
    border-bottom: 1px solid var(--line);
  }
  .row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 14px;
    align-items: center;
  }
  .badges {
    margin-top: 6px;
  }
  .title {
    font-weight: 600;
    font-size: 15px;
  }
  .kv {
    color: var(--muted);
  }
  .kv b {
    color: var(--fg);
    font-weight: 600;
  }
  .kv b.h-ok {
    color: var(--ok);
  }
  .kv b.h-running {
    color: var(--running);
  }
  .kv b.h-stalled {
    color: var(--stalled);
  }
  .kv b.muted,
  .kv b.h-idle {
    color: var(--muted);
  }
  .pill {
    padding: 1px 8px;
    border-radius: 10px;
    border: 1px solid var(--line);
    font-size: 12px;
  }
  .badge {
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 12px;
  }
  .badge.error {
    background: color-mix(in srgb, var(--crashed) 22%, transparent);
  }
  .badge.warning {
    background: color-mix(in srgb, var(--stalled) 22%, transparent);
  }
  .badge.info {
    background: color-mix(in srgb, var(--accent) 18%, transparent);
  }
  .theme {
    margin-left: auto;
    font: inherit;
    font-size: 12px;
    color: var(--muted);
    background: var(--panel2);
    border: 1px solid var(--line);
    border-radius: 4px;
    padding: 1px 8px;
    cursor: pointer;
  }
</style>
