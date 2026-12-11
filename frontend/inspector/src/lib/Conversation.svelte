<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<!-- The prompt, reply and error of one judge call, looked up by its number in the judge's log. -->
<script lang="ts">
  import { fade } from "svelte/transition";
  import { fetchConversation } from "./api";
  import { fmtTime } from "./format";
  import { ms } from "./motion";
  import type { JudgeConversation } from "./types";

  let { callId }: { callId: number } = $props();

  let rec = $state.raw<JudgeConversation | null>(null);
  let error = $state("");
  let loading = $state(false);
  let seq = 0;
  $effect(() => {
    const id = callId;
    const mine = ++seq;
    rec = null;
    error = "";
    loading = true;
    fetchConversation(id)
      .then((r) => mine === seq && (rec = r))
      .catch((e: unknown) => mine === seq && (error = e instanceof Error ? e.message : String(e)))
      .finally(() => mine === seq && (loading = false));
  });
</script>

<div class="conv" data-testid="conversation">
  {#if loading}
    <p class="muted">loading the conversation…</p>
  {:else if error}
    <p class="muted">{error}</p>
  {:else if rec}
    <div in:fade={{ duration: ms(200) }}>
      <p class="muted">at {fmtTime(rec.at)}</p>
      {#if rec.error}<p class="h-crashed" data-testid="conv-error">{rec.error}</p>{/if}
      <details>
        <summary>prompt <span class="muted">({rec.prompt.length.toLocaleString()} chars)</span></summary>
        <pre data-testid="conv-prompt">{rec.prompt}</pre>
      </details>
      <details open>
        <summary>reply</summary>
        <pre data-testid="conv-reply">{rec.reply || "(none)"}</pre>
      </details>
    </div>
  {/if}
</div>

<style>
  .conv p {
    margin: 0.3rem 0;
  }
  summary {
    cursor: pointer;
    margin: 0.3rem 0;
    font-weight: 600;
  }
  pre {
    margin: 0 0 0.5rem;
    padding: 0.5rem;
    max-height: 22rem;
    overflow: auto;
    background: var(--panel2);
    border-radius: 6px;
    font-family: var(--mono);
    font-size: 11.5px;
    white-space: pre-wrap;
    word-break: break-word;
  }
</style>
