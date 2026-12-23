# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""claude_loop — Harness-owned lifecycle with agent-driven decisions.

The harness owns all mechanics: server start/stop, bench, git commit/revert.
The agent only decides what to change and edits arbor/config.json.
The critic independently verifies the result.

Flow:
  1. Harness: escalation check, render program (knowledge + ledger + history)
  2. Agent: reads program, edits, emits CLASS + LEDGER lines, says DONE
  3. Harness: commits. A read-only PROBE stops here — no server run.
  4. Harness: stops server, starts server, waits healthy, runs bench
  5. Harness: persists ledger records, then the GATE decides mechanically
     using the declared claim class → KEEP / PROBE / REVERT
  6. Critic: audits diff and class honesty; may only downgrade to REVERT
  7. Harness: applies decision
"""

from __future__ import annotations

# The library names the module bound that the entry's own code does not use, bound as before:
# every name the module had, it still has, and a test reaches a library through it.
import asyncio as asyncio
import contextvars as contextvars
import inspect as inspect
import json as json
import logging as logging
import os as os
import re as re
import shlex as shlex
import subprocess as subprocess
import sys as sys
import time as time
import traceback as traceback
from dataclasses import dataclass as dataclass
from dataclasses import field as field
from dataclasses import replace as replace
from pathlib import Path as Path
from typing import Any as Any
from arbor import chapters as chapters
from arbor import checkpoints as checkpoints
from arbor import component as component
from arbor import frameworks as frameworks
from arbor import lifecycle as lifecycle
from arbor import rawline as rawline
from arbor import secret_env as secret_env
from arbor.policy.claude_loop.turn import oc as oc
from arbor.policy.claude_loop.shapes import _owed as _owed
from arbor.policy.claude_loop.prompts import _decisions as _decisions
from arbor.policy.claude_loop.turn import _turn_metrics as _turn_metrics
from arbor.measure.integrity import snapshot_digests as snapshot_digests
from arbor.measure.integrity import verify_unchanged as verify_unchanged
from arbor.measure.intents import ALL_NAMES as ALL_NAMES
from arbor.policy.claude_loop.prompts import _fill_intents as _fill_intents
from arbor.measure.intents import resolve as resolve
from arbor.pack import load_campaign as load_campaign
from arbor.pack import render_program as render_program
from arbor.policy.claude_loop.prompts import _turn_waits as _turn_waits
from arbor.state import CampaignState as CampaignState
from arbor.state import Recorded as Recorded

# Every name of every part, given back by an import: `arbor.policy.claude_loop.<name>` is the part's own object.
# But four, which a function of their part binds again (`global`): `_TURN_MODELS`, `_WAIT_NOTES` and
# `_unreachable` (turn.py) and `_owed_unchecked_said` (owed.py). A copy here would stay what it was at the
# import, so there is none: they are read and set on their part.
from arbor.policy.claude_loop.values import (
    _logger as _logger,
    _THREE as _THREE,
    _THIRDS as _THIRDS,
    _PCT_DECIMALS as _PCT_DECIMALS,
    _MINUTE_S as _MINUTE_S,
    _WAIT_FLOOR_S as _WAIT_FLOOR_S,
    _TWO_MINUTES_S as _TWO_MINUTES_S,
    _MINUTE_WHOLE_S as _MINUTE_WHOLE_S,
    _PGREP_S as _PGREP_S,
    _TWO_MINUTES_WHOLE_S as _TWO_MINUTES_WHOLE_S,
    _VRAM_FREE_S as _VRAM_FREE_S,
    _LOG_TAIL_CMD_S as _LOG_TAIL_CMD_S,
    _FINAL_HEALTH_S as _FINAL_HEALTH_S,
    _TEN_S as _TEN_S,
    _CODE_CURL_S as _CODE_CURL_S,
    _TEN as _TEN,
    _MARGIN_PARTS as _MARGIN_PARTS,
    _HALF_MINUTE_S as _HALF_MINUTE_S,
    _QUICK_CMD_S as _QUICK_CMD_S,
    _TERM_WAIT_S as _TERM_WAIT_S,
    _QUARTER_MINUTE_S as _QUARTER_MINUTE_S,
    _GRACEFUL_STOP_S as _GRACEFUL_STOP_S,
    _METRICS_CURL_S as _METRICS_CURL_S,
    _LOST_MARGIN_S as _LOST_MARGIN_S,
    _LOG_TAIL_LINES as _LOG_TAIL_LINES,
    _CORRECTNESS as _CORRECTNESS,
    _CONTROL_UNAVAILABLE as _CONTROL_UNAVAILABLE,
    _CONTROL_FAIL as _CONTROL_FAIL,
    _SWITCHES_FAIL as _SWITCHES_FAIL,
    _ARM_UNKNOWN as _ARM_UNKNOWN,
    _NOT_KNOWN as _NOT_KNOWN,
    _STATUS_FAILED as _STATUS_FAILED,
    _STATUS_SKIPPED as _STATUS_SKIPPED,
    _DEFAULT_THRESHOLD_REL as _DEFAULT_THRESHOLD_REL,
    _KIB as _KIB,
    _DEFAULT_PORT as _DEFAULT_PORT,
    _AGENT as _AGENT,
    _SERVER as _SERVER,
    _BENCH as _BENCH,
    _SHORT_PROMPTS as _SHORT_PROMPTS,
    _CRITIC as _CRITIC,
    _CONTROL as _CONTROL,
    _CONTROL_PASS as _CONTROL_PASS,
    _STUCK as _STUCK,
    _NODE_BUSY as _NODE_BUSY,
    _AT_PROPOSE as _AT_PROPOSE,
    _AT_SERVE as _AT_SERVE,
    _AT_MEASURE as _AT_MEASURE,
    _AT_JUDGE as _AT_JUDGE,
    _KEEP as _KEEP,
    _REVERT as _REVERT,
    _PROBE as _PROBE,
    _INVALID as _INVALID,
    _UPHOLD as _UPHOLD,
    _DEAD_END as _DEAD_END,
    _HEAD as _HEAD,
    _PARENT as _PARENT,
    _DIFF as _DIFF,
    _NAME_ONLY as _NAME_ONLY,
    _SHOW as _SHOW,
    _HEAD_CONFIG as _HEAD_CONFIG,
    _RESET as _RESET,
    _CHECKOUT as _CHECKOUT,
    _CLEAN as _CLEAN,
    _CLEAN_UNTRACKED as _CLEAN_UNTRACKED,
    _TMP_DIR as _TMP_DIR,
    _DATACLASS_FIELDS as _DATACLASS_FIELDS,
    _LINE_JOIN as _LINE_JOIN,
    _DEFAULT_METRIC as _DEFAULT_METRIC,
    _SESSION_FILE as _SESSION_FILE,
    _BENCH_OUTPUT_FILE as _BENCH_OUTPUT_FILE,
    _BENCH_PID_FILE as _BENCH_PID_FILE,
    _KV_TRACE_FILE as _KV_TRACE_FILE,
    _UTF8 as _UTF8,
    _REPLACE as _REPLACE,
    _BASH as _BASH,
    _DOCKER as _DOCKER,
    _CAT as _CAT,
    _TOOL_READ as _TOOL_READ,
    _TOOL_BASH as _TOOL_BASH,
    _TOOL_EDIT as _TOOL_EDIT,
    _DOCUMENT as _DOCUMENT,
)
from arbor.policy.claude_loop.shapes import (
    _Pass as _Pass,
    _Said as _Said,
    _Proposed as _Proposed,
    _Symptom as _Symptom,
    _Seen as _Seen,
    _Results as _Results,
    _Rejected as _Rejected,
    _Asks as _Asks,
    _ASKS_NOTHING as _ASKS_NOTHING,
    _SetUp as _SetUp,
    _Reads as _Reads,
    _Stream as _Stream,
    _Watch as _Watch,
    _Turn as _Turn,
    _Iter as _Iter,
    _Begun as _Begun,
    _Prompted as _Prompted,
    _Edited as _Edited,
    _Served as _Served,
    _BenchSetUp as _BenchSetUp,
    _BenchParts as _BenchParts,
    _BenchRun as _BenchRun,
    _Benched as _Benched,
    _Work as _Work,
    _Measured as _Measured,
    _Judged as _Judged,
    _Gathered as _Gathered,
    _Ruling as _Ruling,
    _Shown as _Shown,
    _Gated as _Gated,
    _CriticForm as _CriticForm,
    _BUILT_IN_FORM as _BUILT_IN_FORM,
    _BenchPlace as _BenchPlace,
    _BenchMetric as _BenchMetric,
    _HostRun as _HostRun,
    _HOST_RUN_PLAIN as _HOST_RUN_PLAIN,
    _Owes as _Owes,
)
from arbor.policy.claude_loop.prompts import (
    PICK_PLACEHOLDER as PICK_PLACEHOLDER,
    NO_PLACE as NO_PLACE,
    _work_named as _work_named,
    _not_asked as _not_asked,
    _pick_lines as _pick_lines,
    _build_agent_prompt as _build_agent_prompt,
    _build_rule as _build_rule,
    BENCH_ALONE_RULE as BENCH_ALONE_RULE,
    ALONE_RULE as ALONE_RULE,
    CRITIC_BOUNDS as CRITIC_BOUNDS,
    _bounded as _bounded,
    _critic_instructions as _critic_instructions,
    _critic_rules_block as _critic_rules_block,
    _critic_agent_block as _critic_agent_block,
    _critic_bundle_line as _critic_bundle_line,
    _critic_accuracy_line as _critic_accuracy_line,
    _critic_records_block as _critic_records_block,
    _build_critic_prompt as _build_critic_prompt,
    _num as _num,
    _request_accounting as _request_accounting,
    _inside as _inside,
    _or_inside as _or_inside,
    _dq as _dq,
    PINNED_VALIDATOR_RULE as PINNED_VALIDATOR_RULE,
    _NEVER_WEAKEN as _NEVER_WEAKEN,
    _server_ready_steps as _server_ready_steps,
    _component_kill as _component_kill,
    _component_rules as _component_rules,
    SERVER_WAIT_WORDS as SERVER_WAIT_WORDS,
    SERVER_WAIT_ONCE as SERVER_WAIT_ONCE,
    WAIT_MARGIN_S as WAIT_MARGIN_S,
    BENCH_WAIT_WORDS as BENCH_WAIT_WORDS,
    _wait_bound as _wait_bound,
    _component_server_prompt as _component_server_prompt,
)
from arbor.policy.claude_loop.replies import (
    CRITIC_UNAVAILABLE as CRITIC_UNAVAILABLE,
    CRITIC_REASON_CHARS as CRITIC_REASON_CHARS,
    _note_critic as _note_critic,
    _critic_decided as _critic_decided,
    _parse_critic_decision as _parse_critic_decision,
    _MARKDOWN_DECORATION as _MARKDOWN_DECORATION,
    _last_verdict as _last_verdict,
    _server_failure as _server_failure,
    _bench_failure as _bench_failure,
    _extract_change as _extract_change,
    _extract_bundle as _extract_bundle,
    _extract_class as _extract_class,
    _as_claim_class as _as_claim_class,
)
from arbor.policy.claude_loop.owed import (
    OWED_HOLDS as OWED_HOLDS,
    OWED_DENIALS as OWED_DENIALS,
    _owed_callbacks as _owed_callbacks,
    _owed_gate as _owed_gate,
    _GATED_TOOLS as _GATED_TOOLS,
    _owed_hooks as _owed_hooks,
    _say_owed_unchecked as _say_owed_unchecked,
    _kernel_lane as _kernel_lane,
    _add_plugin_folders as _add_plugin_folders,
    _turn_owes as _turn_owes,
    _owed_record as _owed_record,
)
from arbor.policy.claude_loop.turn import (
    _log_block as _log_block,
    _AGENT_TMP_ENV as _AGENT_TMP_ENV,
    _agent_tmp_dir as _agent_tmp_dir,
    _report_agent_tmp_health as _report_agent_tmp_health,
    AgentLaunchError as AgentLaunchError,
    KNOWLEDGE_SKILL as KNOWLEDGE_SKILL,
    _knowledge_denials as _knowledge_denials,
    _skill_options as _skill_options,
    CONNECT_ERRORS as CONNECT_ERRORS,
    CONNECT_WAIT_ENV as CONNECT_WAIT_ENV,
    CONNECT_WAIT_S as CONNECT_WAIT_S,
    CONNECT_BACKOFF_S as CONNECT_BACKOFF_S,
    REFUSED_ERRORS as REFUSED_ERRORS,
    REFUSED_WAIT_ENV as REFUSED_WAIT_ENV,
    REFUSED_WAIT_S as REFUSED_WAIT_S,
    CONNECT as CONNECT,
    REFUSED as REFUSED,
    SYNTHETIC_MODEL as SYNTHETIC_MODEL,
    _new_turn_models as _new_turn_models,
    _note_model as _note_model,
    _connect_failure as _connect_failure,
    _own_words as _own_words,
    _refusal as _refusal,
    _reach_failure as _reach_failure,
    _connect_wait_budget as _connect_wait_budget,
    _refused_wait_budget as _refused_wait_budget,
    MODEL_WAIT as MODEL_WAIT,
    _waits_into as _waits_into,
    _model_waited as _model_waited,
    _Reach as _Reach,
    _REACH as _REACH,
    _turn_dirs as _turn_dirs,
    _run_claude as _run_claude,
    _run_claude_starts as _run_claude_starts,
    _set_up_turn as _set_up_turn,
    _note_message_model as _note_message_model,
    _note_loaded_skills as _note_loaded_skills,
    _note_cli_error as _note_cli_error,
    _read_content_blocks as _read_content_blocks,
    _read_message as _read_message,
    _stream_error as _stream_error,
    _stop_what_turn_left as _stop_what_turn_left,
    _turn_output as _turn_output,
    _run_claude_once as _run_claude_once,
    HARNESS_HEAD as HARNESS_HEAD,
    _ABORTED_HEADS as _ABORTED_HEADS,
    _write_aborted as _write_aborted,
    _agent_symptom as _agent_symptom,
)
from arbor.policy.claude_loop.bench import (
    _mean_script as _mean_script,
    SECONDARY_FROM_LATENCY as SECONDARY_FROM_LATENCY,
    _READ_BLOCK as _READ_BLOCK,
    _read_block as _read_block,
    LAYOUT_ENV as LAYOUT_ENV,
    _bench_env as _bench_env,
    _detach_bench as _detach_bench,
    ATTEMPTS_DIR as ATTEMPTS_DIR,
    _set_aside_earlier_attempt as _set_aside_earlier_attempt,
    DETACH_HOST_BENCH_ENV as DETACH_HOST_BENCH_ENV,
    _detaches_host_bench as _detaches_host_bench,
    _bench_pattern as _bench_pattern,
    _detached_bench_pid as _detached_bench_pid,
    _stop_detached_bench as _stop_detached_bench,
    _host_bench_outs as _host_bench_outs,
    _host_bench_read_steps as _host_bench_read_steps,
    _host_bench_record as _host_bench_record,
    _HostStepParts as _HostStepParts,
    _host_bench_once as _host_bench_once,
    _host_bench_replays as _host_bench_replays,
    _host_bench_steps as _host_bench_steps,
)
from arbor.policy.claude_loop.bounds import (
    DONE_GRACE_S as DONE_GRACE_S,
    DONE_POLL_S as DONE_POLL_S,
    COMPANY_POLL_S as COMPANY_POLL_S,
    _output_fresh as _output_fresh,
    _end_turn_at_output as _end_turn_at_output,
    _wait_in_time as _wait_in_time,
    _wait_while_bench_runs as _wait_while_bench_runs,
    _wait_detached_bench as _wait_detached_bench,
    _until_done as _until_done,
    TURNS_ENDED as TURNS_ENDED,
    SAID_LAST_CHARS as SAID_LAST_CHARS,
    _end_turn_task as _end_turn_task,
    _turns_within as _turns_within,
    _turn_bound_says as _turn_bound_says,
    _said_last as _said_last,
    _turn_goes_on as _turn_goes_on,
    _cut_by as _cut_by,
    _bound_says as _bound_says,
    _run_phase as _run_phase,
)
from arbor.policy.claude_loop.server import (
    STUCK_MARK as STUCK_MARK,
    _own_server_processes as _own_server_processes,
    _not_itself as _not_itself,
    _own_server_runs as _own_server_runs,
    _stuck as _stuck,
    HELD_GB as HELD_GB,
    _UNMAPPED as _UNMAPPED,
    _lease_vram as _lease_vram,
    _lease_held as _lease_held,
    LEASE_RELEASE_CAP_S as LEASE_RELEASE_CAP_S,
    LEASE_STALL_S as LEASE_STALL_S,
    LEASE_POLL_S as LEASE_POLL_S,
    LEASE_STEP_GB as LEASE_STEP_GB,
    _held_reading as _held_reading,
    _lease_held_after_stop as _lease_held_after_stop,
    _mem_available_gb as _mem_available_gb,
    _server_launch_cmd as _server_launch_cmd,
    _start_server as _start_server,
    _forget_start as _forget_start,
    _launch_server as _launch_server,
    _started as _started,
    _server_key as _server_key,
    _note_started as _note_started,
    _proc_state as _proc_state,
    _container_server_alive as _container_server_alive,
    _any_running as _any_running,
    _collect_kv_trace as _collect_kv_trace,
    CURL_NO_CONNECT as CURL_NO_CONNECT,
    _curl as _curl,
    _server_alive as _server_alive,
    SERVER_STARTS as SERVER_STARTS,
    _LAUNCHED as _LAUNCHED,
    _WHAT as _WHAT,
    _starting as _starting,
    _note_wait as _note_wait,
    _wait_healthy as _wait_healthy,
    _poll_healthy as _poll_healthy,
    WAIT_POLL_S as WAIT_POLL_S,
    _arm_check as _arm_check,
    _stop_server as _stop_server,
    _end_server_turns as _end_server_turns,
    _server_log_tail as _server_log_tail,
)
from arbor.policy.claude_loop.booking import (
    _streak_stop as _streak_stop,
    _between as _between,
    _moved_stop as _moved_stop,
    _outcome as _outcome,
    _control_restored as _control_restored,
    _control_says as _control_says,
    _settle as _settle,
    _not_measured as _not_measured,
    _open_leads as _open_leads,
    _persist_findings as _persist_findings,
    _synthesize_dead_end as _synthesize_dead_end,
    _safe_revert as _safe_revert,
)
from arbor.policy.claude_loop.control import (
    _serving_evidence as _serving_evidence,
    _control_stuck as _control_stuck,
    _serving_outcome as _serving_outcome,
    _control_done as _control_done,
    _control_wait as _control_wait,
    _ControlRun as _ControlRun,
    _control_takes_node as _control_takes_node,
    _control_under_load as _control_under_load,
    _control_serves as _control_serves,
    _control as _control,
    _busy as _busy,
    _asked as _asked,
    _alarm as _alarm,
    LOST_TRIES as LOST_TRIES,
    LOST_TIMEOUT_S as LOST_TIMEOUT_S,
    LOST_GAP_S as LOST_GAP_S,
    LOST_CODES as LOST_CODES,
    _one_token as _one_token,
    _server_lost as _server_lost,
    _lost_explains as _lost_explains,
    _lost_revert as _lost_revert,
)
from arbor.policy.claude_loop.restarts import (
    _switch_jit_files as _switch_jit_files,
    _switches_landed as _switches_landed,
    _switches_served as _switches_served,
    _switches_unmeasured as _switches_unmeasured,
    _check_switches as _check_switches,
    _relaunch_own_server as _relaunch_own_server,
    _answers as _answers,
    FLUSH_WAIT_S as FLUSH_WAIT_S,
    _flush_cache as _flush_cache,
    FRESH_PROMPT_TOKENS as FRESH_PROMPT_TOKENS,
    _served_prompt_tokens as _served_prompt_tokens,
    _cold_cache as _cold_cache,
    AFTER_BENCH_HEALTH_S as AFTER_BENCH_HEALTH_S,
    _after_bench as _after_bench,
)
from arbor.policy.claude_loop.evidence import (
    _settings_pair as _settings_pair,
    READONLY_PROBE_PREFIXES as READONLY_PROBE_PREFIXES,
    _served_change as _served_change,
    PER_GPU_TOLERANCE as PER_GPU_TOLERANCE,
    PER_GPU_REPORT_MAX_BYTES as PER_GPU_REPORT_MAX_BYTES,
    _gpus_and_per_gpu as _gpus_and_per_gpu,
    _per_gpu_mismatch as _per_gpu_mismatch,
    OUT_OF_TREE_ARTIFACT_DIRS as OUT_OF_TREE_ARTIFACT_DIRS,
    MAX_OUT_OF_TREE_ARTIFACTS as MAX_OUT_OF_TREE_ARTIFACTS,
    _out_of_tree_artifacts as _out_of_tree_artifacts,
    _render_out_of_tree_block as _render_out_of_tree_block,
    _archive_out_of_tree as _archive_out_of_tree,
    _probe_is_readonly as _probe_is_readonly,
    _aiter_table_problems as _aiter_table_problems,
    _golden_changes as _golden_changes,
    _weight_precision_changes as _weight_precision_changes,
    _turn_start as _turn_start,
    _fold_agent_commits as _fold_agent_commits,
    GRAPHS_MARGIN_S as GRAPHS_MARGIN_S,
    _update_graphs as _update_graphs,
    _matched_metrics as _matched_metrics,
    _matched_readings as _matched_readings,
    _BAR_ROWS as _BAR_ROWS,
    _bar_moved_since as _bar_moved_since,
    _request_ref as _request_ref,
)
from arbor.policy.claude_loop.forge import (
    _FORGE_FAILED as _FORGE_FAILED,
    _FORGE_DONE as _FORGE_DONE,
    _FORGE_SKIPPED as _FORGE_SKIPPED,
    FORGE_BOUND_S as FORGE_BOUND_S,
    _forge_step as _forge_step,
)
from arbor.policy.claude_loop.ruling import (
    _judge_integrity as _judge_integrity,
    _judge_diff as _judge_diff,
    _judge_out_of_tree as _judge_out_of_tree,
    _judge_settings as _judge_settings,
    _judge_bundle as _judge_bundle,
    _judge_stability as _judge_stability,
    _judge_guards as _judge_guards,
    _judge_lost as _judge_lost,
    _judge_evidence as _judge_evidence,
    _judge_gate as _judge_gate,
    _judge_accuracy_trigger as _judge_accuracy_trigger,
    _judge_accuracy_eval as _judge_accuracy_eval,
    _judge_gate_notes as _judge_gate_notes,
    _judge_second_sample as _judge_second_sample,
    _judge_ruling as _judge_ruling,
    _judge_critic_prompt as _judge_critic_prompt,
    _judge_critic_turn as _judge_critic_turn,
    _judge_critic as _judge_critic,
)
from arbor.policy.claude_loop.judge import (
    _judge_switches as _judge_switches,
    _judge_short_prompts as _judge_short_prompts,
    _judge_revert_record as _judge_revert_record,
    _judge_archive as _judge_archive,
    _judge_land as _judge_land,
    _judge_book_keep as _judge_book_keep,
    _judge_book_probe as _judge_book_probe,
    _judge_book_revert as _judge_book_revert,
    _judge_apply as _judge_apply,
    _judge_retractions as _judge_retractions,
    _finalize_iteration as _finalize_iteration,
)
from arbor.policy.claude_loop.propose import (
    _iter_sweeps as _iter_sweeps,
    _iter_workspace_ready as _iter_workspace_ready,
    _iter_set_up as _iter_set_up,
    _iter_cleanup as _iter_cleanup,
    _iter_no_turn as _iter_no_turn,
    _iter_begin as _iter_begin,
    _iter_revisit as _iter_revisit,
    _iter_prompt as _iter_prompt,
    _iter_note_used as _iter_note_used,
    _iter_agent_turns as _iter_agent_turns,
    _iter_proposing_turn as _iter_proposing_turn,
    _iter_turn as _iter_turn,
)
from arbor.policy.claude_loop.commit import (
    _iter_map_lines as _iter_map_lines,
    _iter_demoted as _iter_demoted,
    _iter_claim as _iter_claim,
    _iter_no_change as _iter_no_change,
    _iter_commit as _iter_commit,
    _iter_rules as _iter_rules,
    _iter_probe_readonly as _iter_probe_readonly,
    _iter_unserved as _iter_unserved,
    _iter_document as _iter_document,
    _iter_admit as _iter_admit,
)
from arbor.policy.claude_loop.serve import (
    _iter_server_prompt as _iter_server_prompt,
    _iter_server_gave_up as _iter_server_gave_up,
    _iter_unhealthy as _iter_unhealthy,
    _iter_serve as _iter_serve,
    _iter_cold_cache as _iter_cold_cache,
)
from arbor.policy.claude_loop.measure import (
    _iter_bench_block as _iter_bench_block,
    _iter_bench_server_lines as _iter_bench_server_lines,
    _iter_bench_detach as _iter_bench_detach,
    _iter_bench_words as _iter_bench_words,
    _iter_bench_prompt as _iter_bench_prompt,
    _iter_bench_alone as _iter_bench_alone,
    _iter_bench_ask as _iter_bench_ask,
    _iter_bench_after as _iter_bench_after,
    _iter_bench_turn as _iter_bench_turn,
)
from arbor.policy.claude_loop.checks import (
    _UNSIZED_SAID as _UNSIZED_SAID,
    _iter_bench_output as _iter_bench_output,
    _iter_divisor as _iter_divisor,
    _iter_bench_checks as _iter_bench_checks,
    _iter_short_prompts as _iter_short_prompts,
    _iter_correctness as _iter_correctness,
)


def run_iteration(
    config_path: str,
    arbor_root: str,
    session_dir: str,
    iteration: int,
) -> dict:
    """One iteration: agent edits → harness commits/restarts/benches → critic gates."""
    it, at = _iter_set_up(config_path, arbor_root, session_dir, iteration)
    # ── Step 0: Zombie cleanup ──────────────────────────────────────────────
    _iter_cleanup(it)
    # ── Step 1: Escalation + render program ─────────────────────────────────
    begun = _iter_begin(it, at)
    if isinstance(begun, dict):
        return begun
    # ── Step 2: Agent decides + edits ───────────────────────────────────────
    prompted = _iter_prompt(it, begun)
    if isinstance(prompted, dict):
        return prompted
    edited = _iter_turn(it, prompted)
    if isinstance(edited, dict):
        return edited
    edited = _iter_claim(it, edited)
    if isinstance(edited, dict):
        return edited
    # ── Step 3: Harness commits ─────────────────────────────────────────────
    trees_changed = _iter_commit(it, edited)
    if isinstance(trees_changed, dict):
        return trees_changed
    ended = _iter_admit(it, edited, trees_changed)
    if isinstance(ended, dict):
        return ended
    # ── Step 4: Agent starts server, watches log, fixes errors, confirms healthy ─
    served = _iter_serve(it, edited)
    if isinstance(served, dict):
        return served
    # ── Step 4b: the prefix cache emptied before the measured replay ────────
    served = _iter_cold_cache(it, edited, served)
    if isinstance(served, dict):
        return served
    # ── Step 5: Agent runs bench, watches it, handles crashes ──────────────
    bench = _iter_bench_prompt(it, edited, served)
    if isinstance(bench, dict):
        return bench
    bench_agent_output = _iter_bench_turn(it, edited, bench)
    if isinstance(bench_agent_output, dict):
        return bench_agent_output
    benched = _iter_bench_checks(it, edited, bench, served, bench_agent_output)
    if isinstance(benched, dict):
        return benched
    # ── Step 6: Harness runs correctness ────────────────────────────────────
    return _iter_correctness(it, edited, benched)
