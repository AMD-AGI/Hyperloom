# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Full-trace subsystem: unified token + decision timeline.

Writes a local ``reports/trace/*.jsonl`` ledger that reconstructs, after the
fact, a single timeline of ``phase -> tick -> decision -> per-component token
spend``.

Modules:

* :mod:`llm_trace` — :class:`LLMCallRecord` closed-schema dataclass and
  :func:`append_llm_call`, the best-effort single-line appender.
* :mod:`parse_usage` — parsers that recover ``usage`` token counts from
  out-of-process child output (Claude CLI ``stream-json``, Codex CLI
  ``codex exec --json``), plus sanitized Codex failure messages.
* :mod:`conversation_trace` — :class:`ConversationRecord` rows for the
  conversation ledger.
* :mod:`orchestration_trace` — :func:`write_mcp_setup_once`, the once-per-session
  MCP setup sidecar.
* :mod:`task_progress` — the ambient heartbeat a long composite action reports
  its internal units through (:func:`progress_scope`, :func:`report_progress`).
* :mod:`trajectory_trace` — the append-only ``reports/trace/trajectory/`` event
  ledger (:func:`record_event`, :func:`trajectory_span`, :func:`trajectory_scope`).

The join of this ledger with the decision streams lives in
:mod:`decision_trace` (:func:`write_session_decision_trace`), which produces
``reports/trace/decision_trace.jsonl``.
"""
