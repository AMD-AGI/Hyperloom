# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: the constants many parts read: bounds in seconds, the phases, the decisions, git's words, file names.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging


#: Named so because functions here have a ``log`` of their own (a server's log).
# The entry's name, as before the module was a package: a part's own would be another logger.
_logger = logging.getLogger("arbor.policy.claude_loop")

#: Three: four settings below are each that number, and nothing else joins them.
_THREE = 3
#: The parts a bounded text's limit is cut in: two for its head, one for its tail.
_THIRDS = _THREE
#: The decimals a percent is rounded to in an iteration's notes.
_PCT_DECIMALS = _THREE
#: A minute, in seconds.
_MINUTE_S = 60.0
#: The least a wait's bound may be.
_WAIT_FLOOR_S = _MINUTE_S
#: Two minutes, in seconds: two bounds below are each that long, and nothing else joins them.
_TWO_MINUTES_S = 120.0
#: A minute in whole seconds, where a line counts minutes.
_MINUTE_WHOLE_S = 60
#: The bound of a pgrep.
_PGREP_S = _MINUTE_WHOLE_S
#: Two minutes in whole seconds: four bounds below are each that long, and nothing else joins them.
_TWO_MINUTES_WHOLE_S = 120
#: How long the check that a stopped server's cards came free may take.
_VRAM_FREE_S = _TWO_MINUTES_WHOLE_S
#: The bound of the command that reads the server's log in the container.
_LOG_TAIL_CMD_S = _TWO_MINUTES_WHOLE_S
#: How long the last health check before a bench may wait.
_FINAL_HEALTH_S = _TWO_MINUTES_WHOLE_S
#: Ten seconds: four bounds below are each that long, and nothing else joins them.
_TEN_S = 10
#: The bound of the request that asks a path for its status code.
_CODE_CURL_S = _TEN_S
#: Ten: two settings below are each that number, and nothing else joins them.
_TEN = 10
#: The parts of the time left of which a wait's margin is at most one.
_MARGIN_PARTS = _TEN
#: Half a minute, in seconds: five bounds below are each that long, and nothing else joins them.
_HALF_MINUTE_S = 30
#: A quick command's bound: a cat, the server's launch, a copy out of the container, the trace's analyzer.
_QUICK_CMD_S = _HALF_MINUTE_S
#: How long a detached bench's processes are given to end once told to.
_TERM_WAIT_S = _HALF_MINUTE_S
#: A quarter of a minute, in seconds: three bounds below are each that long, and nothing else joins them.
_QUARTER_MINUTE_S = 15
#: How long a server is given to stop by itself.
_GRACEFUL_STOP_S = _QUARTER_MINUTE_S
#: The bound of the request that reads the server's metrics.
_METRICS_CURL_S = _QUARTER_MINUTE_S
#: What the lost-server request's own bound has over the timeout it gives curl.
_LOST_MARGIN_S = _QUARTER_MINUTE_S
#: The lines of the server's log a tail shows.
_LOG_TAIL_LINES = 20
#: The correctness check's phase.
_CORRECTNESS = "correctness"
_CONTROL_UNAVAILABLE = "unavailable"
_CONTROL_FAIL = "fail"
_SWITCHES_FAIL = "fail"
_ARM_UNKNOWN = "unknown"
_NOT_KNOWN = "unknown"
_STATUS_FAILED = "failed"
_STATUS_SKIPPED = "skipped"
#: The gate's relative threshold when the pack's measurement block names none.
_DEFAULT_THRESHOLD_REL = 1.01
#: The step between a byte, a kilobyte, a megabyte and a gigabyte.
_KIB = 1024
#: The server's port when the config names none.
_DEFAULT_PORT = 8888
#: The proposing turn: its phase's name and its label.
_AGENT = "agent"
#: The server's start: its phase's name and its turn's label.
_SERVER = "server"
#: The bench: its phase's name and its turn's label.
_BENCH = "bench"
#: The short-prompt check's phase.
_SHORT_PROMPTS = "short_prompts"
#: The critic: its template's name, its turn's label and its phase.
_CRITIC = "critic"
#: The control of the kept tree: the policy's switch for it, its folder in an iteration, its name in a start's line.
_CONTROL = "control"
_CONTROL_PASS = "pass"
#: Something did not stop and holds its card: a control's result, a forge's status, a cold cache's mode.
_STUCK = "stuck"
_NODE_BUSY = "node_busy"
#: Where in an iteration an outcome is seen: four of arbor.outcome's phases.
_AT_PROPOSE = "propose"
_AT_SERVE = "serve"
_AT_MEASURE = "measure"
_AT_JUDGE = "judge"
_KEEP = "KEEP"
_REVERT = "REVERT"
#: The probe: a claim's class, and the decision booked for one.
_PROBE = "PROBE"
_INVALID = "INVALID"
_UPHOLD = "UPHOLD"
_DEAD_END = "DEAD_END"
_HEAD = "HEAD"
_PARENT = "HEAD~1"
_DIFF = "diff"
_NAME_ONLY = "--name-only"
_SHOW = "show"
_HEAD_CONFIG = "HEAD:arbor/config.json"
_RESET = "reset"
_CHECKOUT = "checkout"
_CLEAN = "clean"
_CLEAN_UNTRACKED = "-fd"
_TMP_DIR = "/tmp"
_DATACLASS_FIELDS = "__dataclass_fields__"
_LINE_JOIN = " | "
#: The metric's name when the pack's objective names none.
_DEFAULT_METRIC = "output_throughput"
_SESSION_FILE = "session.json"
_BENCH_OUTPUT_FILE = "bench_output.json"
_BENCH_PID_FILE = "bench.pid"
_KV_TRACE_FILE = "kv_trace.jsonl"
_UTF8 = "utf-8"
_REPLACE = "replace"
_BASH = "bash"
_DOCKER = "docker"
_CAT = "cat"
_TOOL_READ = "Read"
_TOOL_BASH = "Bash"
_TOOL_EDIT = "Edit"
_DOCUMENT = "document"
