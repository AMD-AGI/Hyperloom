# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""An agent's verdict is a line of its own, not a mention.

A server agent's interim status, "Once it's healthy I'll send the 3 inference requests and
report SERVER_READY or SERVER_FAILED", made Arbor REVERT a correct kernel under Hyperloom:
`_run_claude` joins every text block of the turn, and the check was a substring match.
"""

from __future__ import annotations

from arbor.policy.claude_loop import _bench_failure, _last_verdict, _server_failure

INTERIM = ("Environment works and GPUs are idle. Starting the server in the background.\n"
           "It is still loading … Once it's healthy I'll send the 3 inference requests and "
           "report `SERVER_READY` or `SERVER_FAILED`.")


def test_a_mention_of_server_failed_is_not_a_verdict():
    out = INTERIM + "\nHealth OK, 3/3 requests OK, patched kernel ACTIVE on all 4 TP workers.\nSERVER_READY"
    assert _server_failure(out) is None


def test_a_server_failed_line_is_a_verdict_with_its_reason():
    out = INTERIM + "\nThe engine core died twice with an OOM.\nSERVER_FAILED: OOM at graph capture after 3 restarts"
    assert _server_failure(out) == "OOM at graph capture after 3 restarts"


def test_the_last_verdict_wins():
    assert _server_failure("SERVER_FAILED: first try\nfixed the flag\nSERVER_READY") is None
    assert _server_failure("SERVER_READY\nthen it crashed\nSERVER_FAILED: crashed") == "crashed"


def test_markdown_around_the_verdict_line_is_ignored():
    assert _server_failure("**SERVER_FAILED:** container unusable") == "container unusable"
    assert _server_failure("`SERVER_FAILED: no GPU`") == "no GPU"
    assert _server_failure("> - SERVER_FAILED: bad flag") == "bad flag"
    assert _server_failure("`SERVER_READY`") is None


def test_a_reasonless_failure_still_fails():
    assert _server_failure("SERVER_FAILED") == "the server agent reported SERVER_FAILED without a reason"


def test_no_verdict_leaves_the_decision_to_the_health_check():
    assert _server_failure(INTERIM) is None
    assert _server_failure("") is None


def test_a_token_must_end_where_it_ends():
    assert _last_verdict("SERVER_FAILEDX: no", "SERVER_FAILED") is None
    assert _last_verdict("METRICS: 12", "METRIC") is None
    assert _last_verdict("METRIC: 245.3", "METRIC") == ("METRIC", "245.3")


def test_a_bench_failure_counts_only_as_the_last_verdict():
    plan = "I will run the bench and report METRIC or BENCH_FAILED.\n"
    assert _bench_failure(plan + "METRIC: 245.3") is None
    assert _bench_failure(plan + "replay 2 errored\nBENCH_FAILED: aiperf crashed") == "aiperf crashed"
    assert _bench_failure("BENCH_FAILED: first replay\nre-ran it\nMETRIC: 240.1") is None
