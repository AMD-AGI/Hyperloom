# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of ``server_log``: the one ready-marker table, and what the incremental log cursor reports."""

from __future__ import annotations


from inference_suite import server_log
from inference_suite.server_log import READY_MARKERS, LogCursor, death_excerpt


def test_the_ready_table_is_the_only_one_the_launcher_reads() -> None:
    from hyperloom.rounds import subprocess_kill

    tables = [value for value in vars(subprocess_kill).values() if isinstance(value, tuple)]
    assert not [table for table in tables if set(table) & set(READY_MARKERS)]
    assert "OpenAI server is ready to accept requests" in READY_MARKERS


def test_scan_increment_detects_vllm_rust_frontend_ready(tmp_path):
    """vLLM's Rust frontend (`vllm serve`, VLLM_USE_RUST_FRONTEND=1) runs no uvicorn; its own ready line is the ready
    marker, colour codes included, or the boot guard ends the round at its boot share."""
    log_path = tmp_path / "server.log"
    log_path.write_text(
        "\x1b[36m(RustFrontend pid=4242)\x1b[0m \x1b[32mINFO\x1b[0m 10-29 06:18:45 [server/src/lib.rs:331] "
        'OpenAI server is ready to accept requests bind_address="0.0.0.0:45369"\n'
    )
    assert server_log._scan_increment(str(log_path), 0).saw_ready is True


def test_scan_increment_flags_ready_only_in_the_appended_bytes(tmp_path):
    """The incremental scanner advances its offset and flags the ready marker
    only in the newly appended bytes."""
    log_path = tmp_path / "server.log"
    log_path.write_text("INFO loading weights\nApplication startup complete\n")
    first = server_log._scan_increment(str(log_path), 0)
    assert first.saw_ready is True
    assert first.offset == log_path.stat().st_size
    # Re-scan from the advanced offset: nothing new, no re-trigger.
    second = server_log._scan_increment(str(log_path), first.offset)
    assert second.saw_ready is False
    assert second.offset == first.offset


def test_health_probe_lines_are_not_server_activity(tmp_path):
    """An engine that died behind a live HTTP front end still answers /metrics.

    ATOM's ModelRunner crashed on a GPU memory fault while its API server kept
    serving the monitor's /metrics polls, so the log grew every few seconds and
    the silence gate never fired: lm_eval waited on 64 requests nothing would
    serve until the 7800s hard cap.
    """
    log_path = tmp_path / "server.log"
    log_path.write_text("Application startup complete\n", encoding="utf-8")
    cursor = LogCursor()
    cursor.advance(str(log_path))

    with log_path.open("a", encoding="utf-8") as f:
        f.write('INFO:     127.0.0.1:45518 - "GET /metrics HTTP/1.1" 200 OK\n')
        f.write('INFO:     127.0.0.1:45520 - "GET /health HTTP/1.1" 200 OK\n')
    assert cursor.advance(str(log_path)).grew is False

    with log_path.open("a", encoding="utf-8") as f:
        f.write('INFO:     127.0.0.1:45522 - "GET /metrics HTTP/1.1" 200 OK\n')
        f.write("[atom 23:29:42] Request 639 arrived, input tokens: 1295, pending requests: 64\n")
    assert cursor.advance(str(log_path)).grew is True


def test_scan_survives_truncation_by_rescanning_from_the_top(tmp_path):
    """A rotated log is shorter than the consumed offset; markers in the new
    content must still be seen rather than skipped past."""
    log_path = tmp_path / "server.log"
    log_path.write_text("x" * 500 + "\n", encoding="utf-8")
    first = server_log._scan_increment(str(log_path), 0)
    assert first.offset == log_path.stat().st_size

    log_path.write_text("Application startup complete\n", encoding="utf-8")
    after = server_log._scan_increment(str(log_path), first.offset)

    assert after.saw_ready is True
    assert after.offset == log_path.stat().st_size


def test_scan_reports_agentx_phase_boundaries(tmp_path):
    """aiperf prints these itself; we add no marker of our own."""
    log_path = tmp_path / "server.log"
    log_path.write_text("Phase warmup (warmup) started | target: 44 requests\n", encoding="utf-8")
    warm = server_log._scan_increment(str(log_path), 0)
    assert warm.saw_warmup_begin is True and warm.saw_measured_begin is False

    with log_path.open("a", encoding="utf-8") as f:
        f.write("Phase profiling (profiling) started | phase_index=0\n")
    measured = server_log._scan_increment(str(log_path), warm.offset)
    assert measured.saw_measured_begin is True and measured.saw_warmup_begin is False


def test_resolve_scan_logs_includes_the_agentx_client_log(tmp_path):
    """An AgentX workspace has no benchmark_stderr.log, so without this the
    phase lines are unreachable."""
    (tmp_path / "aiperf_artifacts" / "logs").mkdir(parents=True)
    (tmp_path / "server.log").write_text("up\n", encoding="utf-8")
    (tmp_path / "aiperf_artifacts" / "logs" / "aiperf.log").write_text("phases\n", encoding="utf-8")

    resolved = server_log._resolve_scan_logs(str(tmp_path / "server.log"))

    assert any(p.endswith("aiperf.log") for p in resolved)


def test_marker_split_across_a_read_boundary_is_still_seen(tmp_path):
    """Half a marker is in neither chunk, so without a carried tail the phase
    boundary is lost outright -- not seen late, never seen."""
    log_path = tmp_path / "server.log"
    log_path.write_text("Phase profiling (prof", encoding="utf-8")

    residuals: dict[str, str] = {}
    first = server_log._scan_increment(str(log_path), 0, residuals.get("k", ""))
    residuals["k"] = first.residual
    assert first.saw_measured_begin is False

    with log_path.open("a", encoding="utf-8") as f:
        f.write("iling) started | phase_index=0\n")
    second = server_log._scan_increment(str(log_path), first.offset, residuals["k"])

    assert second.saw_measured_begin is True


def test_residual_is_held_per_path(tmp_path):
    """The resolved logs have different writers; splicing one's tail into
    another's next read would invent a line neither of them wrote."""
    (tmp_path / "server.log").write_text("Phase profiling (prof", encoding="utf-8")
    (tmp_path / "benchmark_stderr.log").write_text("iling) started\n", encoding="utf-8")

    cursor = LogCursor()
    scan = cursor.advance(str(tmp_path / "server.log"))

    assert scan.saw_measured_begin is False
    assert len(cursor.residuals) >= 2


def test_truncation_drops_the_carried_tail(tmp_path):
    """The tail belonged to a file that no longer exists."""
    log_path = tmp_path / "server.log"
    log_path.write_text("Phase profiling (prof", encoding="utf-8")
    first = server_log._scan_increment(str(log_path), 0)
    assert first.residual

    log_path.write_text("iling) started\n", encoding="utf-8")
    after = server_log._scan_increment(str(log_path), 10_000, first.residual)

    assert after.saw_measured_begin is False


def test_a_death_excerpt_cut_anywhere_carries_no_surrounding_whitespace(tmp_path):
    words = " ".join(f"word{i}" for i in range(80))
    dead = tmp_path / "dead.log"
    dead.write_text(f"{words}\nEngineCore failed to start {words}\n {words}\n")
    fatal = tmp_path / "fatal.log"
    fatal.write_text(f"EngineCore encountered a fatal error {words}\n  frame {words}\n  frame {words}\n")
    for path in (dead, fatal):
        for max_chars in range(40, 1200, 7):
            excerpt = server_log.death_excerpt(str(path), max_chars=max_chars)
            assert excerpt is not None and excerpt == excerpt.strip(), (path.name, max_chars)


def test_the_cause_of_an_init_death_is_its_first_exception_not_the_report_of_the_death(tmp_path):
    """vLLM reports the death after its cause, so a reader of the excerpt's last exception sees only the report."""
    core = "(EngineCore_DP0 pid=7) ERROR 11-18 10:00:00 [core.py:700]"
    log_path = tmp_path / "server.log"
    log_path.write_text(
        "INFO loading weights\n"
        f"{core} EngineCore failed to start.\n"
        f"{core} Traceback (most recent call last):\n"
        f"{core} ValueError: Unquantized MoE backend 'ROCm AITER' does not support the deployment configuration.\n"
        "(APIServer pid=1) RuntimeError: Engine core initialization failed. See root cause above.\n"
    )
    excerpt = server_log.death_excerpt(str(log_path))
    assert server_log.cause_line(excerpt) == (
        "ValueError: Unquantized MoE backend 'ROCm AITER' does not support the deployment configuration."
    )


def test_a_runtime_line_that_names_the_fault_outright_is_the_cause():
    excerpt = (
        "[2] [FATAL ERROR]: HIP failure: 'out of memory' (in ncclCommInitRank)\n"
        "RuntimeError: NCCL error: unhandled cuda error\n"
        "EngineCore failed to start.\n"
    )
    assert server_log.cause_line(excerpt) == "[2] [FATAL ERROR]: HIP failure: 'out of memory' (in ncclCommInitRank)"


def test_a_line_logged_below_error_level_is_not_the_cause():
    """A fallback warning that quotes an ImportError precedes the error that stopped the engine."""
    core = "(EngineCore_DP0 pid=7)"
    excerpt = (
        f"{core} WARNING 11-18 10:00:00 [utils.py:12] ImportError: flash_attn is not installed; falling back\n"
        f"{core} INFO 11-18 10:00:01 [worker.py:40] retrying after out of memory on probe\n"
        "DEBUG:vllm:KeyError: 'rope_scaling' ignored\n"
        f"{core} ERROR 11-18 10:00:02 [core.py:700] ValueError: max_model_len exceeds the model's limit\n"
    )
    assert server_log.cause_line(excerpt) == "ValueError: max_model_len exceeds the model's limit"
    assert server_log.cause_line(f"{core} ERROR ValueError: WARNING about INFO in the message") == (
        "ValueError: WARNING about INFO in the message"
    )


def test_an_excerpt_that_only_reports_the_death_names_no_cause():
    assert server_log.cause_line("(APIServer pid=1) RuntimeError: Engine core initialization failed.") is None
    assert server_log.cause_line("vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue") is None
    assert server_log.cause_line(None) is None


def test_scan_increment_detects_llama_server_ready(tmp_path):
    log_path = tmp_path / "server.log"
    for line in ("main: server is listening on http://127.0.0.1:8080", "srv  server_on_li: listening on http://h:1"):
        log_path.write_text(f"{line}\n")
        assert server_log._scan_increment(str(log_path), 0).saw_ready is True


def test_the_cursor_reports_each_sglang_rank_s_weight_load_lines_once_and_in_order(tmp_path):
    """SGLang's per-rank ``Load weight begin`` / ``Load weight end`` come back as ``(rank, ended)``, a line split across
    two reads once; a plain ``loading weights`` and vLLM's one-rank ``Loading weights took`` are not counted."""
    log_path = tmp_path / "server.log"
    log_path.write_text(
        "INFO loading weights\n"
        "[2026-11-28 10:00:00 TP0] Load weight begin. avail mem=235.00 GB\n"
        "[2026-11-28 10:00:00.120 DP1 TP1] Load weight begin. avail mem=235.00 GB\n"
        "(Worker pid=30) INFO 11-11 23:11:00 [default_loader.py:1] Loading weights took 40.00 seconds\n"
        "[2026-11-28 10:10:00 TP0] Load weight en"
    )
    cursor = LogCursor()
    assert cursor.advance(str(log_path)).weight_loads == (("TP0", False), ("DP1 TP1", False))
    with log_path.open("a") as fh:
        fh.write("d. elapsed=600.00 s, type=DeepseekV4ForCausalLM\n")
    assert cursor.advance(str(log_path)).weight_loads == (("TP0", True),)
    assert cursor.advance(str(log_path)).weight_loads == ()


def test_death_excerpt_surfaces_root_cause(tmp_path):
    """The excerpt helper returns the engine/worker-init root-cause line (with a
    little context) for the failure classifier; a healthy / missing log returns ``None``."""
    log_path = tmp_path / "server.log"
    assert death_excerpt(str(log_path)) is None  # missing → None
    log_path.write_text("INFO loading shards 50%\nINFO graph capture\n")
    assert death_excerpt(str(log_path)) is None  # healthy → None
    log_path.write_text(
        "(APIServer pid=16160)   File '.../vllm/v1/engine/utils.py', line 1057, "
        "in wait_for_engine_startup\n"
        "(APIServer pid=16160)     raise RuntimeError(\n"
        "(APIServer pid=16160) RuntimeError: Engine core initialization failed. "
        "See root cause above. Failed core proc(s): {}\n"
    )
    excerpt = death_excerpt(str(log_path))
    assert excerpt is not None
    assert "Engine core initialization failed" in excerpt


def test_death_excerpt_surfaces_config_validation_arch_miss(tmp_path):
    """A config-validation-stage failure (brand-new checkpoint ``model_type``
    unknown to the installed transformers/vLLM) dies BEFORE the engine starts and
    must still be surfaced as a fatal excerpt. Without this the enablement failure
    classifier only sees the round's ``subprocess_nonzero`` stdout tail, classifies
    ``unknown``, and never seeds the ``pip install -U transformers`` bridge —
    starving every enablement round of the real root cause (DeepSeek-V4 repro)."""
    from hyperloom.common.failure_signature import classify_failure

    log_path = tmp_path / "server.log"
    # A healthy INFO banner naming architectures must NOT trip the markers.
    log_path.write_text("INFO [registry] Model architectures ['Qwen3ForCausalLM'] loaded\n")
    assert death_excerpt(str(log_path)) is None
    # The real DeepSeek-V4 config-validation failure.
    log_path.write_text(
        "(APIServer pid=1046234) Traceback (most recent call last):\n"
        "(APIServer pid=1046234) pydantic_core._pydantic_core.ValidationError: "
        "1 validation error for ModelConfig\n"
        "(APIServer pid=1046234)   Value error, The checkpoint you are trying to "
        "load has model type `deepseek_v4` but Transformers does not recognize "
        "this architecture.\n"
    )
    excerpt = death_excerpt(str(log_path))
    assert excerpt is not None
    assert "does not recognize this architecture" in excerpt
    # The extracted excerpt must classify as missing_model_arch (not unknown),
    # which is what seeds the deterministic pip-install enablement bridge.
    sig = classify_failure(excerpt)
    assert sig.kind == "missing_model_arch"
    assert sig.offending_symbol == "deepseek_v4"


def _engine_death_log(tmp_path, *, downstream_errors: int = 4000):
    """A server that served, then died: the cause, then the cascade it caused.

    Mirrors the shape a real run produces -- a multi-megabyte log whose last
    megabyte is one downstream error per rejected request, with the scheduler
    state dumped just above the fatal line.
    """
    log = tmp_path / "server.log"
    lines = [
        "(APIServer pid=1) INFO:     Application startup complete.",
        "(EngineCore pid=2) ERROR [dump_input.py:79] Dumping scheduler output: " + "x=1, " * 6000,
        "(EngineCore pid=2) ERROR [core.py:1138] EngineCore encountered a fatal error.",
        "(EngineCore pid=2) ERROR [core.py:1138] Traceback (most recent call last):",
    ]
    lines += [f'(EngineCore pid=2) ERROR [core.py:1138]   File "/vllm/x{i}.py", line {i}, in step' for i in range(22)]
    lines.append(
        "(EngineCore pid=2) ERROR [core.py:1138] RuntimeError: Worker failed with error "
        "'HIP out of memory. Tried to allocate 10.54 GiB. GPU 0 has a total capacity of 255.98 GiB'"
    )
    lines += [
        "(APIServer pid=1) ERROR [serving.py:448] vllm.v1.engine.exceptions.EngineDeadError: "
        "EngineCore encountered an issue."
    ]
    lines += [
        '(APIServer pid=1) INFO:     127.0.0.1:5 - "POST /v1/completions HTTP/1.1" 500 Internal Server Error'
    ] * downstream_errors
    log.write_text("\n".join(lines), encoding="utf-8")
    return log


def test_a_server_that_dies_after_serving_yields_a_classifiable_excerpt(tmp_path):
    """The defect this closes: no excerpt at all, so the failure read as unknown.

    The fatal markers only named pre-serving bootstrap failures, and the search
    only read the log's tail -- which an engine that dies mid-serving fills with
    one downstream error per rejected request. The cause sits at the head of
    that cascade, so nothing was ever returned and the specialist was handed
    ``failure_kind: unknown``.
    """
    from hyperloom.common.failure_signature import classify_failure

    excerpt = death_excerpt(str(_engine_death_log(tmp_path)))

    assert excerpt is not None
    assert "EngineCore encountered a fatal error" in excerpt
    assert "HIP out of memory" in excerpt
    assert classify_failure(excerpt).kind == "resource_constraint"


def test_the_excerpt_leads_with_the_marker_not_the_scheduler_dump(tmp_path):
    """vLLM dumps its whole scheduler state on the line above the fatal error."""
    excerpt = death_excerpt(str(_engine_death_log(tmp_path)))

    assert excerpt is not None
    assert excerpt.splitlines()[0].endswith("EngineCore encountered a fatal error.")
    assert "Dumping scheduler output" not in excerpt


def test_the_cause_outranks_the_consequence_it_triggered(tmp_path):
    """`EngineDeadError` is what the API server saw; the OOM is why."""
    excerpt = death_excerpt(str(_engine_death_log(tmp_path)))

    assert excerpt is not None
    assert "HIP out of memory" in excerpt
    lines = excerpt.splitlines()
    oom = next(i for i, line in enumerate(lines) if "HIP out of memory" in line)
    dead = next((i for i, line in enumerate(lines) if "EngineDeadError" in line), len(lines))
    assert oom < dead, "the cause must reach the classifier ahead of the consequence"


def test_a_log_with_no_fatal_marker_still_yields_nothing(tmp_path):
    """Unchanged: a healthy log must not produce a death excerpt."""
    log = tmp_path / "server.log"
    log.write_text("(APIServer pid=1) INFO:     Application startup complete.\n" * 50, encoding="utf-8")

    assert death_excerpt(str(log)) is None


def test_a_bootstrap_wrapper_keeps_the_root_cause_above_it(tmp_path):
    """The legacy markers wrap a cause that sits *above* them.

    "Engine core initialization failed ... See root cause above" names nothing
    a classifier can act on; the exception on the preceding line does. Extracting
    only the marker and what follows -- right for a post-startup engine death --
    would drop that cause and classify the failure as unknown.
    """
    from hyperloom.common.failure_signature import classify_failure

    log = tmp_path / "server.log"
    log.write_text(
        "\n".join(
            [
                "(VllmWorker pid=3) INFO starting engine",
                "(VllmWorker pid=3) ERROR torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
                "(EngineCore pid=2) ERROR RuntimeError: Engine core initialization failed. "
                "See root cause above. Failed core proc(s): {}",
            ]
        ),
        encoding="utf-8",
    )

    excerpt = death_excerpt(str(log))

    assert excerpt is not None
    assert "out of memory" in excerpt.lower(), "the cause above the wrapper must survive"
    assert classify_failure(excerpt).kind == "resource_constraint"


def test_a_death_past_any_head_bound_and_outside_the_tail_is_still_found(tmp_path):
    """Streaming, not sampling: a bounded head read leaves the middle unsearched.

    A server healthy for a long while, then dead, then flooding the log with
    downstream errors puts its fatal marker beyond any fixed head window and
    before any fixed tail window.
    """
    from hyperloom.common.failure_signature import classify_failure

    log = tmp_path / "server.log"
    filler = "(APIServer pid=1) INFO:     healthy request served fine and produced ordinary output\n"
    with log.open("w", encoding="utf-8") as fh:
        written = 0
        while written < 17 * 1024 * 1024:  # past a 16 MiB head bound
            fh.write(filler)
            written += len(filler)
        fh.write("(EngineCore pid=2) ERROR [core.py:1138] EngineCore encountered a fatal error.\n")
        fh.write(
            "(EngineCore pid=2) ERROR [core.py:1138] RuntimeError: Worker failed with error "
            "'HIP out of memory. Tried to allocate 10.54 GiB'\n"
        )
        trailing = '(APIServer pid=1) INFO:     "POST /v1/completions HTTP/1.1" 500 Internal Server Error\n'
        for _ in range(4000):  # past a 64 KiB tail window
            fh.write(trailing)

    excerpt = death_excerpt(str(log))

    assert excerpt is not None
    assert "HIP out of memory" in excerpt
    assert classify_failure(excerpt).kind == "resource_constraint"


def test_a_legacy_marker_that_contains_a_fatal_one_keeps_legacy_handling(tmp_path):
    """``EngineDeadError`` is a substring of ``AsyncEngineDeadError``.

    Classing by substring without ordering sends a legacy line down the
    post-startup path, which keeps no leading context -- and for these markers
    the actionable cause is exactly the line above.
    """
    from hyperloom.common.failure_signature import classify_failure

    for legacy in ("AsyncEngineDeadError", "raise EngineDeadError"):
        log = tmp_path / f"server-{legacy.replace(' ', '_')}.log"
        log.write_text(
            "\n".join(
                [
                    "(VllmWorker pid=3) ERROR torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
                    f"(APIServer pid=1) ERROR {legacy}: the engine is gone",
                ]
            ),
            encoding="utf-8",
        )

        excerpt = death_excerpt(str(log))

        assert excerpt is not None, legacy
        assert "out of memory" in excerpt.lower(), f"{legacy} must keep the cause above it"
        assert classify_failure(excerpt).kind == "resource_constraint", legacy


def test_death_excerpt_keeps_the_exception_below_the_marker(tmp_path):
    """``EngineCore failed to start`` precedes its traceback; on Python 3.14 the cause sits 62 lines below it."""
    from hyperloom.common.failure_signature import is_engine_capacity_error

    err = "(EngineCore pid=14353) ERROR 11-09 16:41:10 [core.py:1349]"
    marker = f"{err} EngineCore failed to start."
    cause = f"{err} ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (237)."
    lines = [f"(EngineCore pid=14353) INFO 11-09 16:41:10 [kv_cache_utils.py:2235] line {i}" for i in range(56)]
    lines += [marker, f"{err} Traceback (most recent call last):"]
    lines += [f"{err}     frame {i}" if i % 2 else f"{err}     ~~~^^^ {i}" for i in range(60)]
    lines += [
        cause,
        "(EngineCore pid=14353) Process EngineCore:",
        "(EngineCore pid=14353) Traceback (most recent call last):",
    ]
    lines += ["(APIServer pid=13758) RuntimeError: Engine core initialization failed. See root cause above."]
    assert lines.index(cause) - lines.index(marker) == 62
    log_path = tmp_path / "server.log"
    log_path.write_text("\n".join(lines) + "\n")
    excerpt = death_excerpt(str(log_path))
    assert excerpt is not None
    assert "EngineCore failed to start" in excerpt
    assert is_engine_capacity_error(excerpt)
