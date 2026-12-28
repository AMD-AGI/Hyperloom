# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Regressions for bounded SGLang configuration evidence from launch logs."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.common import launch_log_evidence as evidence
from hyperloom.common.launch_log_evidence import (
    launch_argv_from_log,
    observed_model_binding_from_log,
)


@pytest.mark.parametrize("form", ["dictionary", "server_args"])
def test_server_args_records_preserve_typed_identity(tmp_path: Path, form: str) -> None:
    fields = {
        "model_path": "/models/qwen",
        "tokenizer_path": "/models/tokenizer",
        "served_model_name": "qwen",
        "tp_size": 1,
        "dp_size": 1,
        "mem_fraction_static": 0.8,
        "context_length": 6144,
        "chunked_prefill_size": 16384,
        "quantization": None,
        "dtype": "bfloat16",
        "kv_cache_dtype": "auto",
        "attention_backend": "aiter",
        "prefill_attention_backend": None,
        "decode_attention_backend": None,
        "disable_radix_cache": True,
        "trust_remote_code": False,
    }
    record = (
        repr(fields) if form == "dictionary" else f"ServerArgs({', '.join(f'{k}={v!r}' for k, v in fields.items())})"
    )
    log = tmp_path / "server.log"
    log.write_text(f"[2026-09-17 00:00:00] server_args={record}\n", encoding="utf-8")

    identity = evidence.observed_server_identity_from_log(str(log), "sglang")

    assert identity == fields
    assert list(identity) == sorted(fields)
    assert type(identity["tp_size"]) is int
    assert type(identity["mem_fraction_static"]) is float
    assert identity["disable_radix_cache"] is True
    assert identity["trust_remote_code"] is False
    assert identity["quantization"] is None
    assert evidence.launch_argv_from_log(str(log), "sglang") == ""


@pytest.mark.parametrize(
    "record",
    [
        """{
    'model_path': '/models/{qwen}(v1)[test]',
    'served_model_name': "qwen's } ) ] \\\"alias\\\"",
    'tp_size': 8,
    'unknown_config': {'nested': [(1, 2), {'delimiters': '}])'}]},
}""",
        """ServerArgs(
    model_path='/models/{qwen}(v1)[test]',
    served_model_name="qwen's } ) ] \\\"alias\\\"",
    tp_size=8,
    unknown_config={'nested': [(1, 2), {'delimiters': '}])'}]},
)""",
    ],
    ids=["dictionary", "server_args"],
)
def test_multiline_records_ignore_quoted_delimiters(tmp_path: Path, record: str) -> None:
    log = tmp_path / "server.log"
    log.write_text(f"startup\nINFO server_args = {record} trailing log text\n", encoding="utf-8")

    assert evidence.observed_server_identity_from_log(str(log), "sglang") == {
        "model_path": "/models/{qwen}(v1)[test]",
        "served_model_name": 'qwen\'s } ) ] "alias"',
        "tp_size": 8,
    }


def test_dictionary_records_exclude_sensitive_and_unknown_fields(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text(
        "server_args={'tp_size': 1, 'api_key': 'secret', 'host': 'private-host', "
        "'port': 30000, 'disable_cuda_graph': False, 'max_running_requests': None, "
        "'max_total_tokens': None, 'env': {'ACCESS_TOKEN': 'secret'}, "
        "'future_option': future_runtime_object()}\n",
        encoding="utf-8",
    )

    assert evidence.observed_server_identity_from_log(str(log), "sglang") == {"tp_size": 1}


@pytest.mark.parametrize("form", ["dictionary", "server_args"])
def test_executable_values_are_never_evaluated(tmp_path: Path, form: str) -> None:
    sentinel = tmp_path / "executed"
    executable = f"__import__('pathlib').Path({str(sentinel)!r}).touch()"
    record = f"{{'model_path': {executable}}}" if form == "dictionary" else f"ServerArgs(model_path={executable})"
    log = tmp_path / "server.log"
    log.write_text(f"server_args={record}\n", encoding="utf-8")

    assert evidence.observed_server_identity_from_log(str(log), "sglang") == {}
    assert not sentinel.exists()


@pytest.mark.parametrize(
    "record",
    [
        "{'tp_size': 1",
        "{'tp_size': 1]}",
        "{'model_path': 'unterminated}",
        "{'tp_size' 1}",
        "{'tp_size': 1, **other}",
        "{'tp_size': 1, key: 'value'}",
        "{'tp_size': 1, 2: 'value'}",
        "{key: 1 for key in ['tp_size']}",
        "ServerArgs(tp_size=1, **other)",
        "ServerArgs(tp_size=1]",
    ],
    ids=[
        "unclosed",
        "mismatched",
        "unterminated-string",
        "syntax",
        "unpacking",
        "nonliteral-key",
        "nonstring-key",
        "comprehension",
        "legacy-unpacking",
        "legacy-mismatched",
    ],
)
def test_malformed_or_nonliteral_records_are_unavailable(tmp_path: Path, record: str) -> None:
    log = tmp_path / "server.log"
    log.write_text(f"server_args={record}\n", encoding="utf-8")

    assert evidence.observed_server_identity_from_log(str(log), "sglang") == {}


@pytest.mark.parametrize("form", ["dictionary", "server_args"])
@pytest.mark.parametrize(
    "value",
    [
        "runtime_name",
        "object.attribute",
        "1 + 1",
        "b'bytes'",
        "{1, 2}",
        "[[[[[1]]]]]",
        repr("x" * 4097),
        repr([1] * 65),
        repr({str(index): index for index in range(65)}),
        "{1: 'nonstring nested key'}",
        "[" * 250 + "1" + "]" * 250,
        "+".join(["1"] * 10000),
    ],
    ids=[
        "name",
        "attribute",
        "expression",
        "bytes",
        "set",
        "too-deep",
        "long-string",
        "long-list",
        "large-mapping",
        "nested-nonstring-key",
        "parser-nesting-limit",
        "parser-recursion-limit",
    ],
)
def test_disallowed_or_oversized_values_reject_the_record(tmp_path: Path, form: str, value: str) -> None:
    record = (
        f"{{'tp_size': 1, 'served_model_name': {value}}}"
        if form == "dictionary"
        else f"ServerArgs(tp_size=1, served_model_name={value})"
    )
    log = tmp_path / "server.log"
    log.write_text(f"server_args={record}\n", encoding="utf-8")

    assert evidence.observed_server_identity_from_log(str(log), "sglang") == {}


@pytest.mark.parametrize("form", ["dictionary", "server_args"])
def test_supported_nested_values_remain_bounded_and_json_safe(tmp_path: Path, form: str) -> None:
    value = "{'z': ('name', None), 'a': [True, {'size': -1}]}"
    record = f"{{'served_model_name': {value}}}" if form == "dictionary" else f"ServerArgs(served_model_name={value})"
    log = tmp_path / "server.log"
    log.write_text(f"server_args={record}\n", encoding="utf-8")

    assert evidence.observed_server_identity_from_log(str(log), "sglang") == {
        "served_model_name": {"a": [True, {"size": -1}], "z": ["name", None]}
    }


@pytest.mark.parametrize("form", ["dictionary", "server_args"])
def test_top_level_field_count_is_capped(tmp_path: Path, form: str) -> None:
    fields = {"tp_size": 1, **{f"unknown_{index}": None for index in range(2048)}}
    record = (
        repr(fields) if form == "dictionary" else f"ServerArgs({', '.join(f'{k}={v!r}' for k, v in fields.items())})"
    )
    log = tmp_path / "server.log"
    log.write_text(f"server_args={record}\n", encoding="utf-8")

    assert evidence.observed_server_identity_from_log(str(log), "sglang") == {}


@pytest.mark.parametrize("extra", [0, 1], ids=["at-cap", "past-cap"])
def test_log_character_scan_is_capped(tmp_path: Path, extra: int) -> None:
    record = "server_args={'tp_size': 1}"
    log = tmp_path / "server.log"
    log.write_text(" " * (512 * 1024 - len(record) + extra) + record, encoding="utf-8")

    assert evidence.observed_server_identity_from_log(str(log), "sglang") == ({"tp_size": 1} if extra == 0 else {})


@pytest.mark.parametrize("lines", [2047, 2048], ids=["at-cap", "past-cap"])
def test_log_line_scan_is_capped(tmp_path: Path, lines: int) -> None:
    log = tmp_path / "server.log"
    log.write_text("startup noise\n" * lines + "server_args={'tp_size': 1}\n", encoding="utf-8")

    assert evidence.observed_server_identity_from_log(str(log), "sglang") == ({"tp_size": 1} if lines == 2047 else {})


def test_missing_log_is_unavailable(tmp_path: Path) -> None:
    assert evidence.observed_server_identity_from_log(str(tmp_path / "missing.log"), "sglang") == {}


def test_the_config_read_keeps_the_settings_identity_discards(tmp_path: Path) -> None:
    """The filter needs the tuned knobs, which SGLang's identity allowlist drops.

    Both engines, one record each. A value that is not a literal (an object
    repr, which vLLM prints routinely) costs its own key and not the record.
    vLLM's record holds only non-default settings, every one of them asked for,
    so its identity is the whole record.
    """
    cases = {
        "sglang": (
            "[2026-09-17 00:00:00] server_args={record}",
            {"tp_size": 8, "enable_hierarchical_cache": True, "cuda_graph_bs": [1, 2, 4]},
            {"tp_size": 8},
        ),
        "vllm": (
            "INFO 09-17 00:00:00 non-default args: {record}",
            {"tensor_parallel_size": 8, "enable_prefix_caching": True, "moe_backend": "aiter"},
            {"tensor_parallel_size": 8, "enable_prefix_caching": True, "moe_backend": "aiter"},
        ),
    }
    for framework, (line, record, identity) in cases.items():
        log = tmp_path / f"{framework}.log"
        # ``Config(x=1)`` is spliced in after repr: it is not a literal.
        text = repr(record)[:-1] + ", 'sampling': Config(x=1)}"
        log.write_text(line.format(record=text) + "\n", encoding="utf-8")

        assert evidence.observed_server_config_from_log(str(log), framework) == record, framework
        # The same record through the identity read keeps only what that engine's identity names.
        assert evidence.observed_server_identity_from_log(str(log), framework) == identity, framework


def test_the_attention_dp_size_is_part_of_the_observed_identity(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text("server_args={'tp_size': 8, 'dp_size': 1, 'attn_dp_size': 8}\n", encoding="utf-8")

    assert evidence.observed_server_identity_from_log(str(log), "sglang") == {
        "tp_size": 8,
        "dp_size": 1,
        "attn_dp_size": 8,
    }


def _forwarded(tmp_path: Path, argv: str) -> str:
    """The flags :func:`launch_argv_from_log` keeps of an SGLang launch line carrying ``argv``."""
    log = tmp_path / "server.log"
    log.write_text(f"+ python3 -m sglang.launch_server --model-path /models/x {argv}\n", encoding="utf-8")
    return launch_argv_from_log(str(log), "sglang")


def test_the_forwarded_flags_drop_run_specific_space_form(tmp_path: Path) -> None:
    assert _forwarded(tmp_path, "--tensor-parallel-size 8 --mem-fraction-static 0.9") == "--mem-fraction-static 0.9"


def test_the_forwarded_flags_drop_equals_form(tmp_path: Path) -> None:
    assert _forwarded(tmp_path, "--host=0.0.0.0 --port=30000 --disable-radix-cache") == "--disable-radix-cache"


def test_the_forwarded_flags_drop_profiling_flags(tmp_path: Path) -> None:
    assert _forwarded(tmp_path, "--enable-profile --chunked-prefill-size 2048") == "--chunked-prefill-size 2048"


def test_a_valueless_run_specific_flag_does_not_eat_the_next_flag(tmp_path: Path) -> None:
    assert _forwarded(tmp_path, "--pid --disable-radix-cache") == "--disable-radix-cache"


def test_the_forwarded_flags_fall_back_on_a_shlex_error(tmp_path: Path) -> None:
    assert "--mem-fraction-static" in _forwarded(tmp_path, '--mem-fraction-static 0.9 "unterminated')


def test_launch_argv_from_log_extracts_and_strips(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text(
        "some preamble\n"
        "+ python3 -m sglang.launch_server --model-path /models/x "
        "--tensor-parallel-size 8 --mem-fraction-static 0.9\n",
        encoding="utf-8",
    )
    flags = launch_argv_from_log(str(log), "sglang")
    assert flags == "--mem-fraction-static 0.9"


def test_launch_argv_from_log_returns_empty_when_marker_absent(
    tmp_path: Path,
) -> None:
    log = tmp_path / "server.log"
    log.write_text("no engine launch here\n", encoding="utf-8")
    assert launch_argv_from_log(str(log), "sglang") == ""


def test_launch_argv_from_log_returns_empty_for_missing_file(tmp_path: Path) -> None:
    assert launch_argv_from_log(str(tmp_path / "nope.log"), "sglang") == ""


def test_launch_argv_from_log_returns_empty_for_unmarked_framework(
    tmp_path: Path,
) -> None:
    # A framework with no registered argv marker never reads the log.
    log = tmp_path / "server.log"
    log.write_text(
        "+ python3 -m sglang.launch_server --model-path /models/x --mem-fraction-static 0.9\n",
        encoding="utf-8",
    )
    assert launch_argv_from_log(str(log), "xdit") == ""
    assert launch_argv_from_log(str(log), "") == ""


def test_launch_argv_from_log_falls_back_to_double_dash_scan(
    tmp_path: Path,
) -> None:
    # No regex match, but the line has a "--" run after the marker → the ``line.find("--")`` fallback path is
    # exercised.
    log = tmp_path / "server.log"
    log.write_text(
        "vllm serve --model-path /models/x --mem-fraction-static 0.9\n",
        encoding="utf-8",
    )
    flags = launch_argv_from_log(str(log), "vllm")
    assert "--mem-fraction-static 0.9" in flags


def test_vllm_module_form_yields_observed_flags(tmp_path: Path) -> None:
    """Keyed on ``--model-path``, this line could never pass the gate, so every
    vLLM session produced empty observed flags and a verdict that was
    insufficient by construction rather than by evidence."""
    log = tmp_path / "server.log"
    log.write_text(
        "INFO 09-13 10:00:00 [api_server.py:1] python3 -m vllm.entrypoints.openai.api_server "
        "--model /models/glm5 --max-num-seqs 256 --enable-chunked-prefill\n",
        encoding="utf-8",
    )
    flags = launch_argv_from_log(str(log), "vllm")
    assert flags == "--max-num-seqs 256 --enable-chunked-prefill"
    assert "/models/glm5" not in flags


def test_vllm_serve_form_yields_observed_flags_without_the_model(tmp_path: Path) -> None:
    """``vllm serve <model>`` carries the model as a positional, which the
    run-specific FLAG list cannot reach; left in it would put a host model path
    in the durable record."""
    log = tmp_path / "server.log"
    log.write_text("INFO: vllm serve /models/glm5 --max-num-seqs 256 --tensor-parallel-size 8\n", encoding="utf-8")
    flags = launch_argv_from_log(str(log), "vllm")
    assert flags == "--max-num-seqs 256"
    assert "/models/glm5" not in flags and "serve" not in flags


def test_a_line_that_names_no_model_is_not_a_launch_line(tmp_path: Path) -> None:
    """The gate still has to reject a passing mention of the marker; it was
    widened to every model spelling, not removed."""
    log = tmp_path / "server.log"
    log.write_text("INFO: vllm is starting up --max-num-seqs 256\n", encoding="utf-8")
    assert launch_argv_from_log(str(log), "vllm") == ""


def test_a_model_prefixed_flag_does_not_pass_the_gate(tmp_path: Path) -> None:
    """``--model`` is a prefix of ``--model-loader-extra-config``; a substring
    test would read that as the model operand."""
    log = tmp_path / "server.log"
    log.write_text("INFO: vllm --model-loader-extra-config {} --max-num-seqs 256\n", encoding="utf-8")
    assert launch_argv_from_log(str(log), "vllm") == ""


#: vLLM 0.33 and 0.34 log this at INFO when started without ``--enable-scale-out``.
_VLLM_SCALE_OUT_HINT = (
    "(APIServer pid=157627) INFO 11-18 01:58:50 [factories.py:105] Scale-out endpoints are disabled. "
    "Restart vllm serve with --enable-scale-out to enable them.\n"
)


def test_vllm_advice_that_names_its_own_command_is_not_a_launch_line(tmp_path: Path) -> None:
    """``with`` passes the gate as the ``serve`` operand, and the rest of the
    sentence is prose, not launch flags."""
    log = tmp_path / "server.log"
    log.write_text(_VLLM_SCALE_OUT_HINT, encoding="utf-8")
    assert launch_argv_from_log(str(log), "vllm") == ""
    assert observed_model_binding_from_log(str(log), "vllm") == {}


def test_a_launch_line_after_vllm_advice_is_still_read(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text(
        _VLLM_SCALE_OUT_HINT + "INFO: vllm serve /models/glm5 --max-num-seqs 256 --enable-chunked-prefill\n",
        encoding="utf-8",
    )
    assert launch_argv_from_log(str(log), "vllm") == "--max-num-seqs 256 --enable-chunked-prefill"


def test_a_list_flag_keeps_its_numeric_operands(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text(
        "INFO: python3 -m sglang.launch_server --model-path /models/glm5 --cuda-graph-bs 1 2 4\n", encoding="utf-8"
    )
    assert launch_argv_from_log(str(log), "sglang") == "--cuda-graph-bs 1 2 4"


def test_a_list_flag_with_word_operands_reads_as_prose(tmp_path: Path) -> None:
    """The reader's stated limit: a plain word after a flag's first operand is
    prose, so this launch is left to the engine's own record."""
    log = tmp_path / "server.log"
    log.write_text("INFO: vllm serve /models/glm5 --ignore-patterns README LICENSE\n", encoding="utf-8")
    assert launch_argv_from_log(str(log), "vllm") == ""


def test_sglang_model_path_still_passes_the_gate(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text(
        "INFO: python3 -m sglang.launch_server --model-path /models/glm5 --chunked-prefill-size 2048\n",
        encoding="utf-8",
    )
    assert launch_argv_from_log(str(log), "sglang") == "--chunked-prefill-size 2048"


_VLLM_NON_DEFAULT = (
    "(APIServer pid=1) INFO 09-14 07:03:07 [utils.py:233] non-default args: "
    "{'model_tag': '/models/m', 'port': 38035, 'model': '/models/m', "
    "'trust_remote_code': True, 'max_model_len': 4096, 'tensor_parallel_size': 4, "
    "'kv_cache_dtype': 'fp8', 'gpu_memory_utilization': 0.95, "
    "'compilation_config': CompilationConfig(level=3, backend='inductor')}\n"
)


def test_vllm_identity_is_read_from_the_record_vllm_actually_writes(tmp_path: Path) -> None:
    """vLLM prints no argv line in any log, successful or failed. It prints the
    RESOLVED argument dict, which is a better observed record than a command
    line -- it is what the parser produced rather than what was typed.

    Without this reader ``observed_server_launch_flags`` and
    ``observed_model_binding`` are empty for every vLLM session, and every
    requested setting is judged unconfirmed by construction rather than by
    evidence.
    """
    from hyperloom.common.launch_log_evidence import observed_server_identity_from_log

    log = tmp_path / "server.log"
    log.write_text(_VLLM_NON_DEFAULT, encoding="utf-8")
    identity = observed_server_identity_from_log(str(log), "vllm")

    assert identity["model"] == "/models/m"
    assert identity["tensor_parallel_size"] == 4
    assert identity["max_model_len"] == 4096
    assert identity["kv_cache_dtype"] == "fp8"
    # There is no argv line to find, and the argv reader must not invent one.
    assert launch_argv_from_log(str(log), "vllm") == ""


def test_a_non_literal_value_skips_its_key_rather_than_the_whole_record(tmp_path: Path) -> None:
    """vLLM prints object reprs inside that dict -- ``CompilationConfig(...)``.
    A single ``literal_eval`` of the dict raises on the first one and yields
    nothing, which is what makes the whole record look unreadable."""
    from hyperloom.common.launch_log_evidence import observed_server_identity_from_log

    log = tmp_path / "server.log"
    log.write_text(_VLLM_NON_DEFAULT, encoding="utf-8")
    identity = observed_server_identity_from_log(str(log), "vllm")

    assert "compilation_config" not in identity
    assert identity["model"] == "/models/m", "the literal keys must survive the non-literal one"


def test_a_log_with_no_such_record_yields_no_vllm_identity(tmp_path: Path) -> None:
    from hyperloom.common.launch_log_evidence import observed_server_identity_from_log

    log = tmp_path / "server.log"
    log.write_text("(APIServer pid=1) INFO starting up\n", encoding="utf-8")
    assert observed_server_identity_from_log(str(log), "vllm") == {}


def test_archived_sglang_server_args_log_yields_stable_observed_identity(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text(
        "INFO server_args=ServerArgs(model_path='/models/qwen', tp_size=8, "
        "mem_fraction_static=0.8, context_length=8192, kv_cache_dtype='fp8', "
        "attention_backend='aiter', prefill_attention_backend='fa3', "
        "decode_attention_backend='triton', disable_radix_cache=True, "
        "trust_remote_code=False)\n",
        encoding="utf-8",
    )

    identity = evidence.observed_server_identity_from_log(str(log), "sglang")

    assert identity == {
        "attention_backend": "aiter",
        "context_length": 8192,
        "decode_attention_backend": "triton",
        "disable_radix_cache": True,
        "kv_cache_dtype": "fp8",
        "mem_fraction_static": 0.8,
        "model_path": "/models/qwen",
        "prefill_attention_backend": "fa3",
        "tp_size": 8,
        "trust_remote_code": False,
    }


def test_archived_sglang_server_args_after_legacy_line_cap_is_observed(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text(
        "".join(f"startup noise {index}\n" for index in range(300))
        + "server_args=ServerArgs(model_path='/models/qwen', tp_size=8)\n",
        encoding="utf-8",
    )

    assert evidence.observed_server_identity_from_log(str(log), "sglang") == {
        "model_path": "/models/qwen",
        "tp_size": 8,
    }


def test_archived_sglang_server_args_rejects_executable_log_values(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text("server_args=ServerArgs(model_path=__import__('os').getcwd())\n", encoding="utf-8")

    assert evidence.observed_server_identity_from_log(str(log), "sglang") == {}
