"""Regression tests for GEAK handoff/current-best measurement identity."""

from __future__ import annotations

from pathlib import Path


from hyperloom.common.launch_log_evidence import observed_server_identity_from_log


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

    identity = observed_server_identity_from_log(str(log), "sglang")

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

    assert observed_server_identity_from_log(str(log), "sglang") == {
        "model_path": "/models/qwen",
        "tp_size": 8,
    }


def test_archived_sglang_server_args_rejects_executable_log_values(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text("server_args=ServerArgs(model_path=__import__('os').getcwd())\n", encoding="utf-8")

    assert observed_server_identity_from_log(str(log), "sglang") == {}
