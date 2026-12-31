# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A server session's base launch is resolved from the operator's launch file, else a recipe source, else the default
table, with its env recorded as written and HF_TOKEN frozen as a sha256; what cannot be the base is refused with the
reason."""

from __future__ import annotations

import dataclasses
import json
import socket
import subprocess

import pytest

import inference_suite
from hyperloom.launch import resolve
from hyperloom.launch.resolve import BaseLaunchUnresolved, SessionLaunch, resolve_server_base
from hyperloom.launch.tests.recorded_sources import record_fetches, snapshot
from hyperloom_common.gpu_card import SESSION_CARD_ENV, GpuCard
from inference_suite.contracts import Redacted, SourceKind, Workload, held_env
from inference_suite.recipe.resolve import UnreadSource

_DSR1 = "deepseek-ai/DeepSeek-R1-0528"
_GLM52 = "zai-org/GLM-5.2-FP8"
_MI355X = GpuCard("AMD Instinct MI355X", "75a3", "gfx950", 256, 294912, 8000.0, 2400)


@pytest.fixture(autouse=True)
def _no_io_and_no_card(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the test ran a subprocess or opened a connection")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.delenv(SESSION_CARD_ENV, raising=False)


@pytest.fixture
def fetched(monkeypatch) -> list:
    """Every ``(query, user_file)`` the sources were read for."""
    return record_fetches(monkeypatch)


def _publish_gfx(monkeypatch, gfx: str) -> None:
    monkeypatch.setenv(SESSION_CARD_ENV, json.dumps(dataclasses.asdict(dataclasses.replace(_MI355X, gfx=gfx))))


def _launch(**overrides) -> SessionLaunch:
    values = dict(
        model=_DSR1,
        framework="sglang",
        board="mi355x",
        workload=Workload.FIXED,
        concurrencies=(64, 4, 64),
        gpus=8,
        tp=8,
        ep=1,
        isl=8192,
        osl=1024,
    )
    values.update(overrides)
    return SessionLaunch(**values)


def _agentx(**overrides) -> SessionLaunch:
    return _launch(workload=Workload.AGENTX, concurrencies=(8,), isl=None, osl=None, **overrides)


def _unresolved(launch: SessionLaunch) -> str:
    with pytest.raises(BaseLaunchUnresolved) as exc:
        resolve_server_base(launch)
    return str(exc.value)


def _checkpoint(tmp_path, architecture: str) -> str:
    model = tmp_path / "renamed-checkpoint"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": [architecture]}))
    return str(model)


@pytest.mark.parametrize(
    ("board", "gfx", "architecture"),
    [
        ("r9700", "gfx1201", "Qwen3_5ForConditionalGeneration"),
        ("r9600d", "gfx1201", "Qwen3_5MoeForConditionalGeneration"),
        ("w7900", "gfx1100", "Qwen3_5ForConditionalGeneration"),
        ("radeon8060s", "gfx1151", "Qwen3_5ForConditionalGeneration"),
        ("radeon8060s", "gfx1151", "Qwen3_5MoeForConditionalGeneration"),
    ],
)
def test_rdna_sglang_takes_the_qwen35_hybrid_override(tmp_path, fetched, monkeypatch, board, gfx, architecture):
    _publish_gfx(monkeypatch, gfx)

    base = resolve_server_base(_launch(model=_checkpoint(tmp_path, architecture), board=board, tp=1))

    assert base.source.kind is SourceKind.DEFAULT_TABLE
    assert "--disable-overlap-schedule" in base.args
    assert "--disable-radix-cache" not in base.args
    assert any("Mamba" in warning for warning in base.warnings)


@pytest.mark.parametrize(
    ("gfx", "architecture", "reference"),
    [
        ("gfx1201", "Qwen3ForCausalLM", False),
        ("gfx1151", "Qwen3ForCausalLM", False),
        ("gfx1151", "Qwen3_5ForConditionalGeneration", True),
        ("gfx942", "Qwen3_5ForConditionalGeneration", False),
        ("gfx1201", "Qwen3_5ForConditionalGeneration", True),
    ],
)
def test_sglang_hybrid_override_leaves_other_launches_alone(
    tmp_path, fetched, monkeypatch, gfx, architecture, reference
):
    _publish_gfx(monkeypatch, gfx)
    script = tmp_path / "launch.sh"
    script.write_text("python3 -m sglang.launch_server --tp-size 1\n")

    base = resolve_server_base(
        _launch(
            model=_checkpoint(tmp_path, architecture),
            board="r9700",
            tp=1,
            reference=str(script) if reference else "",
        )
    )

    assert base.source.kind is (SourceKind.USER_FILE if reference else SourceKind.DEFAULT_TABLE)
    assert "--disable-overlap-schedule" not in base.args
    assert "--disable-radix-cache" not in base.args


def test_sglang_hybrid_override_does_not_change_an_explicit_frozen_default(tmp_path, fetched, monkeypatch):
    _publish_gfx(monkeypatch, "gfx1201")
    model = tmp_path / "checkpoint"
    model.mkdir()
    launch = _launch(model=str(model), board="r9700", tp=1)
    original = resolve_server_base(launch)
    assert original.source.kind is SourceKind.DEFAULT_TABLE
    (model / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5ForConditionalGeneration"]}))
    frozen = tmp_path / "base_launch.json"
    frozen.write_text(json.dumps(original.to_document()))

    reused = resolve_server_base(dataclasses.replace(launch, reference=str(frozen)))

    assert reused.args == original.args
    assert reused.digest() == original.digest()


def test_the_operator_file_is_the_base_with_its_env_as_written_and_hf_token_filled_from_the_host(tmp_path, fetched):
    script = tmp_path / "launch.sh"
    script.write_text(
        "export SGLANG_USE_AITER=1\nexport HF_TOKEN=hunter2\nexport FOO_TOKEN_LAYOUT=1\n"
        "python3 -m sglang.launch_server --model-path /models/r1 --tp 4 --mem-fraction-static 0.7 --port 30000"
        " --prefill-delayer-token-usage-low-watermark 0.7\n"
    )

    base = resolve_server_base(_launch(tp=4, reference=str(script)))

    assert base.source.kind is SourceKind.USER_FILE
    assert fetched[0][1].location == str(script)
    assert base.args == (
        "--tp",
        "4",
        "--mem-fraction-static",
        "0.7",
        "--prefill-delayer-token-usage-low-watermark",
        "0.7",
    )
    assert isinstance(base.env["HF_TOKEN"], Redacted)
    assert "hunter2" not in json.dumps(base.to_document())
    assert base.model.path == _DSR1
    assert held_env(base.env, {"HF_TOKEN": "hunter2"}) == {
        "SGLANG_USE_AITER": "1",
        "HF_TOKEN": "hunter2",
        "FOO_TOKEN_LAYOUT": "1",
    }


@pytest.mark.parametrize(
    "name", ["LD_PRELOAD", "PYTHONPATH", "HF_ENDPOINT", "HTTPS_PROXY", "TMPDIR", "TP", "CONC", "MODEL_PATH"]
)
def test_an_operator_file_setting_what_no_launch_may_take_from_a_source_is_refused_naming_it(tmp_path, fetched, name):
    script = tmp_path / "launch.sh"
    script.write_text(
        f"export SGLANG_USE_AITER=1\nexport {name}=/x\npython3 -m sglang.launch_server --model-path /models/r1 --tp 4\n"
    )

    reason = _unresolved(_launch(tp=4, reference=str(script)))

    assert f"env {name}" in reason and "SGLANG_USE_AITER" not in reason


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("OPENAI_API_KEY", "opaque"),
        ("HUGGING_FACE_HUB_TOKEN", "hf_" + "q" * 34),
    ],
)
def test_a_frozen_base_holding_a_credential_is_refused_naming_it_and_where_to_keep_it(tmp_path, fetched, name, value):
    launch = _launch()
    held = dataclasses.replace(resolve_server_base(launch), env={name: value})
    frozen = tmp_path / "base_launch.json"
    frozen.write_text(json.dumps(held.to_document()))

    reason = _unresolved(dataclasses.replace(launch, reference=str(frozen)))

    assert f"credential in env {name}" in reason and "the workspace .env" in reason
    assert value not in reason


@pytest.mark.parametrize(
    "credential",
    ["--api-key X", "--api-key=X", "--hf-token=hf_" + "q" * 34, "--hf-token hf_" + "q" * 34],
)
def test_an_operator_file_passing_a_credential_as_an_arg_is_refused_naming_where_never_the_value(
    tmp_path, fetched, credential
):
    script = tmp_path / "launch.sh"
    script.write_text(f"python3 -m sglang.launch_server --model-path /models/r1 --tp 4 {credential}\n")

    reason = _unresolved(_launch(tp=4, reference=str(script)))

    assert "passes a credential on the launch line" in reason and "export it in the environment" in reason
    assert " X" not in reason and "qqqq" not in reason


@pytest.mark.parametrize(
    ("script", "tp", "reason"),
    [
        ("python3 -m sglang.launch_server --tp $TP\n", 8, "from shell variables"),
        ('# hyperloom-launch-controls: {"args_mode": "replace"}\npython3 -m sglang.launch_server\n', 8, "controls"),
        ("echo hello\n", 8, "no sglang serving entrypoint"),
        ("python3 -m sglang.launch_server --tp 4\n", 8, "the query asks for tp 8, the launch runs 4"),
    ],
)
def test_an_operator_file_that_cannot_be_the_base_is_refused(tmp_path, fetched, script, tp, reason):
    path = tmp_path / "launch.sh"
    path.write_text(script)

    assert reason in _unresolved(_launch(tp=tp, reference=str(path)))


def test_an_unreadable_operator_file_is_refused_before_any_source_is_read(tmp_path, fetched):
    assert "could not be resolved" in _unresolved(_launch(reference=str(tmp_path / "missing.sh")))
    assert fetched == []


@pytest.mark.parametrize(
    ("layout", "config", "expected"),
    [
        ("hub/models--deepseek-ai--DeepSeek-R1-0528/snapshots/abc", {}, _DSR1),
        ("models/DeepSeek-R1-0528", {"_name_or_path": _DSR1}, _DSR1),
        ("models/DeepSeek-R1-0528", {"_name_or_path": "/scratch/r1"}, "DeepSeek-R1-0528"),
        ("models/DeepSeek-R1-0528", None, "DeepSeek-R1-0528"),
    ],
)
def test_a_local_checkpoint_is_queried_by_the_hub_id_it_records(tmp_path, fetched, layout, config, expected):
    model = tmp_path / layout
    model.mkdir(parents=True)
    if config is not None:
        (model / "config.json").write_text(json.dumps(config))

    resolve_server_base(_launch(model=str(model), tp=1))

    assert fetched[0][0].model_id == expected


def test_a_hub_id_is_queried_with_its_org_and_case(fetched):
    resolve_server_base(_launch(model="deepseek-ai/DeepSeek-R1-0528/"))

    assert fetched[0][0].model_id == _DSR1


def test_a_display_name_is_the_query_model(fetched):
    resolve_server_base(_launch(model_display_name="DeepSeek-R1-0528-quantized", tp=1))

    assert fetched[0][0].model_id == "DeepSeek-R1-0528-quantized"


def test_an_agentx_session_no_recipe_serves_is_refused_without_a_default(fetched):
    reason = _unresolved(_agentx(model="Qwen/Qwen3-8B", tp=1))

    assert "no source serves" in reason
    assert "inferencex: no entry serves Qwen/Qwen3-8B with sglang on a mi355x" in reason
    assert "default_table" not in reason


def test_an_agentx_session_whose_sources_cannot_be_read_is_refused(monkeypatch):
    unread = UnreadSource("InferenceX main", "connection refused")
    monkeypatch.setattr(
        resolve,
        "fetch_sources",
        lambda query, *, user_file=None, inferencex_commit="": dataclasses.replace(snapshot(), unread=unread),
    )

    assert "InferenceX main could not be read: connection refused" in _unresolved(
        _agentx(model=_GLM52, tp=None, ep=None)
    )


def test_a_refused_inferencex_commit_is_refused_naming_what_the_commit_lacks(monkeypatch):
    def refuse(query, *, user_file=None, inferencex_commit=""):
        raise inference_suite.InferencexCommitRefused(f"InferenceX {inferencex_commit} lacks infx.x.verifier")

    monkeypatch.setattr(resolve, "fetch_sources", refuse)

    assert "InferenceX 8a76a78e41 lacks infx.x.verifier" in _unresolved(_launch(inferencex_commit="8a76a78e41"))
