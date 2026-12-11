# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The pins ``--pin-server-args`` asks for, taken from the base launch: the value the base gives a flag, unset for a flag
it does not set, and what no pin can hold, on the base or on the launch every test starts with."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.launch.server_pins import SERVER_PINS_FILE, ServerPins, read_server_pins
from hyperloom.launch.session_base import server_base_at
from hyperloom.measure import points
from hyperloom.measure.points import CanonicalMeasurement, default_canonical
from hyperloom.measure.surface import MeasurementSurface
from hyperloom.measure.tests._recipes import clear_workload_env
from hyperloom.measure.tests.test_points import agentx_source
from hyperloom.launch.tests._session_base import session_base
from hyperloom.rounds.suite.config import suite_config
from hyperloom.rounds.tests.test_suite_config import _base, _point, _settings
from hyperloom.rounds.workload.workload_envs import WorkloadShape, default_baseline_config
from hyperloom_multibranch.cli_pin_options import pin_names
from hyperloom_multibranch.scheduling.peers import PeersUnavailable
from hyperloom_multibranch.scheduling.session_base import PinRefused, freeze_server_pins, pins_from_base
from inference_suite.compose import RoundFacts, compose
from inference_suite.contracts import BaseLaunch, SourcePointLaunch, Workload
from inference_suite.contracts.launch import Launch, VersionCheck


def _with(base: BaseLaunch, *args: str) -> BaseLaunch:
    return replace(base, args=(*base.args, *args))


def _session(base: BaseLaunch) -> CanonicalMeasurement:
    return CanonicalMeasurement(Path("canonical.yaml"), MeasurementSurface({}), 32, frozen_base=base)


@pytest.fixture()
def bare_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test of the session starts its server with nothing past its base launch."""
    monkeypatch.setattr(points, "served_launch", lambda canonical, launch: points.ServedLaunch("", {}))


def test_a_flag_the_base_sets_is_pinned_at_its_value_and_one_it_does_not_is_pinned_unset() -> None:
    pins = pins_from_base(("gpu-memory-utilization", "max-num-seqs"), _base("vllm"))

    assert pins == ServerPins(("--gpu-memory-utilization", "0.95"), ("--max-num-seqs",))


def test_a_switch_the_base_sets_is_pinned_without_a_value() -> None:
    assert pins_from_base(("trust-remote-code",), _base("vllm")) == ServerPins(("--trust-remote-code",))


def test_the_names_are_pinned_in_the_order_they_are_given() -> None:
    pins = pins_from_base(("max-num-seqs", "trust-remote-code", "enable-prefix-caching"), _base("vllm"))

    assert pins == ServerPins(("--trust-remote-code",), ("--max-num-seqs", "--enable-prefix-caching"))


def test_a_short_spelling_in_the_base_is_pinned_under_its_long_one() -> None:
    assert pins_from_base(("tp",), _base("atom")) == ServerPins(("--tensor-parallel-size", "2"))


def test_a_flag_is_pinned_at_the_value_its_other_spelling_gives_in_the_base() -> None:
    pins = pins_from_base(("tensor-parallel-size",), _base("atom"))

    assert pins == ServerPins(("--tensor-parallel-size", "2"))


def test_the_last_value_the_base_gives_a_flag_is_pinned() -> None:
    base = _with(_base("vllm"), "--gpu-memory-utilization", "0.5")

    assert pins_from_base(("gpu-memory-utilization",), base) == ServerPins(("--gpu-memory-utilization", "0.5"))


def test_a_base_negating_a_switch_pins_the_negation() -> None:
    base = _with(_base("vllm"), "--no-enable-prefix-caching")

    assert pins_from_base(("enable-prefix-caching",), base) == ServerPins(("--no-enable-prefix-caching",))


def test_the_context_length_is_pinned_at_the_value_the_base_gives_it() -> None:
    base = _with(_base("vllm"), "--max-model-len", "4096")

    assert pins_from_base(("max-model-len",), base) == ServerPins(("--max-model-len", "4096"))


def test_the_context_length_the_launcher_passes_on_every_round_cannot_be_pinned_unset() -> None:
    with pytest.raises(PinRefused, match="passed on every round"):
        pins_from_base(("max-model-len",), _base("vllm"))


def test_the_context_length_of_a_framework_whose_launcher_leaves_it_can_be_pinned_unset_where_no_test_sets_it() -> None:
    assert pins_from_base(("context-length",), _base("sglang")) == ServerPins(unset=("--context-length",))


#: What every test of an SGLang session starts its server with on the base: the flags the session adds itself.
SGLANG_SERVED = "--context-length 8192 --watchdog-timeout 600 --random-seed 0"


@pytest.mark.parametrize("name", ["context-length", "watchdog-timeout", "random-seed"])
def test_a_flag_every_test_s_launch_sets_cannot_be_pinned_unset(name: str) -> None:
    with pytest.raises(PinRefused, match=f"every test's launch sets --{name} .*, so {name} cannot be pinned unset"):
        pins_from_base((name,), _base("sglang"), SGLANG_SERVED)


def test_a_flag_every_test_s_launch_serves_at_another_value_than_the_base_cannot_be_pinned() -> None:
    with pytest.raises(
        PinRefused,
        match="the base launch gives --gpu-memory-utilization 0.95 but every test's launch serves "
        "--gpu-memory-utilization 0.9, so gpu-memory-utilization cannot be pinned",
    ):
        pins_from_base(("gpu-memory-utilization",), _base("vllm"), "--gpu-memory-utilization 0.9 --seed 0")


def test_a_flag_every_test_s_launch_serves_at_the_base_value_is_pinned_at_it() -> None:
    served = "--gpu-memory-utilization=0.95 --seed 0"

    pins = pins_from_base(("gpu-memory-utilization", "max-num-seqs"), _base("vllm"), served)

    assert pins == ServerPins(("--gpu-memory-utilization", "0.95"), ("--max-num-seqs",))


@pytest.mark.parametrize(
    ("agentx", "name"),
    [
        (False, "context-length"),
        (False, "watchdog-timeout"),
        (False, "random-seed"),
        (True, "context-length"),
        (True, "random-seed"),
    ],
    ids=lambda value: {False: "inferencex", True: "agentx"}.get(value, value),
)
def test_a_flag_the_session_adds_to_every_sglang_test_stops_the_session_before_it_measures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agentx: bool, name: str
) -> None:
    clear_workload_env(monkeypatch, tmp_path)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"max_position_embeddings": 32768}))
    base = session_base(("--kv-cache-dtype", "fp8_e4m3", "--mem-fraction-static", "0.8"), {"SGLANG_USE_AITER": "1"})
    if agentx:
        base = replace(base, query=replace(base.query, workload=Workload.AGENTX, isl=None, osl=None))
    config = agentx_source(tmp_path / "bench" / "benchmark.yaml", 32) if agentx else default_baseline_config()
    canonical = default_canonical(
        tmp_path / "canonical",
        primary_concurrency=32,
        config_path=config,
        model_path=str(model),
        frozen_base=base,
        shape=WorkloadShape(),
    )
    toolbox = tmp_path / "toolbox"
    toolbox.mkdir()

    with pytest.raises(PeersUnavailable, match=f"every test's launch sets --{name} "):
        freeze_server_pins(toolbox, canonical, (name,))

    assert not (toolbox / SERVER_PINS_FILE).exists()


def test_two_names_of_one_option_are_refused() -> None:
    with pytest.raises(PinRefused, match="tp and tensor-parallel-size, which are one option"):
        pins_from_base(("tp", "tensor-parallel-size"), _base("vllm"))


def test_an_abbreviation_of_a_flag_the_base_sets_is_refused() -> None:
    with pytest.raises(PinRefused, match="gpu-memory-util abbreviates --gpu-memory-utilization"):
        pins_from_base(("gpu-memory-util",), _base("vllm"))


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("max-model-len", ("max-model-len",)),
        ("--max-model-len, enable_prefix_caching", ("max-model-len", "enable-prefix-caching")),
        ("a1,b-2", ("a1", "b-2")),
    ],
)
def test_the_option_value_is_a_list_of_flag_names_spelled_as_the_server_does(text: str, names: tuple[str, ...]) -> None:
    assert pin_names(text) == names


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "at least one"),
        (" , ", "at least one"),
        ("m", "one-letter"),
        ("max-model-len,max_model_len", "more than once"),
        ("max-model-len=4096", "not a flag name"),
        ("--max-model-len 4096", "not a flag name"),
        ("max.model", "not a flag name"),
    ],
)
def test_a_value_that_names_no_whole_long_flag_is_refused(text: str, match: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match=match):
        pin_names(text)


@pytest.mark.usefixtures("bare_tests")
def test_freezing_pins_writes_them_beside_the_base_and_a_resume_with_the_same_names_keeps_them(tmp_path: Path) -> None:
    session = _session(_base("vllm"))

    first = freeze_server_pins(tmp_path, session, ("gpu-memory-utilization",))
    again = freeze_server_pins(tmp_path, session, ("gpu-memory-utilization",))

    assert first == again == read_server_pins(tmp_path)
    assert first == ServerPins(("--gpu-memory-utilization", "0.95"))


def test_a_session_without_pins_freezes_no_file(tmp_path: Path) -> None:
    assert freeze_server_pins(tmp_path, _session(_base("vllm")), ()) == ServerPins()
    assert not (tmp_path / SERVER_PINS_FILE).exists()


@pytest.mark.usefixtures("bare_tests")
@pytest.mark.parametrize("names", [(), ("max-num-seqs",)], ids=["none", "another flag"])
def test_a_resume_asking_for_other_pins_than_the_session_froze_is_refused(
    tmp_path: Path, names: tuple[str, ...]
) -> None:
    session = _session(_base("vllm"))
    freeze_server_pins(tmp_path, session, ("gpu-memory-utilization",))

    with pytest.raises(PeersUnavailable, match="froze the server pins"):
        freeze_server_pins(tmp_path, session, names)


@pytest.mark.parametrize("names", [("max-num-seqs",), ("gpu-memory-utilization",)], ids=["unset", "at a value"])
def test_a_sweep_level_seeded_with_the_sources_launch_at_its_concurrency_composes_under_the_pins(
    names: tuple[str, ...],
) -> None:
    base = _base("vllm")
    at_8 = SourcePointLaunch(8, (*base.args, "--max-num-seqs", "8", "--gpu-memory-utilization", "0.5"), base.env)
    point = replace(base.point, source_concs=(8, 64), source_launches=(at_8, SourcePointLaunch(64, base.args, {})))
    base = replace(base, point=point)
    pins = pins_from_base(names, base)
    seed = server_base_at(base, 8, pins)
    document = _point("vllm", RUN_EVAL="false", CONC="8", EXTRA_VLLM_ARGS=seed.args)

    config = suite_config(document, base, replace(_settings(), pins=pins))

    assert isinstance(compose(config, base, RoundFacts("0" * 64, "0.0.0", VersionCheck.NOT_APPLICABLE)), Launch)


@pytest.mark.usefixtures("bare_tests")
def test_pins_the_base_cannot_hold_stop_the_session_before_it_measures(tmp_path: Path) -> None:
    with pytest.raises(PeersUnavailable, match="server pins cannot be set"):
        freeze_server_pins(tmp_path, _session(_base("vllm")), ("max-model-len",))

    assert not (tmp_path / SERVER_PINS_FILE).exists()
