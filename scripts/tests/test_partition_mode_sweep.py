# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hardware-free tests for ``scripts/partition_mode_sweep.py``."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

import package_folders
from hyperloom_common.checkout import package_roots
from inference_suite.contracts import FixedMetrics, Lifecycle, LifecycleMode, ProfileConfig
from inference_suite.tests.test_config_contract import _config as _contract_config
from inference_suite.tests.test_report_contract import _report

_SCRIPT = Path(__file__).resolve().parents[1] / "partition_mode_sweep.py"


def _load():
    spec = importlib.util.spec_from_file_location("partition_mode_sweep", _SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    # Registered before exec: the module's dataclasses resolve their annotations through sys.modules, and a loader
    # that skips this raises AttributeError on the first field with a default_factory.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


pms = _load()


#: One MI355X (card 0, PCI bus 0x09) in CPX beside seven untouched cards, as
#: ``rocminfo`` actually printed it. Two properties matter and both are load
#: bearing: ``BDFID`` precedes ``Compute Unit``, and the whole cards come first.
ROCMINFO_CPX = """
Agent 1
  Name:                    AMD EPYC 9575F 64-Core Processor
  Device Type:             CPU
  Compute Unit:            128
Agent 2
  Name:                    AMD EPYC 9575F 64-Core Processor
  Device Type:             CPU
  Compute Unit:            128
Agent 3
  Name:                    gfx950
  Device Type:             GPU
  BDFID:                   31744
  Compute Unit:            256
Agent 4
  Name:                    gfx950
  Device Type:             GPU
  BDFID:                   26880
  Compute Unit:            256
Agent 5
  Name:                    gfx950
  Device Type:             GPU
  BDFID:                   2304
  Compute Unit:            32
Agent 6
  Name:                    gfx950
  Device Type:             GPU
  BDFID:                   2305
  Compute Unit:            32
"""


# ------------------------------------------------------- rocminfo parsing


class TestParseHsaAgents:
    def test_cu_is_not_shifted_by_the_field_order(self):
        """BDFID precedes Compute Unit, so a line-at-a-time parser is off by one."""
        agents = pms.parse_hsa_agents(ROCMINFO_CPX)
        by_bdf = {a.bdf: a.cu for a in agents}
        assert by_bdf == {"7c:00.0": 256, "69:00.0": 256, "09:00.0": 32, "09:00.1": 32}

    def test_indices_are_positions_among_gpus_only(self):
        """The index has to be the one ROCR_VISIBLE_DEVICES uses, so CPUs cannot count."""
        agents = pms.parse_hsa_agents(ROCMINFO_CPX)
        assert [a.index for a in agents] == [0, 1, 2, 3]

    def test_bdfid_decodes_to_bus_device_function(self):
        agents = pms.parse_hsa_agents(ROCMINFO_CPX)
        first = next(a for a in agents if a.bdf == "09:00.0")
        assert (first.bus, first.device, first.function) == (0x09, 0x00, 0)

    @pytest.mark.parametrize(
        "text",
        ["Agent 1\n  Device Type:             GPU\n", ""],
        ids=["an_agent_missing_its_fields", "empty_input"],
    )
    def test_an_agent_missing_its_fields_is_dropped_not_guessed(self, text):
        assert pms.parse_hsa_agents(text) == ()


# --------------------------------------------------------- device selection


def _agents(*specs: tuple[int, int, int]) -> tuple:
    """Build agents from ``(cu, bus, function)`` triples in enumeration order."""
    return tuple(pms.HsaAgent(index=i, cu=cu, bus=bus, device=0, function=fn) for i, (cu, bus, fn) in enumerate(specs))


class TestSelectPartitionDevices:
    def test_whole_cards_enumerate_first_so_indices_are_not_zero_based(self):
        """The measured trap: under DPX the partitions are HIP devices 7 and 8."""
        agents = _agents(*[(256, 0x19 + i, 0) for i in range(7)], (128, 0x09, 0), (128, 0x09, 1))
        layout = pms.layout_for("DPX", cu_per_partition=128)
        assert pms.select_partition_devices(agents, layout, bus=0x09) == (7, 8)

    def test_spx_does_not_collect_the_untouched_neighbours(self):
        """SPX's "partition" is a whole card, so CU alone matches all eight."""
        agents = _agents(*[(256, 0x19 + i, 0) for i in range(7)], (256, 0x09, 0))
        layout = pms.layout_for("SPX", cu_per_partition=256)
        assert pms.select_partition_devices(agents, layout, bus=0x09) == (7,)

    def test_a_set_that_did_not_take_is_an_error_not_a_short_list(self):
        """Finding fewer partitions than the mode implies means the topology is stale."""
        agents = _agents((256, 0x09, 0))
        layout = pms.layout_for("CPX", cu_per_partition=32)
        with pytest.raises(pms.SweepError, match=r"CPX implies 8 partitions.*09:00\.0=256CU"):
            pms.select_partition_devices(agents, layout, bus=0x09)

    def test_nothing_on_the_bus_says_so(self):
        layout = pms.layout_for("SPX", cu_per_partition=256)
        with pytest.raises(pms.SweepError, match="nothing on that bus"):
            pms.select_partition_devices(_agents((256, 0x19, 0)), layout, bus=0x09)

    def test_selection_uses_the_shared_predicate(self):
        """The rule lives in gpu_partition; this script must not re-invent it."""
        agents = _agents((256, 0x09, 0), (32, 0x09, 1))
        assert pms.partition_device_predicate(32)(32) is True
        assert pms.partition_device_predicate(32)(256) is False
        layout = pms.layout_for("DPX", cu_per_partition=32)
        with pytest.raises(pms.SweepError):
            # Two devices on the bus, but only one is 32 CU: DPX wants two.
            pms.select_partition_devices(agents, layout, bus=0x09)


class TestPartitionCuOnBus:
    def test_a_settled_card_reports_one_width(self):
        assert pms.partition_cu_on_bus(_agents((32, 0x09, 0), (32, 0x09, 1)), 0x09) == 32

    def test_neighbours_do_not_contribute(self):
        assert pms.partition_cu_on_bus(_agents((32, 0x09, 0), (256, 0x19, 0)), 0x09) == 32

    def test_mixed_widths_mean_the_read_was_mid_transition(self):
        with pytest.raises(pms.SweepError, match="mid-transition"):
            pms.partition_cu_on_bus(_agents((32, 0x09, 0), (256, 0x09, 1)), 0x09)

    def test_an_empty_bus_is_an_error(self):
        with pytest.raises(pms.SweepError, match="no GPU on bus"):
            pms.partition_cu_on_bus(_agents((256, 0x19, 0)), 0x09)


# ------------------------------------------------------------ amd-smi payloads


class TestResidentProcesses:
    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            # The observed payload. Counting it as a process refuses every free node.
            ([{"gpu": 0, "process_list": [{"process_info": "No running processes detected"}]}], {0: 0}),
            ([{"gpu": 0, "process_list": [{"process_info": {"name": "python", "pid": 42}}]}], {0: 1}),
            ([{"gpu": 0, "process_list": [{"process_info": {"name": "  "}}]}], {0: 0}),
            # Fail closed: an unrecognised sentinel might really be a process.
            ([{"gpu": 0, "process_list": [{"process_info": "something new"}]}], {0: 1}),
            (
                [
                    {"gpu": 0, "process_list": [{"process_info": "No running processes detected"}]},
                    {"gpu": 1, "process_list": [{"process_info": {"name": "vllm"}}]},
                ],
                {0: 0, 1: 1},
            ),
            # Observed at both depths: as the list, and as the entry's process_info.
            ([{"gpu": 0, "process_list": "No running processes detected"}], {0: 0}),
            ([{"gpu": 0, "process_list": [{"name": "python", "pid": 42}]}], {0: 1}),
            ([{"gpu": 0, "process_list": []}], {0: 0}),
        ],
        ids=[
            "idle_sentinel_in_process_info",
            "a_real_process",
            "a_nameless_entry",
            "an_unexpected_string",
            "cards_separately",
            "idle_sentinel_unwrapped",
            "a_process_without_the_wrapper",
            "an_empty_list",
        ],
    )
    def test_counts_the_resident_processes_per_card(self, payload, expected):
        assert pms.resident_processes(payload) == expected


class TestResidentProcessesRefusesDrift:
    """Schema drift must raise, never read as \"nobody is using the node\"."""

    @pytest.mark.parametrize(
        ("payload", "match"),
        [
            ({"process": [{"gpu": 0, "process_list": []}]}, "amd-smi process returned"),  # a wrapper key appears
            ("No running processes detected", "amd-smi process returned"),  # the whole payload degrades to a string
            (None, "amd-smi process returned"),  # the query answers nothing
            (42, "amd-smi process returned"),
            ([["gpu", 0]], "where a GPU row was expected"),
            # A row filed under a name this parser cannot read is not an absent row.
            ([{"gpu": "card0", "process_list": []}], "not a number"),
            ([{"gpu": 0, "process_list": {"pid": 42}}], "process_list of type dict"),
            ([{"gpu": 0, "process_list": [None]}], "process entry of type NoneType"),
        ],
        ids=[
            "a_wrapper_key",
            "a_bare_string",
            "nothing",
            "a_number",
            "a_row_that_is_not_a_mapping",
            "a_renamed_gpu_id",
            "a_process_list_of_an_unmodelled_type",
            "a_process_entry_of_an_unmodelled_type",
        ],
    )
    def test_an_unmodelled_shape_is_refused(self, payload, match):
        with pytest.raises(pms.SweepError, match=match):
            pms.resident_processes(payload)

    @pytest.mark.parametrize("row", [{"process_list": []}, {"gpu": 0}, {}])
    def test_a_row_missing_either_field_is_refused(self, row):
        with pytest.raises(pms.SweepError, match="without gpu|without process_list|without gpu or process_list"):
            pms.resident_processes([row])


class TestCurrentModes:
    def test_reads_the_observed_payload(self):
        payload = {
            "current_partition": [
                {"gpu_id": 0, "memory": "NPS1", "accelerator_type": "SPX"},
                {"gpu_id": 1, "memory": "NPS1", "accelerator_type": "CPX"},
            ]
        }
        assert pms.current_modes(payload) == {0: "SPX", 1: "CPX"}

    def test_the_current_marker_asterisk_is_stripped(self):
        payload = {"current_partition": [{"gpu_id": 0, "accelerator_type": "SPX*"}]}
        assert pms.current_modes(payload) == {0: "SPX"}

    def test_not_available_is_absent_rather_than_a_mode(self):
        payload = {"current_partition": [{"gpu_id": 0, "accelerator_type": "N/A"}]}
        assert pms.current_modes(payload) == {}


class TestSupportedModes:
    def test_only_named_rows_describe_a_profile(self):
        """The profile table continues each profile in rows with blank identity."""
        payload = {
            "partition_profiles": [
                {"profile_index": 0, "accelerator_type": "SPX*", "num_partitions": 1},
                {"profile_index": None, "accelerator_type": "", "resource_type": "DMA"},
                {"profile_index": 3, "accelerator_type": "CPX", "num_partitions": 8},
            ]
        }
        assert pms.supported_modes(payload) == ("SPX", "CPX")

    def test_an_unprivileged_query_reports_nothing_not_everything(self):
        payload = {"partition_profiles": [{"accelerator_type": "N/A"}]}
        assert pms.supported_modes(payload) == ()

    def test_duplicates_collapse(self):
        payload = {
            "partition_profiles": [
                {"accelerator_type": "DPX"},
                {"accelerator_type": "DPX"},
            ]
        }
        assert pms.supported_modes(payload) == ("DPX",)


class TestCardBus:
    def test_reads_the_bus_from_a_domain_qualified_address(self):
        assert pms.card_bus([{"gpu": 0, "bdf": "0000:09:00.0"}], 0) == 0x09

    def test_reads_the_bus_without_a_domain(self):
        assert pms.card_bus([{"gpu": 1, "bdf": "7c:00.0"}], 1) == 0x7C

    def test_a_missing_card_is_an_error(self):
        with pytest.raises(pms.SweepError, match="no PCI address"):
            pms.card_bus([{"gpu": 0, "bdf": "0000:09:00.0"}], 3)


# -------------------------------------------------------------- the fan-out


class TestBuildPartitionCommand:
    @pytest.mark.parametrize(
        ("template", "expected"),
        [
            (
                ["bench", "--gpu", "{device}", "--out", "{output_dir}", "--mode", "{mode}"],
                ["bench", "--gpu", "9", "--out", "/tmp/out", "--mode", "CPX"],
            ),
            (["b", "-v"], ["b", "-v"]),
        ],
        ids=["placeholders", "no_placeholders"],
    )
    def test_substitutes_the_per_partition_values(self, template, expected):
        layout = pms.layout_for("CPX", cu_per_partition=32)
        cmd = pms.build_partition_command(
            template,
            device=9,
            output_dir=Path("/tmp/out"),
            layout=layout,
            partition_index=2,
        )
        assert cmd == expected

    def test_a_path_with_a_space_stays_one_argument(self):
        """Substitution is per already-split token, so no shell can re-split it."""
        layout = pms.layout_for("SPX", cu_per_partition=256)
        cmd = pms.build_partition_command(
            ["bench", "{output_dir}"],
            device=0,
            output_dir=Path("/tmp/my runs"),
            layout=layout,
            partition_index=0,
        )
        assert cmd == ["bench", "/tmp/my runs"]

    def test_shape_placeholders_are_available(self):
        layout = pms.layout_for("QPX", cu_per_partition=64)
        cmd = pms.build_partition_command(
            ["b", "{partitions}", "{partition_index}", "{cu}"],
            device=0,
            output_dir=Path("/x"),
            layout=layout,
            partition_index=3,
        )
        assert cmd == ["b", "4", "3", "64"]


class TestPartitionEnv:
    def test_pins_the_process_to_its_partition(self):
        layout = pms.layout_for("CPX", cu_per_partition=32)
        env = pms.partition_env({}, layout, device=11, streams_per_partition=2)
        assert env["ROCR_VISIBLE_DEVICES"] == "11"

    def test_an_inherited_hip_mask_is_replaced_by_the_partitions_own(self):
        """Two masks apply in sequence, the second indexing into the first."""
        layout = pms.layout_for("CPX", cu_per_partition=32)
        env = pms.partition_env(
            {"HIP_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "3", "HSA_VISIBLE_DEVICES": "3"},
            layout,
            device=11,
            streams_per_partition=2,
        )
        assert (env["ROCR_VISIBLE_DEVICES"], env["HIP_VISIBLE_DEVICES"]) == ("11", "0")
        assert "CUDA_VISIBLE_DEVICES" not in env and "HSA_VISIBLE_DEVICES" not in env

    def test_publishes_the_same_contract_the_optimizer_publishes(self):
        """An entrypoint written against a session's env must work here unchanged."""
        layout = pms.layout_for("CPX", cu_per_partition=32)
        env = pms.partition_env({}, layout, device=7, streams_per_partition=2)
        assert env[pms.PARTITION_MODE_ENV] == "CPX"
        assert env[pms.PARTITION_COUNT_ENV] == "8"
        assert env[pms.PARTITION_CU_ENV] == "32"
        assert env[pms.PARTITION_STREAMS_ENV] == "2"
        assert env[pms.PARTITION_TOTAL_STREAMS_ENV] == "16"

    def test_the_caller_environment_is_not_mutated(self):
        base = {"PATH": "/usr/bin"}
        layout = pms.layout_for("SPX", cu_per_partition=256)
        pms.partition_env(base, layout, device=0, streams_per_partition=1)
        assert base == {"PATH": "/usr/bin"}


# ------------------------------------------------------------- aggregation


def _run(index: int, *, throughput: float | None = 100.0, latency: float | None = 10.0, ok: bool = True):
    measurement: dict = {}
    if throughput is not None:
        measurement["output_throughput"] = throughput
    if latency is not None:
        measurement["e2el_mean_ms"] = latency
    return pms.PartitionRun(
        partition_index=index,
        hsa_device=7 + index,
        output_dir=Path("/x"),
        returncode=0 if ok else 1,
        measurement=measurement if ok else {},
        error="" if ok else "exited 1",
    )


class TestModeResult:
    def test_throughput_is_the_sum_over_partitions(self):
        """The whole point: a mode's number is every partition, loaded together."""
        result = pms.ModeResult(mode="CPX", runs=[_run(i, throughput=320.0) for i in range(8)])
        assert result.total() == pytest.approx(2560.0)

    def test_a_partially_reporting_mode_is_unmeasured_not_slow(self):
        """Summing six of eight understates by a quarter while looking like a result."""
        runs = [_run(i) for i in range(6)] + [_run(6, ok=False), _run(7, ok=False)]
        result = pms.ModeResult(mode="CPX", runs=runs)
        assert result.measured is False

    def test_every_partition_reporting_is_measured(self):
        result = pms.ModeResult(mode="DPX", runs=[_run(0), _run(1)])
        assert result.measured is True

    def test_a_mode_that_never_ran_is_not_measured(self):
        assert pms.ModeResult(mode="CPX", skipped="will not fit").measured is False

    def test_a_field_missing_on_one_partition_blocks_the_sum(self):
        """A partial sum is a wrong number, not an approximate one."""
        result = pms.ModeResult(mode="DPX", runs=[_run(0), _run(1, throughput=None)])
        assert result.total() is None

    def test_the_throughput_field_falls_back_in_preference_order(self):
        runs = [
            pms.PartitionRun(0, 7, Path("/x"), returncode=0, measurement={"total_token_throughput": 5.0}),
            pms.PartitionRun(1, 8, Path("/x"), returncode=0, measurement={"total_token_throughput": 7.0}),
        ]
        assert pms.ModeResult(mode="DPX", runs=runs).total() == pytest.approx(12.0)

    def test_latency_is_the_worst_partition_not_the_mean_of_them(self):
        """A request landing on the slow partition is not consoled by the average."""
        runs = [_run(0, latency=10.0), _run(1, latency=90.0)]
        assert pms.ModeResult(mode="DPX", runs=runs).worst_latency_ms() == pytest.approx(90.0)

    def test_latency_missing_on_one_partition_is_not_reported(self):
        runs = [_run(0, latency=10.0), _run(1, latency=None)]
        assert pms.ModeResult(mode="DPX", runs=runs).worst_latency_ms() is None


class TestCardTotalGib:
    def test_a_split_mode_reading_is_scaled_back_to_the_card(self):
        """36 GiB on a CPX partition is a 288 GiB MI355X."""
        assert pms.card_total_gib(36.0, "CPX") == pytest.approx(288.0)

    def test_an_unpartitioned_reading_is_already_the_card(self):
        assert pms.card_total_gib(288.0, "SPX") == pytest.approx(288.0)

    @pytest.mark.parametrize("bad", [None, 0.0, -1.0])
    def test_an_unknown_reading_stays_unknown(self, bad):
        assert pms.card_total_gib(bad, "SPX") is None


class TestReadDeviceGib:
    _STATIC = [
        {
            "gpu": 3,
            "asic": {"target_graphics_version": "gfx950", "num_compute_units": 32},
            "vram": {"size": {"value": 36862, "unit": "MB"}},
        }
    ]

    def test_the_device_memory_is_read_from_amd_smi_static(self, monkeypatch):
        monkeypatch.setattr(pms, "_amd_smi_json", lambda args, *a, **k: self._STATIC if args == ["static"] else None)
        assert pms.read_device_gib(3) == pytest.approx(36.0, abs=0.01)


# ----------------------------------------------------------- mode resolution


class TestResolveModes:
    @pytest.mark.parametrize(
        ("requested", "supported", "expected"),
        [
            ("", ("SPX", "DPX", "QPX", "CPX"), ("SPX", "DPX", "QPX", "CPX")),
            ("CPX,SPX", ("SPX", "DPX", "QPX", "CPX"), ("CPX", "SPX")),
            ("spx dpx", ("SPX", "DPX"), ("SPX", "DPX")),
            ("SPX,SPX", ("SPX",), ("SPX",)),
            # No profile table means "unknown", so the request stands and the set judges it.
            ("CPX", (), ("CPX",)),
        ],
        ids=[
            "defaults_to_what_the_card_reports",
            "an_explicit_list_keeps_its_order",
            "whitespace_and_commas_both_separate",
            "duplicates_collapse",
            "an_unqueryable_card_is_not_second_guessed",
        ],
    )
    def test_resolves_the_requested_modes(self, requested, supported, expected):
        assert pms.resolve_modes(requested, supported) == expected

    @pytest.mark.parametrize(
        ("requested", "supported", "match"),
        [
            ("SPXX", ("SPX",), "unknown compute-partition mode"),
            ("CPX", ("SPX", "DPX"), "does not report support for CPX"),
            ("", (), "--modes"),
        ],
        ids=["a_misspelled_mode", "a_mode_the_card_disclaims", "no_request_and_no_profiles_names_the_flag"],
    )
    def test_an_unusable_request_is_refused(self, requested, supported, match):
        with pytest.raises(pms.SweepError, match=match):
            pms.resolve_modes(requested, supported)


# --------------------------------------------------------------- reporting


class TestRender:
    def test_a_skipped_mode_is_shown_with_its_reason(self):
        results = [
            pms.ModeResult(mode="SPX", layout=pms.layout_for("SPX", cu_per_partition=256), runs=[_run(0)]),
            pms.ModeResult(mode="CPX", skipped="2 x 20.7 GiB will not fit a 36.0 GiB partition"),
        ]
        text = "\n".join(pms.render(results, entry_mode="SPX"))
        assert "will not fit" in text
        assert "CPX" in text

    def test_the_winner_is_named(self):
        results = [
            pms.ModeResult(
                mode="SPX", layout=pms.layout_for("SPX", cu_per_partition=256), runs=[_run(0, throughput=100.0)]
            ),
            pms.ModeResult(
                mode="DPX",
                layout=pms.layout_for("DPX", cu_per_partition=128),
                runs=[_run(0, throughput=90.0), _run(1, throughput=90.0)],
            ),
        ]
        text = "\n".join(pms.render(results, entry_mode="SPX"))
        assert "Fastest measured mode: DPX" in text
        assert "1.80x" in text

    def test_nothing_measured_says_so_rather_than_naming_a_winner(self):
        results = [pms.ModeResult(mode="CPX", error="setting CPX failed")]
        text = "\n".join(pms.render(results, entry_mode="SPX"))
        assert "No mode produced a measurement" in text


class TestSummaryJson:
    def test_records_the_shape_and_the_per_partition_devices(self):
        result = pms.ModeResult(
            mode="DPX",
            layout=pms.layout_for("DPX", cu_per_partition=128, gib_per_partition=144.0),
            runs=[_run(0), _run(1)],
        )
        payload = pms.summary_json([result], entry_mode="SPX", gpu_id=0)
        assert payload["entry_mode"] == "SPX"
        mode = payload["modes"][0]
        assert mode["partitions"] == 2
        assert mode["cu_per_partition"] == 128
        assert [r["hsa_device"] for r in mode["partition_runs"]] == [7, 8]

    def test_a_skipped_mode_records_why_rather_than_a_null_row(self):
        payload = pms.summary_json([pms.ModeResult(mode="CPX", skipped="will not fit")], entry_mode="SPX", gpu_id=0)
        assert payload["modes"][0]["skipped"] == "will not fit"
        assert payload["modes"][0]["measured"] is False


def _suite_config(**changes):
    config = replace(
        _contract_config(),
        server=replace(_contract_config().server, gpus=(0,), env_inherit=("HF_HOME",)),
        profile=ProfileConfig(enabled=False),
    )
    return replace(config, **changes)


def _write_config(path: Path, config) -> Path:
    path.write_text(yaml.safe_dump(config.to_document(), sort_keys=False), encoding="utf-8")
    return path


class TestSuiteCommand:
    def test_each_partition_runs_one_round_into_its_run_dir(self):
        cmd = pms.suite_command(python_exe="/usr/bin/python3")
        assert cmd[:4] == ["/usr/bin/python3", "-m", "inference_suite", "run"]
        assert cmd[cmd.index("--config") + 1] == "{output_dir}/suite_config.yaml"
        assert cmd[cmd.index("--run-dir") + 1] == "{run_dir}"

    def test_the_run_dir_is_the_round_under_the_partition_output(self):
        layout = pms.layout_for("SPX", cu_per_partition=256)
        cmd = pms.build_partition_command(
            pms.suite_command(), device=0, output_dir=Path("/o/p0"), layout=layout, partition_index=0
        )
        assert cmd[-1] == "/o/p0/round"
        assert "/o/p0/suite_config.yaml" in cmd


class TestReadSuiteConfig:
    def test_a_sweepable_config_is_read(self, tmp_path):
        config = _suite_config()
        assert pms.read_suite_config(_write_config(tmp_path / "c.yaml", config)) == config

    def test_an_unreadable_config_is_refused(self, tmp_path):
        with pytest.raises(pms.SweepError, match="cannot read the suite config"):
            pms.read_suite_config(tmp_path / "missing.yaml")

    def test_a_config_off_its_contract_is_refused(self, tmp_path):
        (tmp_path / "c.yaml").write_text("schema: nope\n", encoding="utf-8")
        with pytest.raises(pms.SweepError, match="cannot read the suite config"):
            pms.read_suite_config(tmp_path / "c.yaml")

    def test_more_than_one_gpu_is_refused(self, tmp_path):
        config = _suite_config()
        config = replace(config, server=replace(config.server, gpus=(0, 1)))
        with pytest.raises(pms.SweepError, match="a partition is one device"):
            pms.read_suite_config(_write_config(tmp_path / "c.yaml", config))

    def test_a_server_that_outlives_its_round_is_refused(self, tmp_path):
        config = _suite_config(lifecycle=Lifecycle(mode=LifecycleMode.BOOT, pid_dir="/s/pid"))
        with pytest.raises(pms.SweepError, match="lifecycle boot"):
            pms.read_suite_config(_write_config(tmp_path / "c.yaml", config))

    def test_a_profiled_round_is_refused(self, tmp_path):
        config = _suite_config(profile=ProfileConfig(enabled=True, agentx_open_after_sec=0, agentx_duration_sec=30))
        with pytest.raises(pms.SweepError, match="profiles its round"):
            pms.read_suite_config(_write_config(tmp_path / "c.yaml", config))

    @pytest.mark.parametrize("mask", ["ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"])
    def test_an_inherited_gpu_mask_is_refused(self, tmp_path, mask):
        config = _suite_config()
        config = replace(config, server=replace(config.server, env_inherit=("HF_HOME", mask)))
        with pytest.raises(pms.SweepError, match=mask):
            pms.read_suite_config(_write_config(tmp_path / "c.yaml", config))

    def test_main_refuses_before_inspecting_the_card(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(pms, "_inspect_card", lambda args: pytest.fail("the card was inspected"))
        assert pms.main(["--suite-config", str(tmp_path / "missing.yaml")]) == 2
        assert "cannot read the suite config" in capsys.readouterr().err

    def test_an_occupied_output_dir_is_refused_before_inspecting_the_card(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(pms, "_inspect_card", lambda args: pytest.fail("the card was inspected"))
        (tmp_path / "spx" / "partition0" / "round").mkdir(parents=True)
        argv = ["--benchmark-command", "true", "--output-dir", str(tmp_path)]
        assert pms.main(argv) == 2
        assert "is not empty" in capsys.readouterr().err

    def test_neither_source_is_refused(self, capsys):
        assert pms.main([]) == 2
        assert "--suite-config" in capsys.readouterr().err


class TestPartitionConfig:
    def test_each_partition_gets_its_device_port_and_run_dir_without_telemetry(self):
        run = pms.PartitionRun(partition_index=3, hsa_device=10, output_dir=Path("/o/cpx/partition3"))
        config = pms.partition_config(_suite_config(), run)
        assert config.server.gpus == (10,)
        assert config.server.port == _suite_config().server.port + 3
        assert config.paths.run_dir == "/o/cpx/partition3/round"
        assert config.telemetry.gpu.enabled is False
        assert config.workload == _suite_config().workload


_ROUND_WRITER = """
import json, pathlib, sys
run_dir, output_dir, document = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
assert (output_dir / "suite_config.yaml").is_file()
run_dir.mkdir()
(run_dir / "report.json").write_text(document)
"""


def _report_document(**overrides) -> str:
    return json.dumps(_report(**{"profile": None, "eval": None, **overrides}).to_document())


def _workload(tmp_path, document: str):
    return pms.BenchmarkWorkload(
        template=[sys.executable, "-c", _ROUND_WRITER, "{run_dir}", "{output_dir}", document],
        output_root=tmp_path,
        streams_per_partition=1,
        timeout_s=60.0,
        suite_config=_suite_config(),
    )


class TestRunModeReadsRounds:
    def test_every_partition_is_measured_from_its_round_report(self, tmp_path):
        layout = pms.layout_for("DPX", cu_per_partition=128)
        runs = pms.run_mode(layout, [7, 8], workload=_workload(tmp_path, _report_document()))
        assert [run.error for run in runs] == ["", ""]
        assert all(run.ok for run in runs)
        assert pms.ModeResult(mode="DPX", runs=runs).total() == pytest.approx(2 * 1234.5)
        written = yaml.safe_load((tmp_path / "dpx" / "partition1" / "suite_config.yaml").read_text())
        assert written["server"]["gpus"] == [8]

    def test_a_round_that_is_not_a_valid_measurement_is_an_error(self, tmp_path):
        layout = pms.layout_for("SPX", cu_per_partition=256)
        document = _report_document(fixed=FixedMetrics.of({"output_throughput": 0.0, "completed_requests": 0}))
        (run,) = pms.run_mode(layout, [0], workload=_workload(tmp_path, document))
        assert not run.ok
        assert "not a valid measurement" in run.error

    def test_a_report_off_its_contract_is_an_error_not_a_crash(self, tmp_path):
        layout = pms.layout_for("SPX", cu_per_partition=256)
        (run,) = pms.run_mode(layout, [0], workload=_workload(tmp_path, "{}"))
        assert not run.ok
        assert "unreadable round" in run.error

    def test_a_run_dir_without_a_report_is_unmeasured(self, tmp_path):
        assert pms.read_measurement(tmp_path) == {}


class TestBusyDetection:
    @pytest.mark.parametrize(
        "detail",
        ["AMDSMI_STATUS_BUSY", "Device busy, try again", "resident process present"],
    )
    def test_a_transient_refusal_is_retried(self, detail):
        assert pms._is_busy(detail) is True

    @pytest.mark.parametrize("detail", ["permission denied", "unknown partition mode", ""])
    def test_a_permanent_failure_fails_fast(self, detail):
        """Retrying these for two minutes turns a clear error into a hang."""
        assert pms._is_busy(detail) is False


class TestSudoPrefix:
    def test_privilege_is_opt_in(self):
        assert pms._sudo_prefix(False) == []

    def test_the_prefix_never_prompts(self):
        """An unattended sweep that stops at a password prompt hangs silently."""
        assert pms._sudo_prefix(True) == ["sudo", "-n"]


# ------------------------------------------------------------ control flow


IDLE = "No running processes detected"


class FakeNode:
    """One MI355X-shaped card on PCI bus 0x09, plus an untouched neighbour."""

    def __init__(self, tmp_path):
        self.mode = "SPX"
        self.sets: list[str] = []
        self.processes: object = [{"gpu": 0, "process_list": IDLE}, {"gpu": 1, "process_list": IDLE}]
        self.output_dir = tmp_path / "out"
        #: Raised by the next set of this mode, once. Simulates a mid-sweep fault.
        self.fail_set_on: dict[str, BaseException] = {}
        #: Raised instead of enumerating agents for this mode.
        self.fail_agents_on: dict[str, BaseException] = {}

    def summary(self) -> dict:
        return json.loads((self.output_dir / "sweep_summary.json").read_text())


@pytest.fixture
def node(monkeypatch, tmp_path):
    fake = FakeNode(tmp_path)

    def _amd_smi_json(args, timeout_s=None, *, sudo=False):
        if args[0] == "list":
            return [{"gpu": 0, "bdf": "0000:09:00.0"}, {"gpu": 1, "bdf": "0000:0a:00.0"}]
        if args[0] == "partition":
            return []  # no profile table, so the mode list is taken as given
        if args[0] == "process":
            return fake.processes
        raise AssertionError(f"unexpected amd-smi call: {args}")

    def _set_mode(gpu_id, mode, *, sudo=False):
        boom = fake.fail_set_on.pop(mode, None)
        if boom is not None:
            raise boom
        fake.sets.append(mode)
        fake.mode = mode
        return mode

    def _read_hsa_agents():
        boom = fake.fail_agents_on.pop(fake.mode, None)
        if boom is not None:
            raise boom
        partitions = pms.MODE_PARTITION_COUNTS[fake.mode]
        cu = 256 // partitions
        return tuple(pms.HsaAgent(index=i, cu=cu, bus=0x09, device=0, function=i) for i in range(partitions))

    def _run_mode(layout, devices, **kwargs):
        return [
            pms.PartitionRun(i, d, tmp_path, returncode=0, measurement={"output_throughput": 100.0})
            for i, d in enumerate(devices)
        ]

    monkeypatch.setattr(pms, "_amd_smi_json", _amd_smi_json)
    monkeypatch.setattr(pms, "read_mode", lambda gpu_id: fake.mode)
    monkeypatch.setattr(pms, "set_mode", _set_mode)
    monkeypatch.setattr(pms, "read_hsa_agents", _read_hsa_agents)
    monkeypatch.setattr(pms, "read_device_gib", lambda gpu_id: 288.0)
    monkeypatch.setattr(pms, "run_mode", _run_mode)
    # main() installs handlers and never removes them; leaving pytest's own SIGINT replaced for the rest of the
    # session is not this test's business.
    monkeypatch.setattr(pms.signal, "signal", lambda *a, **k: None)
    return fake


def _sweep(node, *extra, modes="SPX,DPX", gpu=0):
    return pms.main(
        [
            "--benchmark-command",
            "bench --gpu {device}",
            "--modes",
            modes,
            "--gpu",
            str(gpu),
            "--output-dir",
            str(node.output_dir),
            *extra,
        ]
    )


class TestBusyCheckScope:
    """Only the swept card is repartitioned, so only its contexts are at risk."""

    def test_a_busy_neighbour_does_not_block_an_idle_target(self, node):
        """The set never touches card 1, so card 1's tenant is not this sweep's business."""
        node.processes = [
            {"gpu": 0, "process_list": IDLE},
            {"gpu": 1, "process_list": [{"process_info": {"name": "vllm"}}]},
        ]
        assert _sweep(node, gpu=0) == 0
        assert node.sets  # the sweep actually ran

    def test_a_process_on_the_target_card_still_refuses(self, node, capsys):
        node.processes = [{"gpu": 0, "process_list": [{"process_info": {"name": "vllm"}}]}]
        assert _sweep(node, gpu=0) == 2
        assert node.sets == []
        assert "1 process(es) still hold a context on GPU 0" in capsys.readouterr().err

    def test_a_target_missing_from_the_listing_is_refused_not_assumed_idle(self, node):
        """An absent row is "unknown", and unknown does not license an eviction."""
        node.processes = [{"gpu": 1, "process_list": IDLE}]
        assert _sweep(node, gpu=0) == 2
        assert node.sets == []

    def test_allow_busy_proceeds_on_the_target_card(self, node):
        node.processes = [{"gpu": 0, "process_list": [{"process_info": {"name": "vllm"}}]}]
        assert _sweep(node, "--allow-busy", gpu=0) == 0

    def test_an_unreadable_payload_refuses_by_default(self, node):
        node.processes = {"process": [{"gpu": 0, "process_list": []}]}
        assert _sweep(node, gpu=0) == 2
        assert node.sets == []

    def test_allow_busy_is_the_way_past_an_unreadable_payload(self, node):
        """The check cannot change what happens next, so it is not consulted."""
        node.processes = {"process": [{"gpu": 0, "process_list": []}]}
        assert _sweep(node, "--allow-busy", gpu=0) == 0

    def test_a_dry_run_does_not_consult_it_at_all(self, node):
        """--dry-run sets nothing, so nothing it might evict is at stake."""
        node.processes = {"unparseable": True}
        assert _sweep(node, "--dry-run", gpu=0) == 0
        assert node.sets == []


class TestExitCodeContract:
    def test_a_clean_sweep_reports_and_restores(self, node):
        assert _sweep(node) == 0
        assert node.mode == "SPX"
        assert node.summary()["entry_mode"] == "SPX"

    def test_an_expected_failure_moves_on_to_the_next_mode(self, node):
        node.fail_agents_on["DPX"] = pms.SweepError("rocminfo timed out")
        assert _sweep(node) == 0
        assert node.summary()["modes"][0]["mode"] == "SPX"

    def test_an_unexpected_error_still_renders_and_writes_the_summary(self, node, capsys):
        """The finding: anything not a SweepError escaped main() past the report."""
        node.fail_agents_on["DPX"] = KeyError("compute_partition")
        assert _sweep(node) == 4
        assert node.summary()["modes"][0]["mode"] == "SPX"
        assert "KeyError" in capsys.readouterr().err

    def test_an_unexpected_error_does_not_lose_the_modes_already_measured(self, node, capsys):
        """SPX measured before DPX broke; escaping main() threw that away."""
        node.fail_agents_on["DPX"] = KeyError("compute_partition")
        _sweep(node)
        out = capsys.readouterr().out
        assert "Fastest measured mode: SPX" in out
        assert node.summary()["modes"][0]["aggregate_throughput"] == pytest.approx(100.0)

    def test_an_unexpected_error_still_restores_the_card(self, node):
        node.fail_agents_on["DPX"] = KeyError("compute_partition")
        _sweep(node)
        assert node.mode == "SPX"

    def test_an_unexpected_error_stops_the_sweep_rather_than_setting_more_modes(self, node):
        """An assumption this script does not understand is broken; stop mutating."""
        node.fail_agents_on["DPX"] = KeyError("compute_partition")
        _sweep(node, modes="SPX,DPX,QPX")
        assert "QPX" not in node.sets

    def test_a_failed_restore_after_a_clean_sweep_exits_3(self, node):
        # Entry mode is SPX and only DPX is swept, so the one set of SPX is the restore itself.
        node.fail_set_on["SPX"] = pms.SweepError("permission denied")
        assert _sweep(node, modes="DPX") == 3

    def test_a_failed_restore_outranks_an_unexpected_error(self, node):
        """A card left in the wrong shape mislabels whatever runs next, so it wins."""
        node.fail_agents_on["QPX"] = KeyError("compute_partition")
        node.fail_set_on["SPX"] = pms.SweepError("permission denied")
        assert _sweep(node, modes="DPX,QPX") == 3

    def test_an_unexpected_error_in_the_restore_is_still_a_restore_failure(self, node):
        """Not a SweepError, so it used to propagate out of the finally and exit 1."""
        node.fail_set_on["SPX"] = RuntimeError("amd-smi vanished")
        assert _sweep(node, modes="DPX") == 3

    def test_the_reported_reproduction_a_key_error_from_set_mode(self, node):
        """As reviewed: KeyError out of set_mode escaped main() and exited 1."""
        node.fail_set_on["DPX"] = KeyError("compute_partition")
        assert _sweep(node) == 4
        assert node.mode == "SPX"
        assert node.summary()["modes"][0]["measured"] is True

    def test_an_unwritable_report_does_not_cost_the_restore_failure_its_code(self, node, monkeypatch):
        """The exit code is the one thing a caller cannot reconstruct itself."""
        node.fail_set_on["SPX"] = pms.SweepError("permission denied")
        monkeypatch.setattr(pms, "render", lambda results, *, entry_mode: (_ for _ in ()).throw(OSError("no space")))
        assert _sweep(node, modes="DPX") == 3

    def test_an_unwritable_report_is_not_reported_as_a_clean_sweep(self, node, monkeypatch):
        monkeypatch.setattr(pms, "render", lambda results, *, entry_mode: (_ for _ in ()).throw(OSError("no space")))
        assert _sweep(node) == 4

    def test_a_sweep_that_measures_nothing_exits_1(self, node, monkeypatch):
        monkeypatch.setattr(pms, "run_mode", lambda layout, devices, **kw: [])
        assert _sweep(node) == 1

    def test_an_unexpected_error_before_anything_is_set_does_not_report_a_refusal(self, node, monkeypatch):
        """Exit 2 means this script decided to refuse; a bug is not a decision."""
        monkeypatch.setattr(pms, "read_device_gib", lambda gpu_id: (_ for _ in ()).throw(KeyError("vram")))
        assert _sweep(node) == 4
        assert node.sets == []


# ------------------------------------------------------------ the import path


class TestImportPath:
    def test_it_puts_on_the_path_the_folders_the_checkout_keeps_its_packages_in(self):
        """The script can import nothing of the app before its path is set, so it asks the module beside it for
        the folders. For the script's own checkout that module names the folders ``hyperloom_common.checkout``,
        which holds the rule, names."""
        assert sorted(package_folders.package_folders(pms._REPO_ROOT)) == sorted(package_roots(pms._REPO_ROOT))

    def test_it_starts_with_no_import_path_given(self, tmp_path):
        """Started from another folder with no ``PYTHONPATH``, as an operator starts it. Where the packages are
        installed this holds without the script's own path; in a checkout that is not installed it is the test."""
        env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
        done = subprocess.run(
            [sys.executable, str(_SCRIPT), "--help"], cwd=tmp_path, env=env, capture_output=True, text=True, check=False
        )
        assert done.returncode == 0, done.stderr
