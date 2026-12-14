# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom optimize`` and the machine's settings: seven flags of Hyperloom 1.x that declare what the machine is
at, checked before anything of a session is made and again at a resume, and recorded under 1.x's names.

The cards, the node and the partition shape are stood in for (``machine_settings``); with no stand-in nothing
answers, as on a host with no ``amd-smi``.
"""

from __future__ import annotations

import json

import pytest

from frontdoor_run import argv as _argv
from frontdoor_run import session_of
from hyperloom.frontdoor import Refused, deliver, flags, machine, optimize
from hyperloom.power.gpu_partition import PartitionLayout

DECLARED = ("--compute-partition-mode", "spx", "--gpu-power-cap-w", "1400", "--gpu-perf-level", "AUTO",
            "--gpu-sclk-max-mhz", "2400", "--node-power-management", "Disabled")  # fmt: skip


def _manifest(session_dir) -> dict:
    return json.loads((session_dir / "manifest.json").read_text())


# -- the flags ---------------------------------------------------------------------------------------------------------


def test_the_seven_flags_parse_as_in_1x_and_declare_nothing_when_left_out(served):
    settings = flags.parse(_argv(served, *DECLARED, "--node-power-limit-w", "8000", "--allow-shared-npm-node"))
    mode, power = machine.declared(settings)
    assert mode == "SPX"
    assert (power.power_cap_w, power.perf_level, power.sclk_max_mhz) == (1400.0, "auto", 2400)
    assert (power.npm, power.node_power_limit_w, settings.allow_shared_npm_node) == ("disabled", 8000.0, True)
    plain = flags.parse(_argv(served))
    assert machine.declared(plain) == ("", type(power)()) and plain.allow_shared_npm_node is False


@pytest.mark.parametrize(
    "words",
    [
        ("--compute-partition-mode", "TPX"), ("--gpu-power-cap-w", "1000W"), ("--gpu-power-cap-w", "0"),
        ("--gpu-power-cap-w", "nan"), ("--gpu-perf-level", "fast"), ("--gpu-sclk-max-mhz", "1500.5"),
        ("--gpu-sclk-max-mhz", "0"), ("--node-power-management", "on"), ("--node-power-limit-w", "-5"),
    ],
)  # fmt: skip
def test_a_value_a_flag_cannot_take_is_the_parser_s_error(served, words):
    with pytest.raises(SystemExit) as stopped:
        flags.parse(_argv(served, *words))
    assert stopped.value.code == 2


@pytest.mark.parametrize(
    ("words", "why"),
    [
        (("--streams-per-partition", "2"), "2.0 places no work on a card's partitions"),
        (("--max-power-w", "4000"), "2.0 holds a campaign to no power budget yet"),
        (("--max-per-gpu-power-w", "0", "700"), "2.0 holds a campaign to no power budget yet"),
        (("--max-latency-ms", "50"), "a latency budget is for a scriptable framework"),
        (("--apply-gpu-power-settings",), "2.0 sets nothing on a card"),
    ],
)
def test_the_five_that_are_no_checks_stay_refused_each_with_its_own_reason(served, words, why):
    with pytest.raises(Refused) as refused:
        flags.parse(_argv(served, *words))
    reasons = {flag: reason for reason, group in flags.REFUSED for flag, _ in group}
    assert refused.value.lines == [f"{words[0]} is refused: {reasons[words[0]]}"]
    assert why in refused.value.lines[0]


# -- a new run ---------------------------------------------------------------------------------------------------------


def test_a_run_records_what_it_read_of_the_machine_with_no_flag_given(
    tmp_path, served, environ, machine_settings, capfd
):
    assert optimize.main(_argv(served)) == 0
    session_dir = session_of(tmp_path)
    manifest = _manifest(session_dir)
    assert manifest["compute_partition"] == {
        "mode": "SPX", "partitions": 1, "cu_per_partition": 256, "gib_per_partition": 192.0, "fanout_expected": False,
    }  # fmt: skip
    power = manifest["gpu_power_settings"]
    assert power["declared"] == {} and sorted(power["observed"]) == ["0", "1"]
    assert power["node"] == {"npm": "disabled", "node_power_limit_w": 0.0}
    out = capfd.readouterr().out
    assert "[hyperloom] compute partitioning: SPX (1 x 256 CU, 192 GiB)" in out
    assert "[hyperloom] power settings read: 2 card(s); node power management disabled" in out
    # The reports carry them under the names Hyperloom 1.x keeps them by.
    breakdown = json.loads((session_dir / "session_breakdown.json").read_text())
    assert breakdown["metadata"]["task_config"]["compute_partition"] == manifest["compute_partition"]
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert final["compute_partition"] == manifest["compute_partition"]
    assert final["platform"]["gpu"]["compute_partition"] == {"mode": "SPX", "partitions": 1, "cu_per_partition": 256}
    assert final["platform"]["gpu"]["power_settings"] == power
    assert "## Compute partitioning" not in (session_dir / "reports" / "final.md").read_text()  # the card is whole


def test_on_a_host_with_no_amd_smi_nothing_is_read_and_nothing_is_refused(tmp_path, served, environ):
    assert optimize.main(_argv(served)) == 0
    session_dir = session_of(tmp_path)
    manifest = _manifest(session_dir)
    assert (manifest["compute_partition"], manifest["gpu_power_settings"]) == ({}, {})
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert final["compute_partition"] == {} and "platform" not in final


def test_declared_values_the_machine_is_at_start_the_run_and_are_kept(tmp_path, served, environ, machine_settings):
    assert optimize.main(_argv(served, *DECLARED)) == 0
    manifest = _manifest(session_of(tmp_path))
    assert manifest["gpu_power_settings"]["declared"] == {
        "power_cap_w": 1400.0, "perf_level": "auto", "sclk_max_mhz": 2400, "npm": "disabled",
    }  # fmt: skip
    assert manifest["compute_partition"]["mode"] == "SPX"


def test_a_machine_that_is_not_at_what_was_declared_refuses_before_anything_is_made(
    tmp_path, served, environ, machine_settings, capfd
):
    machine_settings.layout = PartitionLayout(mode="DPX", partitions=2, cu_per_partition=128, gib_per_partition=96.0)
    code = optimize.main(_argv(served, "--compute-partition-mode", "SPX", "--gpu-power-cap-w", "1000",
                               "--gpu-perf-level", "determinism", "--node-power-management", "enabled"))  # fmt: skip
    assert code == 2
    lines = [line for line in capfd.readouterr().err.splitlines() if line.startswith("hyperloom optimize: ")]
    assert len(lines) == 6  # the mode, a cap and a level for each of two cards, the node: one line each
    assert lines[0].startswith("hyperloom optimize: GPU 0 is in DPX, not the declared SPX.")
    assert "GPU 0 power cap is 1400.0 W, declared 1000 W" in lines[1]
    assert "GPU 1 perf level is 'auto', declared 'determinism'" in lines[4]
    assert lines[5].endswith("node power management is 'disabled', declared 'enabled'")
    # Nothing of a session is left: no directory, and the served tree is no repository.
    assert not (tmp_path / "workspace" / "my-model").exists() and not (served / ".git").exists()


def test_a_declaration_on_a_host_that_cannot_be_read_refuses(tmp_path, served, environ, capfd):
    assert optimize.main(_argv(served, "--gpu-power-cap-w", "1000")) == 2
    assert "the declared GPU power settings cannot be checked: amd-smi is not on PATH" in capfd.readouterr().err
    assert not (tmp_path / "workspace" / "my-model").exists()


def test_a_split_card_is_recorded_and_the_report_says_so(tmp_path, served, environ, machine_settings, capfd):
    machine_settings.layout = PartitionLayout(mode="QPX", partitions=4, cu_per_partition=64, gib_per_partition=48.0)
    assert optimize.main(_argv(served, "--compute-partition-mode", "qpx")) == 0
    session_dir = session_of(tmp_path)
    assert _manifest(session_dir)["compute_partition"]["partitions"] == 4
    assert "nothing in this session places work on single partitions" in capfd.readouterr().out
    report = (session_dir / "reports" / "final.md").read_text()
    assert "## Compute partitioning" in report and "The card was split into 4 partitions (`QPX`)" in report
    assert "- compute units a partition: 64" in report and "- memory a partition: 48 GiB" in report


def test_part_of_a_node_whose_power_management_is_on_needs_the_permission(
    tmp_path, served, environ, machine_settings, monkeypatch, capfd
):
    machine_settings.node = {"npm": "enabled", "node_power_limit_w": 8000.0}
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    assert optimize.main(_argv(served)) == 2  # with no flag at all: the node is shared
    assert "node power management is enabled and GPU(s) 1 are outside this session" in capfd.readouterr().err
    assert optimize.main(_argv(served, "--allow-shared-npm-node")) == 0
    power = _manifest(session_of(tmp_path))["gpu_power_settings"]
    assert power["shared_npm_node"] == [1] and sorted(power["observed"]) == ["0"]


# -- a resume ----------------------------------------------------------------------------------------------------------


def test_a_resume_holds_the_machine_to_what_the_session_declared(tmp_path, served, environ, machine_settings, capfd):
    assert optimize.main(_argv(served, "--gpu-power-cap-w", "1400", "--node-power-management", "disabled")) == 0
    session_dir = session_of(tmp_path)
    assert optimize.main(["--resume-from", str(session_dir)]) == 0  # the machine as it was: the resume runs
    assert _manifest(session_dir)["gpu_power_settings"]["declared"] == {"power_cap_w": 1400.0, "npm": "disabled"}
    capfd.readouterr()

    machine_settings.cards[1]["power_cap_w"] = 1000.0  # a card's cap was changed between the two jobs
    machine_settings.node = {"npm": "enabled", "node_power_limit_w": 8000.0}
    starts = len(_manifest(session_dir)["starts"])
    assert optimize.main(["--resume-from", str(session_dir)]) == 2
    err = capfd.readouterr().err
    assert "GPU 1 power cap is 1000.0 W, declared 1400 W" in err
    assert "node power management is 'enabled', declared 'disabled'" in err
    assert len(_manifest(session_dir)["starts"]) == starts  # the refused resume left the session as it was


def test_a_resume_holds_the_card_to_the_mode_the_session_was_measured_in(
    tmp_path, served, environ, machine_settings, capfd
):
    assert optimize.main(_argv(served)) == 0  # no mode declared: SPX was read, and recorded
    session_dir = session_of(tmp_path)
    machine_settings.layout = PartitionLayout(mode="DPX", partitions=2, cu_per_partition=128, gib_per_partition=96.0)
    assert optimize.main(["--resume-from", str(session_dir)]) == 2
    assert "GPU 0 is in DPX, not the declared SPX" in capfd.readouterr().err
    # A flag the resume gives takes the place of the session's, as in Hyperloom 1.x: the session goes on in DPX.
    assert optimize.main(["--resume-from", str(session_dir), "--compute-partition-mode", "DPX"]) == 0
    assert _manifest(session_dir)["compute_partition"]["mode"] == "DPX"


def test_the_permission_to_share_a_node_is_not_kept_by_the_session(
    tmp_path, served, environ, machine_settings, monkeypatch, capfd
):
    machine_settings.node = {"npm": "enabled", "node_power_limit_w": 8000.0}
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    assert optimize.main(_argv(served, "--allow-shared-npm-node")) == 0
    session_dir = session_of(tmp_path)
    assert optimize.main(["--resume-from", str(session_dir)]) == 2
    assert "pass --allow-shared-npm-node (at every start and resume)" in capfd.readouterr().err
    assert optimize.main(["--resume-from", str(session_dir), "--allow-shared-npm-node"]) == 0


def test_a_session_made_before_the_checks_resumes_and_gains_its_record(tmp_path, served, environ, machine_settings):
    assert optimize.main(_argv(served)) == 0
    session_dir = session_of(tmp_path)
    manifest = _manifest(session_dir)
    for key in (machine.COMPUTE_PARTITION, machine.GPU_POWER_SETTINGS):
        del manifest[key]  # as a session of an earlier Hyperloom 2.0 holds it
    (session_dir / "manifest.json").write_text(json.dumps(manifest))
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    assert _manifest(session_dir)["compute_partition"]["mode"] == "SPX"
    assert deliver.machine_record(deliver.Records(session_dir))["platform"]["gpu"]["power_settings"]["declared"] == {}
