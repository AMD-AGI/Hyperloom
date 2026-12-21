# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The VRAM reading takes gpu_ids in either form a config writes."""

from __future__ import annotations

import json
import logging
import subprocess

from arbor.execute import watch

GB = 1024 ** 3
SMI = "\n".join(
    line for gpu, used in ((0, 200), (1, 0), (2, 150), (3, 5))
    for line in (f"GPU[{gpu}]\t\t: VRAM Total Memory (B): {288 * GB}",
                 f"GPU[{gpu}]\t\t: VRAM Total Used Memory (B): {used * GB}"))


def test_a_string_a_list_and_none_read_the_same_cards(monkeypatch):
    """A string reached `int in str` and raised, so S4's server stop crashed the iteration after its gate."""
    monkeypatch.setattr(watch.subprocess, "run",
                        lambda argv, **k: subprocess.CompletedProcess(argv, 0, SMI, ""))
    assert watch.gpu_vram_used("0,2") == watch.gpu_vram_used([0, 2]) == {0: 200, 2: 150}
    assert watch.gpu_vram_used("0, 1, 2, 3") == {0: 200, 1: 0, 2: 150, 3: 5}
    assert watch.gpu_vram_used(None) == watch.gpu_vram_used("") == {0: 200, 1: 0, 2: 150, 3: 5}


def test_a_lease_s_ids_are_mapped_through_the_host_s_masks_to_the_node_s_cards():
    """Hyperloom's second lease on a node: ROCR_VISIBLE_DEVICES=2,3, HIP_VISIBLE_DEVICES=0,1 and ids 0,1 are cards 2
    and 3. Read as cards 0 and 1, they were the first lease's, busy with its bench, and two candidates were booked NOT
    MEASURED."""
    hyperloom = {"ROCR_VISIBLE_DEVICES": "2,3", "HIP_VISIBLE_DEVICES": "0,1"}
    assert watch.physical_gpu_ids("0,1", hyperloom) == watch.physical_gpu_ids([0, 1], hyperloom) == [2, 3]
    assert watch.physical_gpu_ids([1], hyperloom) == [3]
    assert watch.physical_gpu_ids([2, 3], hyperloom) == [2, 3], "the cards' own numbers stay as they are"
    assert watch.physical_gpu_ids([0, 1], {"ROCR_VISIBLE_DEVICES": "4,5,6,7"}) == [4, 5]
    assert watch.physical_gpu_ids([0], {"ROCR_VISIBLE_DEVICES": "4,5,6,7", "HIP_VISIBLE_DEVICES": "2,3"}) == [6]
    assert watch.physical_gpu_ids([1], {"CUDA_VISIBLE_DEVICES": "5,6"}) == [6]
    assert watch.physical_gpu_ids([0, 1], {}) == [0, 1], "no masks: the ids are the cards'"
    assert watch.physical_gpu_ids(None, hyperloom) is None


def test_ids_the_masks_cannot_map_read_no_card():
    assert watch.physical_gpu_ids([5], {"ROCR_VISIBLE_DEVICES": "2,3"}) is None, "neither a card left nor a device"
    assert watch.physical_gpu_ids([0], {"ROCR_VISIBLE_DEVICES": "GPU-4f1a2b3c"}) is None, "a UUID maps to no number"


def test_a_node_without_rocm_smi_gives_no_reading_and_the_stop_goes_on(monkeypatch, capsys):
    """A host side whose shell has no ``rocm-smi`` (a release with ``amd-smi`` alone, a host side in a container of
    its own): the missing tool raised out of the reading and so out of ``preflight.stop_server``, which ended a run
    at the first server it stopped. It is no reading, said once a process."""
    from arbor.execute import preflight

    def no_tool(argv, **kw):
        if argv[0] == "rocm-smi":
            raise FileNotFoundError(2, "No such file or directory", "rocm-smi")
        return subprocess.CompletedProcess(argv, 0, "", "")
    monkeypatch.setattr(watch.subprocess, "run", no_tool)
    monkeypatch.setattr(preflight.subprocess, "run", no_tool)
    monkeypatch.setattr(preflight.time, "sleep", lambda s: None)
    monkeypatch.setattr(watch, "_SAID_MISSING", set())
    assert watch.gpu_vram_used([0, 1]) == {}
    preflight.stop_server("box", gpu_ids=[0, 1], graceful_wait=0, vram_check_timeout=0)
    said = [line for line in capsys.readouterr().out.splitlines() if "rocm-smi" in line]
    assert said == ["[arbor] WARNING: rocm-smi cannot be started on this host (No such file or directory): the "
                    "cards' memory is not read, and a stopped server's memory is not waited for"], \
        "once, however many reads"


def test_a_tool_that_is_there_and_may_not_be_run_is_said_in_the_error_s_own_words(monkeypatch, capsys):
    """A tool on the PATH that this user may not execute reads the same (no reading), and the line does not say
    it is missing: it gives the error's own words."""
    def not_allowed(argv, **kw):
        raise PermissionError(13, "Permission denied", argv[0])
    monkeypatch.setattr(watch.subprocess, "run", not_allowed)
    monkeypatch.setattr(watch, "_SAID_MISSING", set())
    assert watch.gpu_vram_used([0]) == {} and watch.check_http("http://localhost:1/health") is False
    said = capsys.readouterr().out.splitlines()
    assert [line.split(": ", 2)[1] for line in said] == [
        "rocm-smi cannot be started on this host (Permission denied)",
        "curl cannot be started on this host (Permission denied)"]


def test_a_host_without_curl_reads_no_health_and_a_start_says_so(monkeypatch, capsys):
    """The same for ``curl``: a probe that could not be asked is not a server that answered no, and it does not
    raise. A campaign that serves is told at its start, once, that this host has no ``curl`` it can run."""
    def no_tool(argv, **kw):
        raise FileNotFoundError(2, "No such file or directory", argv[0])
    monkeypatch.setattr(watch.subprocess, "run", no_tool)
    monkeypatch.setattr(watch, "_SAID_MISSING", set())
    assert watch.check_http("http://localhost:1/health") is False
    assert watch.check_http("http://localhost:1/health") is False
    said = [line for line in capsys.readouterr().out.splitlines() if "curl" in line]
    assert len(said) == 1
    assert said[0].startswith("[arbor] WARNING: curl cannot be started on this host (No such file or directory): ")

    monkeypatch.setattr(watch.shutil, "which", lambda tool: None)
    (warning,) = watch.start_warnings({"port": 8006})
    assert warning.startswith("`curl` cannot be started on this host (none that can be run is on its PATH): ")
    assert watch.start_warnings({}) == [], "a campaign that serves nothing asks no server's health"
    monkeypatch.setattr(watch.shutil, "which", lambda tool: "/usr/bin/" + tool)
    assert watch.start_warnings({"port": 8006}) == []


# ── the ROCR device order, which is not the card order ──────────────────────────────────────────────────────────────

def _amd_smi_list(rows):
    """A fake ``amd-smi list``: ``rows`` is [(gpu, node_id), ...] in whatever order it prints them.

    No ``bdf``: the order does not read one, and formatting an address from the card number made a row a
    fraction could not be built for, so the fraction's test passed whatever the code did."""
    def run(argv, **_kw):
        class R:
            stdout = json.dumps([{"gpu": g, "node_id": n} for g, n in rows])
        return R()
    return run


#: One eight-card node under SPX, amd-smi 26.2.2: (gpu, node_id) as it listed them. Six of eight differ.
MI355X_SPX = [(0, 9), (1, 11), (2, 10), (3, 8), (4, 13), (5, 15), (6, 14), (7, 12)]


def test_the_card_order_is_the_topology_node_order_and_not_the_card_numbers() -> None:
    order = watch.rocr_card_order(run=_amd_smi_list(MI355X_SPX))
    assert order == [3, 0, 2, 1, 7, 4, 6, 5]
    assert order[0] == 3, "ROCR device 0 is the card amd-smi calls 3 on this node"


def test_a_lease_is_the_cards_the_devices_are_and_not_the_devices() -> None:
    """The campaign's gpu_ids are what the server is given as ROCR_VISIBLE_DEVICES, so they are device numbers."""
    run = _amd_smi_list(MI355X_SPX)
    assert watch.campaign_cards("0", {}, run=run) == [3]
    assert watch.campaign_cards("0,1", {}, run=run) == [3, 0]
    assert watch.campaign_cards([4, 5], {}, run=run) == [7, 4]


def test_a_node_whose_two_orders_agree_is_unchanged() -> None:
    run = _amd_smi_list([(g, g) for g in range(8)])
    assert watch.campaign_cards("0,1", {}, run=run) == [0, 1] == watch.physical_gpu_ids("0,1", {})


def test_an_order_that_cannot_be_read_leaves_every_caller_as_it_was() -> None:
    """No reading is worse than the one before this: the device number, which is what callers used."""
    def no_smi(*_a, **_k):
        raise FileNotFoundError("amd-smi")
    assert watch.rocr_card_order(run=no_smi) is None
    assert watch.campaign_cards("0,1", {}, run=no_smi) == watch.physical_gpu_ids("0,1", {}) == [0, 1]


def test_an_order_that_cannot_be_read_leaves_a_debug_record_with_the_traceback(caplog) -> None:
    """Why the order was not read is on the debug log, with the traceback: no amd-smi, a timeout, another listing."""
    def no_smi(*_a, **_k):
        raise FileNotFoundError("amd-smi")
    with caplog.at_level(logging.DEBUG, logger=watch.__name__):
        assert watch.rocr_card_order(run=no_smi) is None
    records = [r for r in caplog.records if r.name == watch.__name__]
    assert [r.getMessage() for r in records] == ["the cards' order was not read from amd-smi"]
    assert records[0].levelno == logging.DEBUG and issubclass(records[0].exc_info[0], FileNotFoundError)


def test_a_listing_that_names_a_node_twice_is_no_order_at_all() -> None:
    """Two cards on one node, or one card twice, cannot be put in the runtime's order: better None than a guess."""
    assert watch.rocr_card_order(run=_amd_smi_list([(0, 8), (1, 8)])) is None
    assert watch.rocr_card_order(run=_amd_smi_list([(0, 8), (0, 9)])) is None


def test_a_device_the_order_does_not_reach_is_not_a_card() -> None:
    """A lease naming device 9 of an eight-card node is not read as card 9; it is not read."""
    assert watch.campaign_cards("9", {}, run=_amd_smi_list(MI355X_SPX)) is None


def test_the_lease_still_goes_through_the_masks_first() -> None:
    """ROCR_VISIBLE_DEVICES=2,3 with ids 0,1 is devices 2 and 3, which are cards 2 and 1 on this node."""
    run = _amd_smi_list(MI355X_SPX)
    assert watch.campaign_cards("0,1", {"ROCR_VISIBLE_DEVICES": "2,3"}, run=run) == [2, 1]


# ── the three readers take the card, and are held to it ─────────────────────────────────────────────────────────────

def _order(monkeypatch, order):
    """Give every reader a known device order without a GPU."""
    monkeypatch.setattr(watch, "rocr_card_order", lambda **_kw: order)


def test_the_declared_cap_is_held_to_the_card_the_lease_runs_on(monkeypatch) -> None:
    """Put back on the device number, this asks amd-smi about cards 0 and 1 while the server runs on 3 and 0."""
    from arbor.measure import host_platform
    _order(monkeypatch, [3, 0, 2, 1])
    assert host_platform.gpu_ids_of({"gpu_ids": "0,1"}) == {3, 0}


def test_the_power_sampler_is_given_the_card_the_server_runs_on(monkeypatch) -> None:
    """The sampler watching an idle card for seven minutes was this: device 0 sampled, card 3 serving."""
    from arbor.execute import bench
    _order(monkeypatch, [3, 0, 2, 1])
    assert bench._gpu_ids_env({"gpu_ids": "0"}) == "3"
    assert bench._gpu_ids_env({"gpu_ids": [0, 1]}) == "3,0"


def test_the_leases_memory_is_read_from_the_card_not_the_device(monkeypatch) -> None:
    from arbor import component
    from arbor.policy import claude_loop
    _order(monkeypatch, [3, 0, 2, 1])
    monkeypatch.setattr(component, "server_on_host", lambda config: True)
    asked: list = []
    monkeypatch.setattr(watch, "gpu_vram_used", lambda ids: asked.append(list(ids)) or {})
    claude_loop._lease_vram({"gpu_ids": "0,1"}, "0,1")
    assert asked == [[3, 0]]




def test_a_fraction_or_a_bool_names_no_node_and_no_card() -> None:
    """The strictness host_platform._smi applies: 1.5 read as card 1 here would order the cards wrongly."""
    assert watch.rocr_card_order(run=_amd_smi_list([(0, 8), (1.5, 9)])) is None
    assert watch.rocr_card_order(run=_amd_smi_list([(0, 8), (True, 9)])) is None


def test_a_forge_stays_on_the_device_where_an_order_is_read(monkeypatch) -> None:
    """Reading the order must not move a forge: placement is the device's, and a change of it wants its own
    reading on more than one node. Nothing else holds this now that the forge says nothing."""
    from arbor import forge
    _order(monkeypatch, [2, 0, 3, 1])
    assert forge.physical_card(1, {}, gpu_ids=[0, 1]) == 1
    assert forge.physical_card(1, {"ROCR_VISIBLE_DEVICES": "1,2"}, gpu_ids=[0, 1]) == 2
    assert forge.physical_card(0, {"ROCR_VISIBLE_DEVICES": "2,3"}, gpu_ids=[0, 1]) == 2
    # and the branch a forge with no lease takes, which the three above do not reach
    assert forge.physical_card(1, {}, gpu_ids=None) == 1
    assert forge.physical_card(1, {"ROCR_VISIBLE_DEVICES": "2,3"}, gpu_ids=None) == 3


def test_the_order_is_asked_of_amd_smi_once_a_process(monkeypatch) -> None:
    """Two amd-smi calls a start is the budget the cards' probe set; one a process is this reader's."""
    calls: list = []
    def run(argv, **_kw):
        calls.append(argv)
        class R:
            stdout = json.dumps([{"gpu": 0, "node_id": 9}, {"gpu": 1, "node_id": 8}])
        return R()
    monkeypatch.setattr(watch, "_ROCR_ORDER", False)      # as a fresh process has it
    monkeypatch.setattr(watch.subprocess, "run", run)
    assert watch.rocr_card_order() == [1, 0]
    assert watch.rocr_card_order() == [1, 0]
    assert len(calls) == 1, calls
