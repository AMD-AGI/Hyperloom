# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The host platform record: what it reads, what it says, and what it refuses to claim."""

from __future__ import annotations

import json

from pathlib import Path

import pytest

from arbor.measure import host_platform as platform


def _sysfs(
    tmp_path,
    *,
    smt="1",
    governor="performance",
    boost="1",
    sockets=2,
    nodes=2,
    cpu="AMD EPYC 9655 96-Core Processor",
    kernel="5.15.0-70-generic",
):
    """A fake /sys and /proc tree. Any argument set to None leaves that file absent."""
    cpu_root = tmp_path / "sys/devices/system/cpu"
    (cpu_root / "cpu0/cpufreq").mkdir(parents=True)
    if smt is not None:
        (cpu_root / "smt").mkdir(parents=True, exist_ok=True)
        (cpu_root / "smt/active").write_text(smt)
    if governor is not None:
        (cpu_root / "cpu0/cpufreq/scaling_governor").write_text(governor)
    if boost is not None:
        (cpu_root / "cpufreq").mkdir(parents=True, exist_ok=True)
        (cpu_root / "cpufreq/boost").write_text(boost)
    for i in range(sockets * 2):
        topo = cpu_root / f"cpu{i}/topology"
        topo.mkdir(parents=True, exist_ok=True)
        (topo / "physical_package_id").write_text(str(i % sockets))
    for n in range(nodes):
        (tmp_path / f"sys/devices/system/node/node{n}").mkdir(parents=True)
    proc = tmp_path / "proc"
    (proc / "sys/kernel").mkdir(parents=True)
    (proc / "cpuinfo").write_text(f"processor\t: 0\nmodel name\t: {cpu}\n")
    (proc / "sys/kernel/osrelease").write_text(kernel)
    return tmp_path


def test_a_tuned_host_reads_every_field(tmp_path) -> None:
    r = platform.probe(root=_sysfs(tmp_path, sockets=2, nodes=8))
    assert r["status"] == "ok"
    assert r["cpu"] == "AMD EPYC 9655 96-Core Processor"
    assert r["smt"] == "on" and r["governor"] == "performance" and r["boost"] == "on"
    assert r["sockets"] == 2 and r["numa_nodes"] == 8 and r["nps"] == "NPS4"
    assert r["kernel"] == "5.15.0-70-generic"
    assert platform.wants(r) == []


def test_a_de_tuned_host_is_named_field_by_field(tmp_path) -> None:
    """The two settings that quietly cost throughput, and read as a code regression."""
    r = platform.probe(root=_sysfs(tmp_path, governor="powersave", boost="0"))
    said = platform.wants(r)
    assert len(said) == 2
    assert any("governor is 'powersave'" in s for s in said)
    assert any("boost is 'off'" in s for s in said)


def test_a_field_that_could_not_be_read_is_not_a_complaint(tmp_path) -> None:
    """`unknown` is the absence of evidence. Reporting it as a fault trains the reader to ignore
    the line, which costs more than the field was worth."""
    r = platform.probe(root=_sysfs(tmp_path, governor=None, boost=None))
    assert r["governor"] == "unknown" and r["boost"] == "unknown"
    assert platform.wants(r) == []


def test_each_field_degrades_on_its_own(tmp_path) -> None:
    """A kernel without SMT, and a box with no NUMA tree, still report everything else."""
    root = _sysfs(tmp_path, smt=None, nodes=0)
    r = platform.probe(root=root)
    assert r["status"] == "ok"
    assert r["smt"] is None and r["numa_nodes"] is None and r["nps"] is None
    assert r["governor"] == "performance" and r["sockets"] == 2


def _amdgpu(root, *, version="6.16.13", cards=8, clutter=True):
    """The amdgpu module and its bound PCI devices under a fake root. ``version=None`` loads no module."""
    if version is not None:
        (root / "sys/module/amdgpu").mkdir(parents=True, exist_ok=True)
        (root / "sys/module/amdgpu/version").write_text(version + "\n")
    bound = root / "sys/bus/pci/drivers/amdgpu"
    bound.mkdir(parents=True, exist_ok=True)
    for i in range(cards):
        (bound / f"0000:{0x05 + i:02x}:00.0").mkdir()
    if clutter:
        # What the driver directory holds besides its devices. Counting these would inflate the node.
        for name in ("bind", "unbind", "new_id", "remove_id", "uevent", "module"):
            (bound / name).touch()
    return root


def test_the_amdgpu_driver_and_the_host_s_card_count_are_read(tmp_path) -> None:
    r = platform.probe(root=_amdgpu(_sysfs(tmp_path), version="6.16.13", cards=8))
    assert r["amdgpu_driver"] == "6.16.13"
    assert r["amdgpu_host_count"] == 8


def test_the_card_count_is_the_driver_s_devices_and_not_its_own_files(tmp_path) -> None:
    """bind, unbind, new_id and the rest sit beside the devices, and are not cards."""
    r = platform.probe(root=_amdgpu(_sysfs(tmp_path), cards=2, clutter=True))
    assert r["amdgpu_host_count"] == 2


def test_a_host_with_no_amdgpu_loaded_says_so_and_claims_no_cards(tmp_path) -> None:
    """A CPU-only box, or a container without the host's sysfs: every other field still stands."""
    r = platform.probe(root=_sysfs(tmp_path))
    assert r["amdgpu_driver"] == "unknown"
    assert r["amdgpu_host_count"] is None
    assert r["status"] == "ok" and r["governor"] == "performance"


def test_the_driver_is_read_even_where_no_card_is_bound(tmp_path) -> None:
    """A module loaded against cards this host has leased away still names the version a run ran on."""
    r = platform.probe(root=_amdgpu(_sysfs(tmp_path), version="6.14.5", cards=0))
    assert r["amdgpu_driver"] == "6.14.5"
    assert r["amdgpu_host_count"] is None


def test_a_machine_without_host_sysfs_says_so_rather_than_guessing(tmp_path) -> None:
    r = platform.probe(root=tmp_path / "empty")
    assert r["status"] == "unavailable" and "sysfs" in r["reason"]
    assert platform.wants(r) == []


def test_the_probe_never_raises(tmp_path) -> None:
    """It runs where version.provenance() does, a SIGTERM handler included."""
    bad = tmp_path / "cpuinfo-is-a-directory"
    (bad / "sys/devices/system/cpu/cpu0").mkdir(parents=True)
    (bad / "proc/cpuinfo").mkdir(parents=True)  # a read() here raises IsADirectoryError
    r = platform.probe(root=bad)
    assert r["status"] in ("ok", "unavailable", "error")


def test_the_record_is_written_whole_and_carries_the_complaints(tmp_path) -> None:
    probed = platform.probe(root=_sysfs(tmp_path / "sys-root", governor="schedutil"))
    session = tmp_path / "session"
    doc = platform.record(session, probed=probed)
    on_disk = json.loads((session / platform.FILE).read_text())
    assert on_disk == doc
    assert len(on_disk["wanted"]) == 1 and "schedutil" in on_disk["wanted"][0]


def test_the_summary_line_survives_an_unavailable_probe() -> None:
    assert "unavailable" in platform.summary({"status": "unavailable", "reason": "no host CPU sysfs"})


def test_the_checkpoint_fingerprint_carries_the_host(monkeypatch) -> None:
    """A checkpoint resumed on another machine must be comparable with where it was taken.

    Named field by field against a known reading, not ``status`` or some of the fields: an ``or``
    over the two lets an empty fingerprint pass on any machine whose sysfs the suite cannot see.
    """
    from arbor import checkpoints

    reading = {
        "status": "ok",
        "host": "n",
        "cpu": "EPYC",
        "smt": "on",
        "sockets": 2,
        "numa_nodes": 8,
        "nps": "NPS4",
        "governor": "performance",
        "boost": "on",
        "kernel": "5.15.0",
        "amdgpu_driver": "6.16.13",
        "amdgpu_host_count": 8,
    }
    monkeypatch.setattr(platform, "current", lambda: reading)
    assert checkpoints._platform_fingerprint() == {k: v for k, v in reading.items() if k != "status"}


def test_a_checkpoint_taken_where_the_host_is_unreadable_claims_no_field(monkeypatch) -> None:
    """The fingerprint of a machine without host sysfs is its status alone, never a half-filled one."""
    from arbor import checkpoints

    monkeypatch.setattr(platform, "current", lambda: {"status": "unavailable", "reason": "no host CPU sysfs"})
    assert checkpoints._platform_fingerprint() == {"status": "unavailable"}


def test_the_record_says_which_start_wrote_it(tmp_path) -> None:
    """A worker's start writes its own record -- on its own node, in its own session. One that runs
    in the master's session writes over the master's, so the file says whose start it was."""
    probed = platform.probe(root=_sysfs(tmp_path / "sys-root"))
    for role in ("master", "worker", "run"):
        doc = platform.record(tmp_path / role, probed=probed, role=role)
        assert doc["role"] == role
        assert json.loads((tmp_path / role / platform.FILE).read_text())["role"] == role


def test_a_record_without_a_role_carries_no_role_key(tmp_path) -> None:
    """Nothing invents one: a caller that does not say leaves the question open rather than
    answering it wrongly."""
    probed = platform.probe(root=_sysfs(tmp_path / "sys-root"))
    assert "role" not in platform.record(tmp_path / "s", probed=probed)


# ── the cards: recorded always, asserted only where the config declared them ────────


def _smi(cap=1400, level="AMDSMI_DEV_PERF_LEVEL_AUTO", part="SPX", mem="NPS1", gpus=(0, 1)):
    """A fake amd-smi: the two calls probe_gpus makes, in the shape ROCm 7.2 prints."""

    def run(args, **_kw):
        class R:
            pass

        r = R()
        if "static" in args:
            r.stdout = json.dumps(
                {
                    "gpu_data": [
                        {
                            "gpu": g,
                            "limit": {"ppt0": {"socket_power_limit": {"value": cap, "unit": "W"}}},
                            "partition": {"accelerator_partition": part, "memory_partition": mem, "partition_id": 0},
                        }
                        for g in gpus
                    ]
                }
            )
        else:
            r.stdout = json.dumps({"gpu_data": [{"gpu": g, "perf_level": level} for g in gpus]})
        return r

    return run


def test_the_cards_are_read_for_the_campaign_only() -> None:
    """A campaign on one card of eight must not record, or assert on, the other seven."""
    g = platform.probe_gpus({0}, run=_smi(gpus=(0, 1, 2, 3)))
    assert list(g["cards"]) == ["0"]
    assert g["cards"]["0"] == {
        "power_cap_w": 1400.0,
        "perf_level": "auto",
        "accelerator_partition": "SPX",
        "memory_partition": "NPS1",
    }


def test_the_perf_level_reads_the_same_whichever_spelling_amd_smi_uses() -> None:
    assert platform.perf_level("AMDSMI_DEV_PERF_LEVEL_AUTO") == "auto"
    assert platform.perf_level("auto") == "auto"
    assert platform.perf_level(None) == ""


def test_declaring_nothing_asserts_nothing() -> None:
    """The state is recorded either way; it is the gap between declared and true that refuses."""
    g = platform.probe_gpus(None, run=_smi())
    assert platform.declared_problems(g, {}) == []
    assert platform.declared_problems(g, {"tp": 8, "model_name": "x"}) == []


def test_a_cap_that_did_not_take_is_named_per_card() -> None:
    g = platform.probe_gpus(None, run=_smi(cap=1400, gpus=(0, 1)))
    probs = platform.declared_problems(g, {"gpu_power_cap_w": 900})
    assert len(probs) == 2
    assert probs[0] == "GPU 0 power_cap_w is 1400 W, the config declared 900 W (gpu_power_cap_w)"


def test_a_declaration_the_cards_match_is_silent() -> None:
    g = platform.probe_gpus(None, run=_smi(cap=900, level="manual", part="CPX"))
    assert (
        platform.declared_problems(g, {"gpu_power_cap_w": 900, "gpu_perf_level": "manual", "compute_partition": "cpx"})
        == []
    )


def test_a_declared_value_that_could_not_be_read_is_a_mismatch_not_a_pass() -> None:
    """An assertion nobody verified is not a satisfied one: silently skipping the check leaves the
    session's numbers carrying a cap no one held them to."""

    def no_smi(*_a, **_k):
        raise FileNotFoundError("amd-smi")

    g = platform.probe_gpus(None, run=no_smi)
    assert g["status"] == "unavailable"
    probs = platform.declared_problems(g, {"gpu_power_cap_w": 900})
    assert len(probs) == 1 and "nobody verified" in probs[0]
    # ...but with nothing declared, an unreadable card is not a problem at all.
    assert platform.declared_problems(g, {}) == []


def test_the_cards_are_nested_so_their_nps_is_never_the_hosts(tmp_path) -> None:
    """The card reports memory_partition NPS1 while this host's NUMA is NPS4. Flattening the two
    into one `nps` would invite a comparison that means nothing."""
    probed = platform.probe(root=_sysfs(tmp_path / "sys-root", sockets=2, nodes=8))
    doc = platform.record(
        tmp_path / "session",
        probed=probed,
        config={"gpu_ids": "0"},
        gpus=platform.probe_gpus({0}, run=_smi(mem="NPS1")),
    )
    assert doc["nps"] == "NPS4"  # the host's NUMA
    assert doc["gpu"]["cards"]["0"]["memory_partition"] == "NPS1"  # the card's own
    assert doc["declared"] == {} and doc["declared_problems"] == []


def test_gpu_ids_are_read_however_the_config_spells_them() -> None:
    assert platform.gpu_ids_of({"gpu_ids": "0,1, 2"}) == {0, 1, 2}
    assert platform.gpu_ids_of({"gpu_ids": [0, 1]}) == {0, 1}
    assert platform.gpu_ids_of({"gpu_ids": ""}) is None
    assert platform.gpu_ids_of({}) is None
    assert platform.gpu_ids_of({"gpu_ids": "all"}) is None  # unreadable is unmappable


# Measured on an MI355X node (amd-smi 26.2.2 / ROCm 7.2.4): 1400 W PPT0, perf level auto, SPX.
def test_the_measured_node_reads_as_it_did() -> None:
    g = platform.probe_gpus({0}, run=_smi(cap=1400, part="SPX", mem="NPS1", gpus=(0,)))
    assert platform.gpu_summary(g) == "cards: 1 x SPX, power cap 1400 W, perf level auto"


def test_a_config_that_declares_nothing_reads_no_card() -> None:
    """A start that asks for nothing must not pay two amd-smi calls to be told so."""
    calls = []

    def counting(args, **_kw):
        calls.append(args)
        raise FileNotFoundError("amd-smi")

    assert platform.declares({}) == {}
    assert platform.declares({"tp": 8}) == {}
    assert platform.declares({"gpu_power_cap_w": 900}) == {"gpu_power_cap_w": 900}
    # declared_problems short-circuits before it looks at the reading at all
    assert platform.declared_problems(platform.probe_gpus(None, run=counting), {}) == []
    before = len(calls)
    assert platform.declared_problems({"status": "unavailable"}, {}) == []
    assert len(calls) == before, "it asked amd-smi for a config that declared nothing"


def test_the_cards_are_read_once_a_process() -> None:
    """A start asks twice -- to assert, and to record -- and `arbor check` asks without starting."""
    platform._CACHED_GPUS.clear()
    calls = []
    real = platform.probe_gpus

    def counting(gpu_ids=None, **kw):
        calls.append(gpu_ids)
        return {"status": "ok", "cards": {"0": {"power_cap_w": 1400.0}}}

    platform.probe_gpus = counting
    try:
        a, b = platform.current_gpus({0}), platform.current_gpus({0})
        assert a == b and len(calls) == 1, "the second caller re-read the cards"
        platform.current_gpus({1})
        assert len(calls) == 2, "a different card set is its own reading"
    finally:
        platform.probe_gpus = real
        platform._CACHED_GPUS.clear()


def test_a_lease_given_as_process_numbers_is_mapped_to_the_cards_own(monkeypatch) -> None:
    """A host may lease `gpu_ids` 0,1 under ROCR_VISIBLE_DEVICES=2,3, meaning cards 2 and 3. Read
    as the cards' own, a declared cap would be asserted against ANOTHER lease's cards -- refusing
    a start over a cap that was never this campaign's."""
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,3")
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert platform.gpu_ids_of({"gpu_ids": "0,1"}) == {2, 3}


def test_a_lease_that_cannot_be_mapped_reports_unavailable_not_every_card(monkeypatch) -> None:
    """Falling back to every card reads another lease's cards, and a reading of the wrong cards is
    worse than none. With a cap declared it is then a mismatch, by the same rule."""
    from arbor.execute import watch

    monkeypatch.setattr(watch, "physical_gpu_ids", lambda raw, env=None: None)
    gpus = platform.gpus_for({"gpu_ids": "0,1"})
    assert gpus["status"] == "unavailable" and "could not be mapped" in gpus["reason"]
    assert "cards" not in gpus

    problems = platform.declared_problems(gpus, {"gpu_power_cap_w": 900})
    assert len(problems) == 1 and "nobody verified" in problems[0]


def test_an_unreadable_lease_is_an_unmappable_one() -> None:
    """`physical_gpu_ids` raises on a value it cannot parse; a start must not die of it."""
    assert platform.gpu_ids_of({"gpu_ids": "all"}) is None
    assert platform.gpus_for({"gpu_ids": "all"})["status"] == "unavailable"


def test_no_lease_still_reads_every_card() -> None:
    """Naming no cards is not the same as naming cards that cannot be found."""
    platform._CACHED_GPUS.clear()
    real = platform.probe_gpus
    platform.probe_gpus = lambda ids=None, **kw: {"status": "ok", "cards": {}, "asked": ids}
    try:
        assert platform.gpus_for({})["asked"] is None
    finally:
        platform.probe_gpus = real
        platform._CACHED_GPUS.clear()


def test_a_cap_that_is_not_a_number_is_refused_rather_than_thrown() -> None:
    """A typed cap (`"900W"`) ended the start in a traceback, which is a worse way to learn that
    watts are a number than being told so."""
    gpus = {"status": "ok", "cards": {"0": {"power_cap_w": 1400.0}}}
    # 10**400 is an int too large for a float: it reaches the check as OverflowError, which is
    # the third exception the guard names and the one nothing held.
    for bad in ("900W", "nine hundred", "nan", "inf", "-inf", 10**400):
        said = platform.declared_problems(gpus, {"gpu_power_cap_w": bad})
        assert said == [f"gpu_power_cap_w is {bad!r}, which is not a number of watts"], bad
    # one Arbor can read is compared, however it is written
    assert platform.declared_problems(gpus, {"gpu_power_cap_w": "900"})[0].startswith("GPU 0 power_cap_w")


def test_an_unreadable_lease_is_unavailable_whatever_amd_smi_would_say(monkeypatch) -> None:
    """Held against `probe_gpus`, not against this machine having no amd-smi: without the stub the
    assertion passes even with the rule off, which is no test at all."""
    monkeypatch.setattr(
        platform, "probe_gpus", lambda ids=None, **kw: {"status": "ok", "cards": {"0": {"power_cap_w": 1400.0}}}
    )
    platform._CACHED_GPUS.clear()
    try:
        assert platform.gpus_for({"gpu_ids": "all"})["status"] == "unavailable"
        assert platform.gpus_for({})["status"] == "ok"  # no lease still reads every card
    finally:
        platform._CACHED_GPUS.clear()


# ── a shape amd-smi has not printed here, but might ────────────────────────────────
#
# Every start records the cards, including one that declares nothing and asks for no judgement
# of them. So a release that prints a field in another shape must leave the record saying
# `unavailable`, not end the start before it has a session. No amd-smi release seen so far prints
# these shapes.


def _smi_rows(rows):
    def run(args, **_kw):
        class R:
            stdout = json.dumps({"gpu_data": rows}) if "static" in args else json.dumps({"gpu_data": []})

        return R()

    return run


_LIMIT = {"ppt0": {"socket_power_limit": {"value": 1400}}}


@pytest.mark.parametrize(
    "label,rows,cards,partition",
    [
        # A field in another shape costs that field, not the whole reading: the cap is still there.
        ("partition is a string", [{"gpu": 0, "limit": _LIMIT, "partition": "N/A"}], ["0"], None),
        ("partition is missing", [{"gpu": 0, "limit": _LIMIT}], ["0"], None),
        (
            "card numbers of mixed types",
            [{"gpu": 0, "limit": _LIMIT, "partition": {}}, {"gpu": "1", "limit": _LIMIT, "partition": {}}],
            ["0", "1"],
            None,
        ),
        ("a sane node", [{"gpu": 0, "limit": _LIMIT, "partition": {"accelerator_partition": "SPX"}}], ["0"], "SPX"),
    ],
)
def test_a_field_in_another_shape_costs_that_field_not_the_reading(label, rows, cards, partition) -> None:
    out = platform.probe_gpus(None, run=_smi_rows(rows))
    assert out["status"] == "ok", f"{label}: {out.get('reason')}"
    assert sorted(out["cards"]) == cards, label
    assert out["cards"][cards[0]]["accelerator_partition"] == partition, label
    assert out["cards"][cards[0]]["power_cap_w"] == 1400.0, label


def test_a_shape_nothing_foresaw_is_unavailable_rather_than_a_crash(monkeypatch) -> None:
    """The net under the two rules above. A start that declares nothing still records the cards,
    so a release that prints something neither rule expects must leave `unavailable` behind, not
    end the start before it has a session."""
    monkeypatch.setattr(platform, "_cap_watts", lambda limit: 1 / 0)
    out = platform.probe_gpus(None, run=_smi_rows([{"gpu": 0, "limit": _LIMIT, "partition": {}}]))
    assert out["status"] == "unavailable"
    assert "shape this does not read" in out["reason"] and "ZeroDivisionError" in out["reason"]


def test_the_log_line_survives_any_shape_the_probe_let_through() -> None:
    """`gpu_summary` builds a set of the cards' readings. A field printed as an object made that
    set unhashable, so the line that reports the cards raised instead of reporting them."""
    odd = {
        "status": "ok",
        "cards": {"0": {"power_cap_w": 1400.0, "perf_level": "auto", "accelerator_partition": {"x": 1}}},
    }
    assert platform.gpu_summary(odd) == "cards: 1 x ?, power cap 1400 W, perf level auto"
    bare = {"status": "ok", "cards": {"0": {}}}
    assert "cards: 1" in platform.gpu_summary(bare)


# ── that a START calls them, not only that the helpers work ────────────────────────
#
# The helpers above are held; that a start reaches them was not. Taking the refusal block out of
# `start_refusals`, or `config=` off the start's `record`, left every touched test green. Both
# tests here go through `master.start_refusals`, so the wiring is held by something.


def _campaign_with(tmp_path, **config):
    from arbor.pack import load_campaign
    from arbor.tests.test_pack import _make_campaign

    raw = _make_campaign(tmp_path)
    cfg = json.loads(Path(raw).read_text())
    cfg.update(config)
    Path(raw).write_text(json.dumps(cfg))
    return load_campaign(raw, tmp_path)


def test_a_start_refuses_cards_that_are_not_at_the_declared_cap(tmp_path, monkeypatch) -> None:
    from arbor import master

    monkeypatch.setattr(
        platform,
        "probe_gpus",
        lambda ids=None, **kw: {
            "status": "ok",
            "cards": {
                "0": {
                    "power_cap_w": 1400.0,
                    "perf_level": "auto",
                    "accelerator_partition": "SPX",
                    "memory_partition": "NPS1",
                }
            },
        },
    )
    platform._CACHED_GPUS.clear()
    try:
        campaign = _campaign_with(tmp_path, gpu_power_cap_w=900)
        refused, _warnings = master.start_refusals(campaign, None, write=False)
        assert any("power_cap_w is 1400 W" in r and "declared 900 W" in r for r in refused), refused
    finally:
        platform._CACHED_GPUS.clear()


def test_a_start_that_declares_nothing_is_refused_nothing(tmp_path, monkeypatch) -> None:
    """The promise this feature is built on: a campaign that asks for no judgement of the cards
    gets the start it had, whatever amd-smi says -- including a shape the probe cannot read."""
    from arbor import master

    monkeypatch.setattr(
        platform, "probe_gpus", lambda ids=None, **kw: {"status": "unavailable", "reason": "a shape this does not read"}
    )
    platform._CACHED_GPUS.clear()
    try:
        quiet = tmp_path / "declares-nothing"
        loud = tmp_path / "declares-a-cap"
        before, _ = master.start_refusals(_campaign_with(quiet), None, write=False)
        # Against the same start WITH a declaration: that one IS refused, so this can fail for
        # what it says. Looking only for absent phrases passed even with the rule taken out.
        declared, _ = master.start_refusals(_campaign_with(loud, gpu_power_cap_w=900), None, write=False)
        assert any("could not be read" in r for r in declared), declared
        assert not any("could not be read" in r or "power_cap_w" in r for r in before), before
        assert len(before) < len(declared), (before, declared)
    finally:
        platform._CACHED_GPUS.clear()


# ── the lease, and the cards it names that amd-smi did not ─────────────────────────


def test_a_leased_card_amd_smi_prints_as_text_is_still_the_leased_card() -> None:
    """Matching the lease as PRINTED dropped a card amd-smi named "1" from a lease of 0,1, and a
    declared cap was then judged on the other cards alone -- a pass on a card nobody read."""
    rows = [
        {"gpu": 0, "limit": _LIMIT, "partition": {}},
        {"gpu": "1", "limit": {"ppt0": {"socket_power_limit": {"value": 900}}}, "partition": {}},
    ]
    out = platform.probe_gpus({0, 1}, run=_smi_rows(rows))
    assert sorted(out["cards"]) == ["0", "1"]
    said = platform.declared_problems(out, {"gpu_power_cap_w": 1400})
    assert len(said) == 1 and "GPU 1 power_cap_w is 900 W" in said[0], said


def test_a_leased_card_with_no_row_refuses_a_declaration() -> None:
    """A card the lease names and amd-smi never listed is a card the declaration was never held
    to. Accepting it is the same mistake as accepting a reading nobody could take."""
    out = platform.probe_gpus({0, 1}, run=_smi_rows([{"gpu": 0, "limit": _LIMIT, "partition": {}}]))
    assert out["status"] == "ok" and out["missing"] == [1]
    said = platform.declared_problems(out, {"gpu_power_cap_w": 1400})
    assert len(said) == 1 and "listed no card 1" in said[0] and "nobody verified" in said[0], said
    # ...and with nothing declared there is nothing to hold, so nothing is said.
    assert platform.declared_problems(out, {}) == []


def test_a_lease_whose_cards_are_all_there_says_nothing_about_missing() -> None:
    out = platform.probe_gpus({0}, run=_smi_rows([{"gpu": 0, "limit": _LIMIT, "partition": {}}]))
    assert "missing" not in out
    assert platform.declared_problems(out, {"gpu_power_cap_w": 1400}) == []


@pytest.mark.parametrize(
    "payload",
    [
        {"gpu_data": None},
        {"gpu_data": 7},
        {"gpu_data": [{"gpu": [0], "limit": {}}]},
    ],
)
def test_an_answer_that_is_not_rows_ends_no_start(payload) -> None:
    """These raised out of `_smi`, which sits outside the per-card guard, so they ended a start
    that declared nothing."""

    def run(_args, **_kw):
        class R:
            stdout = json.dumps(payload)

        return R()

    out = platform.probe_gpus(None, run=run)
    assert out["status"] == "unavailable" and out["reason"]


def test_one_unusable_row_does_not_cost_the_cards_beside_it() -> None:
    """A row whose card number is no key would make the whole read fail, losing cards that read
    perfectly well. Skipping that row keeps the rest."""
    rows = [{"gpu": 0, "limit": _LIMIT, "partition": {}}, {"gpu": [1], "limit": {}, "partition": {}}]
    out = platform.probe_gpus(None, run=_smi_rows(rows))
    assert out["status"] == "ok" and sorted(out["cards"]) == ["0"]
    assert out["cards"]["0"]["power_cap_w"] == 1400.0


def test_a_card_amd_smi_did_not_name_with_a_number_is_still_reported() -> None:
    """Sorting the cards by `int()` raised on a name that is not one, with a value declared."""
    out = {"status": "ok", "cards": {"GPU-0": {"power_cap_w": 1400.0}}}
    said = platform.declared_problems(out, {"gpu_power_cap_w": 900})
    assert said == ["GPU GPU-0 power_cap_w is 1400 W, the config declared 900 W (gpu_power_cap_w)"]


def _two_shapes(static_gpus, level_gpus, cap=1400, level="AMDSMI_DEV_PERF_LEVEL_AUTO"):
    """A fake amd-smi whose two calls number the same cards differently, or print a row for none."""

    def run(args, **_kw):
        class R:
            pass

        r = R()
        if "static" in args:
            r.stdout = json.dumps(
                {
                    "gpu_data": [
                        {
                            **({} if g is None else {"gpu": g}),
                            "limit": {"ppt0": {"socket_power_limit": {"value": cap, "unit": "W"}}},
                            "partition": {"accelerator_partition": "SPX", "memory_partition": "NPS1"},
                        }
                        for g in static_gpus
                    ]
                }
            )
        else:
            r.stdout = json.dumps(
                {"gpu_data": [{**({} if g is None else {"gpu": g}), "perf_level": level} for g in level_gpus]}
            )
        return r

    return run


def test_a_card_one_call_prints_as_a_number_and_the_other_as_text_is_one_card() -> None:
    """Keyed by the text, 0 and "0" were two rows and the later replaced the earlier: the fields of
    the call that lost went missing, and a healthy node with a declared cap was refused."""
    g = platform.probe_gpus(None, run=_two_shapes(static_gpus=(0,), level_gpus=("0",), cap=900))
    assert g["status"] == "ok"
    assert list(g["cards"]) == ["0"]
    card = g["cards"]["0"]
    assert card["power_cap_w"] == 900.0 and card["perf_level"] == "auto"
    assert "unread" not in g
    assert platform.declared_problems(g, {"gpu_power_cap_w": 900}) == []


def test_a_row_amd_smi_printed_that_cannot_be_read_is_counted_and_refuses_a_declared_value() -> None:
    """Without a lease nothing noticed such a row, and a declared cap passed on the cards that were
    read while a card of the node stood outside the check."""
    g = platform.probe_gpus(None, run=_two_shapes(static_gpus=(0, [1]), level_gpus=(0, [1]), cap=900))
    assert g["status"] == "ok" and list(g["cards"]) == ["0"]
    assert g["unread"] == 2  # the one bad row of each of the two calls
    problems = platform.declared_problems(g, {"gpu_power_cap_w": 900})
    assert len(problems) == 1 and "could not read" in problems[0]
    assert "never held to it" in problems[0]


def test_a_card_numbered_with_a_fraction_is_not_the_card_that_number_truncates_to() -> None:
    """1.5 read as card 1 would put one card's cap on another's row."""
    # No card 1 in the listing: with the rule gone, 1.5 becomes card 1 and the cards read ["0", "1"].
    # Listed beside a card 1 it would instead be a second row for it, which the duplicate rule drops,
    # and the test would pass with the rule taken out.
    g = platform.probe_gpus(None, run=_two_shapes(static_gpus=(0, 1.5), level_gpus=(0,), cap=900))
    assert list(g["cards"]) == ["0"] and g["unread"] == 1


def test_a_row_that_cannot_be_read_is_recorded_even_where_nothing_is_declared() -> None:
    """The count is the record's, not the assertion's: a start that declares nothing still says it."""
    g = platform.probe_gpus(None, run=_two_shapes(static_gpus=(0, {}), level_gpus=(0,)))
    assert g["status"] == "ok" and g["unread"] == 1
    assert platform.declared_problems(g, {}) == []


def test_a_leased_start_is_not_refused_for_a_row_that_is_no_card_of_its_own() -> None:
    """Every leased card is already held to the value: one with no row is `missing`, one with a field
    unread is refused field by field. So an unread row under a lease is another lease's card, or none,
    and ending the start for it ends one whose own cards were every one of them read and at the cap."""
    run = _two_shapes(static_gpus=(0, 1, None), level_gpus=(0, 1), cap=900)
    g = platform.probe_gpus({0, 1}, run=run)
    assert g["status"] == "ok" and sorted(g["cards"]) == ["0", "1"]
    assert g["unread"] == 1 and "missing" not in g
    assert platform.declared_problems(g, {"gpu_ids": "0,1", "gpu_power_cap_w": 900}) == []


def test_without_a_lease_the_same_row_still_refuses() -> None:
    """Any card of the node may be the campaign's, so one nobody read is one the cap was not held to."""
    run = _two_shapes(static_gpus=(0, 1, None), level_gpus=(0, 1), cap=900)
    g = platform.probe_gpus(None, run=run)
    assert g["unread"] == 1
    assert len(platform.declared_problems(g, {"gpu_power_cap_w": 900})) == 1


def test_a_card_numbered_true_is_not_card_one() -> None:
    g = platform.probe_gpus(None, run=_two_shapes(static_gpus=(0, True), level_gpus=(0,), cap=900))
    assert list(g["cards"]) == ["0"] and g["unread"] == 1


def test_a_row_with_no_card_number_at_all_costs_only_itself() -> None:
    """Named apart from the rest: dropping it through the call's own guard lost every other card."""

    def run(args, **_kw):
        class R:
            pass

        r = R()
        rows = [
            {
                "gpu": 0,
                "limit": {"ppt0": {"socket_power_limit": {"value": 900, "unit": "W"}}},
                "partition": {"accelerator_partition": "SPX", "memory_partition": "NPS1"},
            },
            {"limit": {"ppt0": {"socket_power_limit": {"value": 900, "unit": "W"}}}},
        ]
        r.stdout = json.dumps({"gpu_data": rows if "static" in args else [{"gpu": 0, "perf_level": "auto"}]})
        return r

    g = platform.probe_gpus(None, run=run)
    assert g["status"] == "ok" and list(g["cards"]) == ["0"]
    assert g["cards"]["0"]["power_cap_w"] == 900.0 and g["unread"] == 1


def test_a_card_number_too_large_for_a_card_costs_only_its_own_row() -> None:
    """int(1e400) raises OverflowError, which unnamed dropped the whole call and left no unread count."""
    g = platform.probe_gpus(None, run=_two_shapes(static_gpus=(0, 1e400), level_gpus=(0,), cap=900))
    assert list(g["cards"]) == ["0"] and g["unread"] == 1
    assert g["cards"]["0"]["power_cap_w"] == 900.0


def test_one_call_printing_a_card_twice_leaves_that_card_no_reading() -> None:
    """Which row the card is at cannot be told from here, so it has none: under a lease it is missing,
    and without one the count refuses. Before, the later row replaced the earlier without a word."""
    g = platform.probe_gpus({0, 1}, run=_two_shapes(static_gpus=(0, 1, 1), level_gpus=(0, 1), cap=900))
    assert g["unread"] == 1
    # The card is still listed, by the call that printed it once; the duplicating call gives it nothing.
    assert g["cards"]["1"]["power_cap_w"] is None and g["cards"]["1"]["perf_level"] == "auto"
    problems = platform.declared_problems(g, {"gpu_ids": "0,1", "gpu_power_cap_w": 900})
    assert len(problems) == 1 and "GPU 1 power_cap_w is unreadable" in problems[0]


def test_a_card_listed_three_times_in_one_call_has_no_reading_either() -> None:
    """Held by its own test: with only the first duplicate dropped, the third row became the card's."""
    g = platform.probe_gpus(None, run=_two_shapes(static_gpus=(0, 1, 1, 1), level_gpus=(0, 1), cap=900))
    assert g["unread"] == 2  # the second and third rows for card 1
    assert g["cards"]["1"]["power_cap_w"] is None  # no reading from the call that repeated it
    assert g["cards"]["0"]["power_cap_w"] == 900.0
