# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``--apply-gpu-power-settings``: a command sets its masked cards once, records them first and puts them back however
it ends."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import signal
import subprocess
import sys

import pytest

from hyperloom_common import amd_smi
from hyperloom_common.kfd import KfdUnreadable

from hyperloom.common import gpu_power_control
from hyperloom.common.gpu_power_control import (
    PowerSettingsLease,
    apply_gpu_power_settings,
    orphaned_power_records,
    restore_gpu_power_settings,
)
from hyperloom.common.gpu_power_settings import DeclaredPowerSettings, GpuPowerSettingsError
from hyperloom.common.kfd_topology import GpuVram
from hyperloom.cli import gpu_power_apply
from hyperloom.cli.gpu_power_apply import (
    AppliedPowerSettings,
    _RestoreGuard,
    apply_declared_gpu_power_settings,
    apply_for_session,
    orphaned_power_settings_warning,
)

_MASK = {4, 5, 6, 7}


@contextlib.contextmanager
def _leaving_through_the_restore():
    """Leave the block as a command that applied leaves: through :func:`restore_applied_settings`."""
    try:
        yield
    finally:
        gpu_power_apply.restore_applied_settings()


def _cards(cap: float = 1400.0, level: str = "auto", gpus=range(8)) -> dict[int, dict]:
    return {gpu: {"power_cap_w": cap, "perf_level": level} for gpu in gpus}


def _kernel_view(held, asked: list):
    """Stands in for ``card_vram``: ROCm-numbered cards, those in ``held`` held by another process; ``None`` reads none."""

    def _card_vram(cards):
        asked.append(list(cards))
        if held is None:
            raise KfdUnreadable("permission denied", denied=True)
        return {card: GpuVram(284.0, 294912.0, held=card in held) for card in cards}

    return _card_vram


class _AmdSmi:
    """Stands in for ``subprocess.run`` under ``amd-smi``: keeps every argv, and exits 1 on one that holds ``fail_on``."""

    def __init__(self, fail_on: str = "") -> None:
        self.calls: list[list[str]] = []
        self._fail_on = fail_on

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        failed = bool(self._fail_on) and self._fail_on in argv
        return subprocess.CompletedProcess(argv, int(failed), "", "permission denied" if failed else "")


@pytest.fixture(autouse=True)
def guard(monkeypatch):
    """Every test gets its own restore guard, so an apply arms nothing real: no signal handler kept."""
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    guard = _RestoreGuard()
    monkeypatch.setattr(gpu_power_apply, "_GUARD", guard)
    yield guard
    for sig, handler in previous.items():
        signal.signal(sig, handler)


def _install(
    monkeypatch, ledger, *, observed=None, held=(), order=range(8), asked=None, mask=_MASK, smi=None, modes=None
) -> _AmdSmi:
    """What the apply reads (cards, the kernel's view of their memory, mask, partition modes, ledger); *smi* answers
    every ``amd-smi`` command it runs. ``order`` is amd-smi's indices in ROCm order, ``held`` the ROCm numbers another
    process holds memory on."""
    smi = smi or _AmdSmi()
    monkeypatch.setattr(gpu_power_apply, "read_partition_modes", lambda: dict.fromkeys(range(8), "SPX") | (modes or {}))
    reads = list(observed or [_cards(), _cards()])
    monkeypatch.setattr(
        gpu_power_apply, "read_gpu_power_settings", lambda: reads.pop(0) if len(reads) > 1 else reads[0]
    )
    monkeypatch.setattr(gpu_power_apply, "gpus_in_rocm_order", lambda: list(order))
    monkeypatch.setattr(gpu_power_apply, "card_vram", _kernel_view(held, [] if asked is None else asked))
    monkeypatch.setattr(gpu_power_apply, "visible_gpu_indices", lambda: mask)
    monkeypatch.setattr(gpu_power_apply, "GPU_POWER_LEDGER_DIR", ledger)
    monkeypatch.setattr(amd_smi.subprocess, "run", smi)
    return smi


def _apply(monkeypatch, tmp_path, *, power_cap_w=1000.0, perf_level=None, sclk_max_mhz=None, **install_kw):
    smi = _install(monkeypatch, tmp_path, **install_kw)
    declared = DeclaredPowerSettings(power_cap_w=power_cap_w, perf_level=perf_level or "", sclk_max_mhz=sclk_max_mhz)
    record = apply_declared_gpu_power_settings(declared, owner="sess")
    return record, smi


def _warning(monkeypatch, ledger, cards, mask=_MASK) -> str:
    monkeypatch.setattr(gpu_power_apply, "GPU_POWER_LEDGER_DIR", ledger)
    monkeypatch.setattr(gpu_power_apply, "read_gpu_power_settings", lambda: cards)
    monkeypatch.setattr(gpu_power_apply, "visible_gpu_indices", lambda: mask)
    return orphaned_power_settings_warning()


class TestApplyDeclared:
    def test_sets_only_the_masked_cards_and_restores_them(self, tmp_path, monkeypatch, guard):
        record, smi = _apply(monkeypatch, tmp_path)
        assert record.gpus == (4, 5, 6, 7)
        assert record.originals[4] == {"power_cap_w": 1400.0}, "only what is changed is recorded"
        assert smi.calls == [["amd-smi", "set", "-g", "4", "5", "6", "7", "-o", "ppt0", "1000"]]
        assert orphaned_power_records(tmp_path) == {}, "held while the session lives"
        assert guard.run() == []
        assert smi.calls[-1] == ["amd-smi", "set", "-g", "4", "5", "6", "7", "-o", "ppt0", "1400"]
        assert orphaned_power_records(tmp_path) == {}, "cleared once restored"
        assert guard.run() == [] and len(smi.calls) == 2, "restore is idempotent"

    @pytest.mark.parametrize("mask", [None], ids=["no-integer-mask"])
    def test_without_an_integer_mask_nothing_is_set_or_recorded(self, tmp_path, mask, monkeypatch):
        with pytest.raises(GpuPowerSettingsError, match="integer ROCR_VISIBLE_DEVICES"):
            _apply(monkeypatch, tmp_path, mask=mask)
        assert list(tmp_path.iterdir()) == []

    def test_a_masked_card_amd_smi_does_not_report_refuses(self, tmp_path, monkeypatch):
        with pytest.raises(GpuPowerSettingsError, match=r"masked GPU\(s\) 9"):
            _apply(monkeypatch, tmp_path, mask={4, 9})

    def test_the_record_is_written_before_anything_is_set(self, tmp_path, monkeypatch):
        seen: list = []
        _install(monkeypatch, tmp_path, mask={4})

        def _apply_and_look(_settings):
            seen.append(orphaned_power_records(tmp_path))
            seen.append(json.loads((tmp_path / "gpu4.json").read_text()))
            raise GpuPowerSettingsError("boom")

        monkeypatch.setattr(gpu_power_apply, "apply_gpu_power_settings", _apply_and_look)
        with pytest.raises(GpuPowerSettingsError, match="boom"):
            apply_declared_gpu_power_settings(DeclaredPowerSettings(power_cap_w=1000.0), owner="s")
        assert seen[0] == {}, "held, so not visible as an orphan"
        assert seen[1]["original"] == {"power_cap_w": 1400.0}, "the originals are on disk before the first set"

    def test_a_failed_set_restores_and_refuses(self, tmp_path, monkeypatch):
        smi = _AmdSmi(fail_on="1000")
        with pytest.raises(GpuPowerSettingsError, match="permission denied"):
            _apply(monkeypatch, tmp_path, smi=smi)
        assert smi.calls[-1][-1] == "1400", "the originals are put back"
        assert orphaned_power_records(tmp_path) == {}

    def test_a_card_with_someone_elses_model_is_refused_untouched(self, tmp_path, monkeypatch):
        smi = _AmdSmi()
        with pytest.raises(GpuPowerSettingsError, match=r"GPU\(s\) 6 already hold"):
            _apply(monkeypatch, tmp_path, held={6}, smi=smi)
        assert smi.calls == []

    def test_a_held_card_is_found_by_its_rocm_number_and_named_by_its_amd_smi_index(self, tmp_path, monkeypatch):
        """ROCm numbers cards in KFD node order and amd-smi in PCI order; on MI300X boards the two differ."""
        asked: list = []
        smi = _AmdSmi()
        with pytest.raises(GpuPowerSettingsError, match=r"GPU\(s\) 4 already hold"):
            _apply(monkeypatch, tmp_path, order=[1, 0, 3, 2, 5, 4, 7, 6], held={5}, asked=asked, smi=smi)
        assert asked == [[4, 5, 6, 7]], "amd-smi's 4, 5, 6 and 7 are ROCm's 5, 4, 7 and 6"
        assert smi.calls == []

    @pytest.mark.parametrize("modes", [{6: "CPX"}, {6: "DPX"}, None], ids=["cpx", "dpx", "unreadable"])
    def test_a_partitioned_card_is_refused_untouched(self, tmp_path, monkeypatch, modes):
        """A cap is per socket: setting one partition's card would cap the sibling partitions other sessions use."""
        smi = _install(monkeypatch, tmp_path, modes=modes)
        if modes is None:

            def _unreadable():
                raise gpu_power_apply.PartitionError("amd-smi partition reported no compute-partition state")

            monkeypatch.setattr(gpu_power_apply, "read_partition_modes", _unreadable)
        with pytest.raises(GpuPowerSettingsError, match="compute-partition"):
            apply_declared_gpu_power_settings(DeclaredPowerSettings(power_cap_w=1000.0), owner="s")
        assert smi.calls == [] and list(tmp_path.iterdir()) == []

    def test_a_card_the_partition_reading_does_not_list_is_refused(self, tmp_path, monkeypatch):
        smi = _install(monkeypatch, tmp_path)
        monkeypatch.setattr(gpu_power_apply, "read_partition_modes", lambda: {4: "SPX", 5: "SPX", 7: "SPX"})
        with pytest.raises(GpuPowerSettingsError, match=r"GPU\(s\) 6 are not in SPX"):
            apply_declared_gpu_power_settings(DeclaredPowerSettings(power_cap_w=1000.0), owner="s")
        assert smi.calls == []

    def test_a_fractional_cap_is_refused_before_anything_is_leased(self, tmp_path, monkeypatch):
        """amd-smi set takes whole watts; finding that out after the lease and records would be too late."""
        with pytest.raises(GpuPowerSettingsError, match="whole number of watts; 1000.5 W"):
            _apply(monkeypatch, tmp_path, power_cap_w=1000.5)
        assert list(tmp_path.iterdir()) == []

    def test_a_card_whose_vram_cannot_be_read_is_refused_untouched(self, tmp_path, monkeypatch):
        smi = _AmdSmi()
        with pytest.raises(GpuPowerSettingsError, match=r"memory use of GPU\(s\) 4, 5, 6, 7 could not be read"):
            _apply(monkeypatch, tmp_path, held=None, smi=smi)
        assert smi.calls == []
        assert orphaned_power_records(tmp_path) == {}

    def test_an_orphan_is_restored_first_and_its_originals_are_the_true_ones(self, tmp_path, monkeypatch, guard):
        dead = PowerSettingsLease(tmp_path, {4})
        dead.record({4: {"power_cap_w": 1400, "perf_level": "auto"}}, applied={"power_cap_w": 900}, owner="dead")
        dead.release()
        record, smi = _apply(monkeypatch, tmp_path, observed=[_cards(cap=900.0), _cards(cap=900.0), _cards()])
        assert record.recovered == (4,)
        assert smi.calls[0] == ["amd-smi", "set", "-g", "4", "-o", "ppt0", "1400"]
        assert record.originals[4]["power_cap_w"] == 1400.0
        guard.run()

    def test_a_dead_sessions_record_on_a_card_another_process_holds_is_kept_and_nothing_is_set(
        self, tmp_path, monkeypatch
    ):
        """Its restore is a set too: putting the original cap back would change the card under that workload."""
        dead = PowerSettingsLease(tmp_path, {4})
        dead.record({4: {"power_cap_w": 1400}}, applied={"power_cap_w": 900}, owner="dead")
        dead.release()
        smi = _AmdSmi()
        with pytest.raises(GpuPowerSettingsError, match=r"GPU\(s\) 4 already hold"):
            _apply(monkeypatch, tmp_path, observed=[_cards(cap=900.0)], held={4}, smi=smi)
        assert smi.calls == []
        assert orphaned_power_records(tmp_path)[4]["applied"] == {"power_cap_w": 900}

    def test_a_stop_signal_cannot_cut_an_orphans_restore_short(self, tmp_path, monkeypatch):
        dead = PowerSettingsLease(tmp_path, {4})
        dead.record({4: {"power_cap_w": 1400}}, applied={"power_cap_w": 900}, owner="dead")
        dead.release()
        signal.signal(signal.SIGTERM, _RestoreGuard._exit_on_signal)

        def _signal_then_restore(originals):
            os.kill(os.getpid(), signal.SIGTERM)
            return restore_gpu_power_settings(originals)

        smi = _install(monkeypatch, tmp_path, observed=[_cards(cap=900.0), _cards(cap=900.0), _cards()])
        monkeypatch.setattr(gpu_power_apply, "restore_gpu_power_settings", _signal_then_restore)
        record = apply_declared_gpu_power_settings(DeclaredPowerSettings(power_cap_w=1000.0), owner="s")
        assert record.recovered == (4,)
        assert smi.calls[0] == ["amd-smi", "set", "-g", "4", "-o", "ppt0", "1400"]

    def test_a_card_held_by_a_live_session_is_refused(self, tmp_path, monkeypatch):
        live = PowerSettingsLease(tmp_path, {5})
        smi = _AmdSmi()
        with pytest.raises(GpuPowerSettingsError, match="another running Hyperloom session"):
            _apply(monkeypatch, tmp_path, smi=smi)
        assert smi.calls == []
        live.release()

    @pytest.mark.parametrize(
        ("kw", "needle"),
        [
            ({"power_cap_w": None, "perf_level": None}, "the session declares neither"),
            ({"power_cap_w": None, "sclk_max_mhz": 1500}, "the session declares neither"),
        ],
        ids=["nothing", "clock-limit-only"],
    )
    def test_refusals_before_touching_anything(self, tmp_path, kw, needle, monkeypatch):
        smi = _AmdSmi()
        with pytest.raises(GpuPowerSettingsError, match=needle):
            _apply(monkeypatch, tmp_path, smi=smi, **kw)
        assert smi.calls == []

    def test_a_declared_clock_limit_is_never_set(self, tmp_path, monkeypatch, guard):
        record, smi = _apply(monkeypatch, tmp_path, sclk_max_mhz=1500)
        assert all("-L" not in call for call in smi.calls)
        assert record.originals[4] == {"power_cap_w": 1400.0}
        guard.run()

    def test_both_declared_are_both_restored(self, tmp_path, monkeypatch, guard):
        record, smi = _apply(monkeypatch, tmp_path, perf_level="determinism")
        assert record.originals[4] == {"power_cap_w": 1400.0, "perf_level": "auto"}, "auto resets the limit"
        assert ["amd-smi", "set", "-g", "4", "5", "6", "7", "-l", "DETERMINISM"] in smi.calls
        guard.run()
        assert smi.calls[-1] == ["amd-smi", "set", "-g", "4", "5", "6", "7", "-l", "AUTO"]

    @pytest.mark.parametrize(
        ("level", "kw", "needle"),
        [
            ("determinism", {"power_cap_w": None, "perf_level": "manual"}, "determinism perf level"),
            ("manual", {"power_cap_w": None, "perf_level": "auto"}, "hand-tuned clock limits"),
        ],
    )
    def test_a_starting_level_a_restore_could_not_bring_back_is_refused_untouched(
        self, tmp_path, level, kw, needle, monkeypatch
    ):
        cards = _cards(level=level)
        smi = _AmdSmi()
        with pytest.raises(GpuPowerSettingsError, match=needle):
            _apply(monkeypatch, tmp_path, observed=[cards, cards], smi=smi, **kw)
        assert smi.calls == []
        assert orphaned_power_records(tmp_path) == {}

    def test_a_cap_alone_on_a_determinism_card_is_allowed(self, tmp_path, monkeypatch, guard):
        """The perf level is not touched, so the determinism soft-max is never at risk."""
        cards = _cards(level="determinism")
        record, smi = _apply(monkeypatch, tmp_path, observed=[cards, cards])
        assert smi.calls == [["amd-smi", "set", "-g", "4", "5", "6", "7", "-o", "ppt0", "1000"]]
        assert guard.run() == []

    def test_a_restore_whose_commands_fail_but_whose_cards_are_back_clears_the_record(self, tmp_path, monkeypatch):
        """Without set privilege the apply changes nothing and the restore's sets fail too; the cards decide."""
        smi = _AmdSmi(fail_on="ppt0")
        with pytest.raises(GpuPowerSettingsError, match="permission denied"):
            _apply(monkeypatch, tmp_path, smi=smi)
        assert orphaned_power_records(tmp_path) == {}, "the cards read back at their originals, so nothing to recover"

    def test_only_the_card_that_did_not_come_back_keeps_its_record(self, tmp_path, monkeypatch, guard):
        """Clearing every record over one stuck card would leave false warnings about the cards that are back."""
        restored = _cards()
        restored[4] = {**restored[4], "perf_level": "manual"}
        record, _ = _apply(
            monkeypatch, tmp_path, power_cap_w=None, perf_level="manual", observed=[_cards(), _cards(), restored]
        )
        problems = guard.run()
        assert problems and all("GPU 4" in p for p in problems)
        assert sorted(orphaned_power_records(tmp_path)) == [4]

    def test_a_stale_record_is_cleared_not_restored(self, tmp_path, monkeypatch, guard):
        """A card an operator has reset since is no longer the dead session's: restoring its original would undo them."""
        dead = PowerSettingsLease(tmp_path, {4})
        dead.record({4: {"power_cap_w": 1400}}, applied={"power_cap_w": 900}, owner="dead")
        dead.release()
        operator_set = _cards()
        operator_set[4] = {**operator_set[4], "power_cap_w": 1200.0}
        record, smi = _apply(monkeypatch, tmp_path, observed=[operator_set, operator_set])
        assert record.recovered == ()
        assert ["amd-smi", "set", "-g", "4", "-o", "ppt0", "1400"] not in smi.calls
        assert record.originals[4] == {"power_cap_w": 1200.0}, "the operator's value is what comes back"
        guard.run()

    def test_a_partly_restored_card_gets_the_rest_put_back(self, tmp_path, monkeypatch, guard):
        """A restore that put back the cap but not the level leaves the level still the dead session's to restore."""
        dead = PowerSettingsLease(tmp_path, {4})
        dead.record(
            {4: {"power_cap_w": 1400, "perf_level": "auto"}},
            applied={"power_cap_w": 1000, "perf_level": "high"},
            owner="dead",
        )
        dead.release()
        half_back = _cards()
        half_back[4] = {"power_cap_w": 1400.0, "perf_level": "high"}
        warning = _warning(monkeypatch, tmp_path, half_back)
        assert "GPU 4 at perf level high from session dead, originally perf level auto" in warning, "the cap is back"
        record, smi = _apply(monkeypatch, tmp_path, observed=[half_back, half_back, _cards()])
        assert record.recovered == (4,)
        assert smi.calls[0] == ["amd-smi", "set", "-g", "4", "-l", "AUTO"], "only the setting still applied is restored"
        guard.run()

    def test_a_card_already_at_the_declared_level_is_left_alone(self, tmp_path, monkeypatch, guard):
        """Asking a manual card to stay manual changes nothing, so it needs no refusal, set or restore."""
        manual = _cards(level="manual")
        record, smi = _apply(monkeypatch, tmp_path, perf_level="manual", observed=[manual, manual])
        assert record.originals[4] == {"power_cap_w": 1400.0}
        assert all("-l" not in call for call in smi.calls)
        guard.run()
        assert all("-l" not in call for call in smi.calls)

    def test_an_older_record_key_does_not_break_recovery_messages(self, tmp_path, monkeypatch, guard):
        dead = PowerSettingsLease(tmp_path, {4})
        dead.record({4: {"power_cap_w": 1400, "sclk_max_mhz": 2400}}, applied={"power_cap_w": 900}, owner="dead")
        dead.release()
        record, _ = _apply(monkeypatch, tmp_path, observed=[_cards(cap=900.0), _cards(cap=900.0), _cards()])
        assert record.recovered == (4,)
        guard.run()

    def test_a_record_whose_card_cannot_be_read_is_kept_and_reported(self, tmp_path, monkeypatch):
        """Not being able to tell is not proof the card moved: clearing the record could lose the only way back."""
        dead = PowerSettingsLease(tmp_path, {4})
        dead.record({4: {"power_cap_w": 1400}}, applied={"power_cap_w": 900}, owner="dead")
        dead.release()
        unread = _cards()
        unread[4] = {**unread[4], "power_cap_w": None}
        assert "GPU 4 may still be at cap 900 W" in _warning(monkeypatch, tmp_path, unread)
        smi = _AmdSmi()
        with pytest.raises(GpuPowerSettingsError, match=r"the record is kept. Check those cards .*gpu4\.json"):
            _apply(monkeypatch, tmp_path, observed=[unread, unread], smi=smi)
        assert smi.calls == []
        assert orphaned_power_records(tmp_path)[4]["applied"] == {"power_cap_w": 900}

    def test_a_setting_a_card_already_has_is_neither_set_nor_recorded(self, tmp_path, monkeypatch):
        """Otherwise a SIGKILL would leave a record whose applied value equals its original, warning forever."""
        at_cap = _cards(cap=1000.0)
        record, smi = _apply(monkeypatch, tmp_path, observed=[at_cap, at_cap])
        assert smi.calls == []
        assert record.originals[4] == {}

    def test_a_record_that_cannot_be_written_refuses_cleanly(self, tmp_path, monkeypatch):
        def _full_disk(*args):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(gpu_power_control.os, "pwrite", _full_disk)
        smi = _AmdSmi()
        with pytest.raises(GpuPowerSettingsError, match="No space left"):
            _apply(monkeypatch, tmp_path, smi=smi)
        assert smi.calls == [], "nothing is set without a record"

    def test_a_record_that_cannot_be_cleared_is_reported_and_kept(self, tmp_path, monkeypatch, guard):
        record, _ = _apply(monkeypatch, tmp_path)

        def _read_only(*args):
            raise OSError(30, "Read-only file system")

        monkeypatch.setattr(gpu_power_control.os, "ftruncate", _read_only)
        problems = guard.run()
        assert any("Read-only file system" in p for p in problems)
        assert sorted(orphaned_power_records(tmp_path)) == [4, 5, 6, 7], "the next launch can still recover them"

    def test_a_restore_the_card_did_not_take_is_reported_and_its_record_kept(self, tmp_path, monkeypatch, guard):
        """amd-smi can exit 0 without the card taking the value; the record must survive for the next launch."""
        stuck_manual = _cards(level="manual")
        record, _ = _apply(
            monkeypatch, tmp_path, power_cap_w=None, perf_level="manual", observed=[_cards(), _cards(), stuck_manual]
        )
        problems = guard.run()
        assert any("perf level reads 'manual' after the restore, recorded 'auto'" in p for p in problems)
        assert orphaned_power_records(tmp_path)[4]["original"]["perf_level"] == "auto"

    @pytest.mark.parametrize(
        ("observed", "perf_level", "unreadable_gpu"),
        [
            pytest.param({**_cards(), 5: {"power_cap_w": None, "perf_level": "auto"}}, None, "5", id="cap-unreadable"),
            pytest.param(
                {**_cards(), 6: {"power_cap_w": 1400.0, "perf_level": ""}}, "determinism", "6", id="level-unreadable"
            ),
        ],
    )
    def test_an_original_that_cannot_be_read_refuses_before_anything_is_set(
        self, tmp_path, observed, perf_level, unreadable_gpu, monkeypatch
    ):
        """Restore skips a value it never read, so applying over one would leave the card changed after the session."""
        smi = _AmdSmi()
        with pytest.raises(GpuPowerSettingsError, match=rf"GPU\(s\) {unreadable_gpu} .*nothing was applied"):
            _apply(monkeypatch, tmp_path, observed=[observed, observed], perf_level=perf_level, smi=smi)
        assert smi.calls == []
        assert orphaned_power_records(tmp_path) == {}

    def test_a_card_missing_from_the_reread_after_orphan_recovery_refuses(self, tmp_path, monkeypatch):
        """The re-read after restoring an orphan can drop a card; nothing restores what was not read."""
        dead = PowerSettingsLease(tmp_path, {4})
        dead.record({4: {"power_cap_w": 1400}}, applied={"power_cap_w": 900}, owner="dead")
        dead.release()
        reread = {gpu: row for gpu, row in _cards().items() if gpu != 7}
        smi = _AmdSmi()
        with pytest.raises(GpuPowerSettingsError, match=r"GPU\(s\) 7 .*nothing was applied"):
            _apply(monkeypatch, tmp_path, observed=[_cards(cap=900.0), _cards(cap=900.0), reread], smi=smi)
        assert smi.calls == [["amd-smi", "set", "-g", "4", "-o", "ppt0", "1400"]], "only the orphan was restored"


def test_orphan_warning_names_the_card_and_its_original(tmp_path, monkeypatch):
    lease = PowerSettingsLease(tmp_path, {4})
    lease.record({4: {"power_cap_w": 1400, "perf_level": "auto"}}, applied={"power_cap_w": 900}, owner="dead")
    lease.release()
    warning = _warning(monkeypatch, tmp_path, _cards(cap=900.0), mask={4, 5})
    assert "GPU 4 at cap 900 W from session dead, originally cap 1400 W." in warning, "only what is still applied"
    assert "--apply-gpu-power-settings" in warning
    assert _warning(monkeypatch, tmp_path, _cards(), mask={4, 5}) == "", "put back since: nothing to warn about"
    assert _warning(monkeypatch, tmp_path, _cards(cap=900.0), mask={5}) == "", "not this session's card"


def test_a_host_with_no_record_is_not_asked_for_its_cards(tmp_path, monkeypatch):
    """Every launch without the flag asks for the warning, on hosts with no ``amd-smi`` too."""
    monkeypatch.setattr(gpu_power_apply, "GPU_POWER_LEDGER_DIR", tmp_path / "never-made")
    for read in ("visible_gpu_indices", "read_gpu_power_settings"):
        monkeypatch.setattr(gpu_power_apply, read, lambda: pytest.fail("no record, so nothing to read the cards for"))
    assert orphaned_power_settings_warning() == ""


class TestRestoreGuard:
    """The restore runs on the way out however the session leaves, short of SIGKILL."""

    @pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
    def test_a_stop_signal_unwinds_through_the_restore(self, guard, sig):
        restored: list[bool] = []
        before = signal.getsignal(sig)
        with pytest.raises(SystemExit) as exc:
            with _leaving_through_the_restore():
                guard.arm(lambda: restored.append(True) or [])
                os.kill(os.getpid(), sig)
        assert exc.value.code == 128 + sig
        assert restored == [True]
        assert signal.getsignal(sig) == before, "the handler is put back once the cards are"

    @pytest.mark.parametrize("interrupt", ["sigterm", "keyboard"])
    def test_an_interrupt_during_the_set_restores(self, guard, tmp_path, interrupt, monkeypatch):
        """A card is changed as soon as its set returns, before the next set; the restore must already be armed."""
        smi = _install(monkeypatch, tmp_path, mask={4})

        def _set_then_interrupt(settings):
            apply_gpu_power_settings(settings)
            if interrupt == "sigterm":
                os.kill(os.getpid(), signal.SIGTERM)
            raise KeyboardInterrupt

        monkeypatch.setattr(gpu_power_apply, "apply_gpu_power_settings", _set_then_interrupt)
        with pytest.raises((SystemExit, KeyboardInterrupt)):
            with _leaving_through_the_restore():
                apply_declared_gpu_power_settings(DeclaredPowerSettings(power_cap_w=1000.0), owner="s")
        assert smi.calls[-1] == ["amd-smi", "set", "-g", "4", "-o", "ppt0", "1400"], "the original is put back"
        assert orphaned_power_records(tmp_path) == {}

    def test_a_stop_signal_during_the_restore_after_a_failed_set_cannot_cut_it_short(
        self, guard, tmp_path, monkeypatch
    ):
        """The restore after a failed set runs inside apply, before the session's finally; it holds the signals too."""
        smi = _install(monkeypatch, tmp_path, mask={4}, smi=_AmdSmi(fail_on="1000"))

        def _signal_then_restore(originals):
            os.kill(os.getpid(), signal.SIGTERM)
            return restore_gpu_power_settings(originals)

        monkeypatch.setattr(gpu_power_apply, "restore_gpu_power_settings", _signal_then_restore)
        with pytest.raises(GpuPowerSettingsError):
            apply_declared_gpu_power_settings(DeclaredPowerSettings(power_cap_w=1000.0), owner="s")
        assert smi.calls[-1][-1] == "1400", "the original was put back despite the signal"
        assert orphaned_power_records(tmp_path) == {}

    def test_a_failed_set_restores_once_and_disarms(self, guard, tmp_path, monkeypatch):
        smi = _install(monkeypatch, tmp_path, mask={4}, smi=_AmdSmi(fail_on="1000"))
        with pytest.raises(GpuPowerSettingsError):
            apply_declared_gpu_power_settings(DeclaredPowerSettings(power_cap_w=1000.0), owner="s")
        assert signal.getsignal(signal.SIGTERM) is not _RestoreGuard._exit_on_signal, "the stop signals are given back"
        assert guard.run() == []
        assert [call[-1] for call in smi.calls] == ["1000", "1400"], "restored once, by the failed apply"

    def test_an_exit_after_applying_restores(self, guard):
        restored: list[bool] = []

        def _exit_after_applying():
            with _leaving_through_the_restore():
                guard.arm(lambda: restored.append(True) or [])
                sys.exit(2)

        with pytest.raises(SystemExit) as exited:
            _exit_after_applying()
        assert exited.value.code == 2
        assert restored == [True]

    def test_a_stop_signal_during_the_restore_cannot_cut_it_short(self, guard):
        steps: list[str] = []

        def _restore():
            os.kill(os.getpid(), signal.SIGTERM)
            steps.append("finished")
            return []

        guard.arm(_restore)
        guard.run()
        assert steps == ["finished"]

    def test_the_signals_are_held_before_the_restore_is_taken(self, guard, monkeypatch):
        """A SIGTERM between taking the restore and holding the signals would drop it with nothing left to run it."""
        guard.arm(list)
        held_with_restore: list[bool] = []
        real = signal.signal

        def _spy(sig, handler):
            held_with_restore.append(guard._restore is not None)
            return real(sig, handler)

        monkeypatch.setattr(gpu_power_apply.signal, "signal", _spy)
        guard.run()
        assert held_with_restore[0] is True

    def test_the_restore_runs_once_and_a_failure_is_loud(self, guard, caplog):
        calls: list[int] = []
        guard.arm(lambda: calls.append(1) or ["amd-smi set exited 1"])
        guard.run()
        guard.run()
        assert calls == [1]
        assert [record.levelno for record in caplog.records] == [logging.WARNING]
        assert "could not restore the GPU power settings this session applied: amd-smi set exited 1" in caplog.text


class TestApplyForSession:
    """What the command that applies is told, and what it logs for the operator of a session killed outright."""

    def test_a_launch_without_root_is_refused_before_any_record_exists(self, monkeypatch):
        """amd-smi set needs root; records an unprivileged attempt left would make a later root launch refuse."""
        monkeypatch.setattr(os, "geteuid", lambda: 1000)
        monkeypatch.setattr(
            gpu_power_apply,
            "apply_declared_gpu_power_settings",
            lambda *a, **kw: pytest.fail("must not take the lease without root"),
        )
        with pytest.raises(GpuPowerSettingsError, match="needs root"):
            apply_for_session(DeclaredPowerSettings(power_cap_w=1000.0), owner="s")

    @staticmethod
    def _as_root_handed(monkeypatch, record) -> None:
        """Answer :func:`apply_for_session`'s root check as root and hand it ``record``, which an apply made as the
        account the tests run as. A real apply behind a patched ``os.geteuid`` would refuse its own records: it
        trusts their directory by its owner, which is root only where the tests run as root."""
        monkeypatch.setattr(os, "geteuid", lambda: 0)
        monkeypatch.setattr(gpu_power_apply, "apply_declared_gpu_power_settings", lambda declared, *, owner: record)

    def test_the_way_back_by_hand_is_logged_and_nothing_is_printed(self, tmp_path, monkeypatch, guard, caplog, capsys):
        """A session killed outright restores nothing: its launch log is where the originals are written down."""
        record, _ = _apply(monkeypatch, tmp_path, perf_level="high", mask={4, 5})
        assert record.gpus == (4, 5)
        self._as_root_handed(monkeypatch, record)
        with caplog.at_level(logging.INFO, logger=gpu_power_apply.__name__):
            assert apply_for_session(DeclaredPowerSettings(power_cap_w=1000.0, perf_level="high"), owner="s") is None
            guard.run()
        applied, restored = caplog.messages
        assert applied == (
            "GPU power settings applied to GPU(s) 4, 5; restored at exit, or by hand with: "
            "amd-smi set -g 4 5 -o ppt0 1400; amd-smi set -g 4 5 -l AUTO"
        )
        assert restored == "GPU power settings restored to the values the session found"
        assert capsys.readouterr() == ("", ""), "stdout carries the session directory alone"

    def test_cards_already_at_the_declared_settings_are_said_to_be_left_alone(self, tmp_path, monkeypatch, caplog):
        at_cap = _cards(cap=1000.0)
        record, smi = _apply(monkeypatch, tmp_path, mask={4}, observed=[at_cap, at_cap])
        self._as_root_handed(monkeypatch, record)
        with caplog.at_level(logging.INFO, logger=gpu_power_apply.__name__):
            apply_for_session(DeclaredPowerSettings(power_cap_w=1000.0), owner="s")
        assert caplog.messages == ["GPU(s) 4 were already at the declared power settings; nothing was set"]
        assert smi.calls == []

    def test_a_recovered_orphan_is_named_in_the_apply_log(self, monkeypatch, caplog):
        """A root-level put-back of cards this command did not set is in the same log as the apply."""
        applied = AppliedPowerSettings(
            gpus=(4, 5),
            originals={4: {"power_cap_w": 1400.0}, 5: {"power_cap_w": 1400.0}},
            recovered=(4,),
        )
        self._as_root_handed(monkeypatch, applied)
        with caplog.at_level(logging.INFO, logger=gpu_power_apply.__name__):
            apply_for_session(DeclaredPowerSettings(power_cap_w=1000.0), owner="s")
        assert caplog.messages == [
            "GPU power settings applied to GPU(s) 4, 5; first put back GPU(s) 4 a dead command left; "
            "restored at exit, or by hand with: amd-smi set -g 4 5 -o ppt0 1400"
        ]
