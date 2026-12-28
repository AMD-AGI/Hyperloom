# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``--apply-gpu-power-settings``: set once on the masked cards, recorded first, restored however the session ends."""

from __future__ import annotations

import fcntl
import os
import stat
import subprocess
import threading

import pytest

from hyperloom_common import amd_smi
from hyperloom_common.amd_smi import AmdSmiError

from hyperloom.common import gpu_power_control
from hyperloom.common.gpu_power_control import (
    GPU_POWER_LEDGER_DIR,
    PowerSettingsLease,
    _set_commands,
    apply_gpu_power_settings,
    orphaned_power_records,
    restore_gpu_power_settings,
)
from hyperloom.common.gpu_power_settings import GpuPowerSettingsError
from hyperloom.tests.session_fixtures import (  # noqa: F401  (autouse)
    _isolate_session_layout_env,
    _kfd_nodes_in_pci_order,
    _no_node_power_management,
    _no_readable_cards,
)


class _AmdSmi:
    """Records ``amd-smi`` argv; fails the calls whose argv contains ``fail_on``."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail_on = fail_on

    def __call__(self, argv, **kwargs):
        self.calls.append(list(argv))
        rc = 1 if self.fail_on and self.fail_on in argv else 0
        return subprocess.CompletedProcess(argv, rc, stdout="", stderr="permission denied" if rc else "")


class TestSetCommands:
    def test_cards_sharing_a_value_are_set_in_one_call(self):
        commands = _set_commands({4: {"power_cap_w": 1000, "perf_level": "auto"}, 5: {"power_cap_w": 1000}})
        assert ["set", "-g", "4", "5", "-o", "ppt0", "1000"] in commands
        assert ["set", "-g", "4", "-l", "AUTO"] in commands

    def test_apply_raises_on_a_failed_set(self, monkeypatch):
        monkeypatch.setattr(amd_smi.subprocess, "run", _AmdSmi(fail_on="ppt0"))
        with pytest.raises(AmdSmiError, match="permission denied"):
            apply_gpu_power_settings({4: {"power_cap_w": 1000}})

    def test_a_failure_names_amd_smis_reason_not_its_traceback(self, monkeypatch):
        def _traceback(argv, **kwargs):
            err = "Traceback (most recent call last):\n  ...\nPermissionError: Command requires elevation\n"
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr=err)

        monkeypatch.setattr(amd_smi.subprocess, "run", _traceback)
        with pytest.raises(AmdSmiError, match=r"exited 1: PermissionError: Command requires elevation$"):
            apply_gpu_power_settings({4: {"power_cap_w": 1000}})

    def test_restore_attempts_every_card_even_after_one_fails(self, monkeypatch):
        smi = _AmdSmi(fail_on="1400")
        monkeypatch.setattr(amd_smi.subprocess, "run", smi)
        problems = restore_gpu_power_settings({4: {"power_cap_w": 1400}, 5: {"power_cap_w": 1300}})
        assert len(problems) == 1
        assert len(smi.calls) == 2


class TestLease:
    def test_a_held_card_cannot_be_leased_twice(self, tmp_path):
        first = PowerSettingsLease(tmp_path, {4, 5})
        with pytest.raises(GpuPowerSettingsError, match="GPU 5"):
            PowerSettingsLease(tmp_path, {5, 6})
        # All-or-nothing: the failed lease must not have kept card 6.
        PowerSettingsLease(tmp_path, {6}).release()
        first.release()

    def test_a_lease_waits_out_the_brief_shared_lock_of_a_warning(self, tmp_path):
        """A launch without the flag reads the record under a shared lock; a concurrent flagged launch must not refuse."""
        PowerSettingsLease(tmp_path, {4}).release()
        with open(tmp_path / "gpu4.json", encoding="utf-8") as reader:
            fcntl.flock(reader, fcntl.LOCK_SH)
            timer = threading.Timer(0.3, lambda: fcntl.flock(reader, fcntl.LOCK_UN))
            timer.start()
            try:
                PowerSettingsLease(tmp_path, {4}).release()
            finally:
                timer.join()

    def test_a_lock_error_other_than_held_closes_the_record(self, tmp_path, monkeypatch):
        def _no_locks(fd, op):
            raise OSError(37, "no locks")

        monkeypatch.setattr(gpu_power_control.fcntl, "flock", _no_locks)
        before = set(os.listdir("/proc/self/fd"))
        with pytest.raises(GpuPowerSettingsError, match="no locks"):
            PowerSettingsLease(tmp_path, {4})
        assert set(os.listdir("/proc/self/fd")) <= before, "the record's descriptor is closed"

    def test_a_record_left_by_a_dead_holder_is_an_orphan(self, tmp_path):
        lease = PowerSettingsLease(tmp_path, {4})
        lease.record({4: {"power_cap_w": 1400, "perf_level": "auto"}}, applied={"power_cap_w": 1000}, owner="s1")
        assert orphaned_power_records(tmp_path) == {}, "a held record is not an orphan"
        lease.release()
        assert orphaned_power_records(tmp_path)[4]["original"]["power_cap_w"] == 1400
        again = PowerSettingsLease(tmp_path, {4})
        assert again.orphaned()[4]["owner"] == "s1"
        again.clear()
        again.release()
        assert orphaned_power_records(tmp_path) == {}

    def test_a_record_from_an_earlier_boot_is_not_an_orphan(self, tmp_path, monkeypatch):
        """A reboot reset the card, so restoring the record would set a value nobody asked for."""
        lease = PowerSettingsLease(tmp_path, {4})
        lease.record({4: {"power_cap_w": 1400}}, applied={"power_cap_w": 1000}, owner="s1")
        lease.release()
        assert orphaned_power_records(tmp_path)[4]["boot_id"] == gpu_power_control.current_boot_id()
        monkeypatch.setattr(gpu_power_control, "current_boot_id", lambda: "another-boot")
        assert orphaned_power_records(tmp_path) == {}

    def test_records_are_readable_by_all_and_writable_only_by_the_account_that_applies(self, tmp_path):
        ledger = tmp_path / "ledger"
        PowerSettingsLease(ledger, {4}).release()
        assert ledger.stat().st_mode & (stat.S_IWGRP | stat.S_IWOTH | stat.S_ISVTX) == 0
        assert (ledger / "gpu4.json").stat().st_mode & 0o777 == 0o644

    def test_the_ledger_stays_readable_by_every_account_under_a_strict_umask(self, tmp_path):
        """A root launch under umask 077 must not leave a ledger the warning of a non-root launch cannot read."""
        previous = os.umask(0o077)
        try:
            PowerSettingsLease(tmp_path / "var" / "ledger", {4}).release()
        finally:
            os.umask(previous)
        for level in (tmp_path / "var", tmp_path / "var" / "ledger"):
            assert level.stat().st_mode & 0o777 == 0o755

    def test_a_ledger_made_by_hand_too_narrow_is_opened_up_for_the_warning(self, tmp_path):
        """A directory an operator made for the host mount under a strict umask must not hide records from others."""
        ledger = tmp_path / "var" / "ledger"
        ledger.mkdir(parents=True, mode=0o700)
        os.chmod(tmp_path / "var", 0o700)
        PowerSettingsLease(ledger, {4}).release()
        for level in (tmp_path / "var", ledger):
            assert level.stat().st_mode & 0o777 == 0o755

    def test_a_ledger_this_account_cannot_reach_reads_as_no_records(self, tmp_path):
        """The warning of a launch without the flag must not crash on a ledger it may not search."""
        ledger = tmp_path / "var" / "ledger"
        PowerSettingsLease(ledger, {4}).release()
        os.chmod(tmp_path / "var", 0o000)
        try:
            assert orphaned_power_records(ledger) == {}
        finally:
            os.chmod(tmp_path / "var", 0o700)

    @pytest.mark.parametrize("mode", [0o777, 0o1777], ids=["world-writable", "sticky"])
    def test_a_directory_other_accounts_can_plant_records_in_is_refused(self, tmp_path, mode):
        """A privileged restore sets whatever a record says, so a planted record must never be read."""
        ledger = tmp_path / "ledger"
        ledger.mkdir()
        os.chmod(ledger, mode)
        with pytest.raises(GpuPowerSettingsError, match="writable by other accounts"):
            PowerSettingsLease(ledger, {4})
        assert orphaned_power_records(ledger) == {}

    def test_a_record_other_accounts_can_write_is_refused(self, tmp_path):
        planted = PowerSettingsLease(tmp_path, {4})
        planted.record({4: {"power_cap_w": 1.0}}, applied={"power_cap_w": 900}, owner="x")
        planted.release()
        os.chmod(tmp_path / "gpu4.json", 0o666)
        assert orphaned_power_records(tmp_path) == {}
        with pytest.raises(GpuPowerSettingsError, match="writable by other accounts"):
            PowerSettingsLease(tmp_path, {4})

    def test_a_symlinked_record_is_refused(self, tmp_path):
        target = tmp_path / "elsewhere.json"
        target.write_text("{}")
        ledger = tmp_path / "ledger"
        ledger.mkdir()
        (ledger / "gpu4.json").symlink_to(target)
        with pytest.raises(GpuPowerSettingsError):
            PowerSettingsLease(ledger, {4})

    def test_a_hard_linked_record_is_refused_and_its_target_left_alone(self, tmp_path):
        """A root restore writing through a planted hard link would overwrite whatever file it points at."""
        target = tmp_path / "elsewhere"
        target.write_text("keep")
        ledger = tmp_path / "ledger"
        ledger.mkdir(mode=0o755)
        os.link(target, ledger / "gpu4.json")
        with pytest.raises(GpuPowerSettingsError, match="not a plain file"):
            PowerSettingsLease(ledger, {4})
        assert target.read_text() == "keep"

    def test_the_ledger_is_host_local_and_ignores_the_workspace(self):
        assert str(GPU_POWER_LEDGER_DIR) == "/var/tmp/hyperloom/gpu_power_settings"
