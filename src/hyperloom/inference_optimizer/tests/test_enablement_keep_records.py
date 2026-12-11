# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the enablement KEEP observes: the graded environment."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from hyperloom.bringup.environment_closure import probe_environment_closure
from hyperloom.rounds.serving.server_argv import ConfigUnreadable
from hyperloom.orchestrator.enablement.recipe.keep_probe import (
    KeepEvidence,
    graded_framework,
    graded_launch_env,
    keep_assertion_packages,
    probe_keep_environment,
    resolve_keep_interpreter,
)



















































def test_a_switch_set_to_off_is_not_a_credential_channel(tmp_path):
    """``GIT_TERMINAL_PROMPT=0`` forbids interactive credentials; it does not supply them.

    ``PIP_KEYRING_PROVIDER=disabled`` is pip's own documented value for the
    same thing.
    """
    from hyperloom.bringup.credentials import _names_a_live_channel

    assert _names_a_live_channel("GIT_TERMINAL_PROMPT", "0") is False
    assert _names_a_live_channel("PIP_KEYRING_PROVIDER", "disabled") is False
    # ...and the values that do mean a channel is live still do.
    assert _names_a_live_channel("GIT_TERMINAL_PROMPT", "1") is True
    assert _names_a_live_channel("PIP_KEYRING_PROVIDER", "subprocess") is True
    assert _names_a_live_channel("GIT_ASKPASS", "/usr/bin/askpass") is True


def test_an_empty_drop_in_directory_is_not_a_credential_store(tmp_path):
    """``etc/apt/auth.conf.d`` ships empty on a stock image, which is most of them."""
    from hyperloom.bringup.credentials import detect_credential_channels

    drop_in = tmp_path / "etc" / "apt" / "auth.conf.d"
    drop_in.mkdir(parents=True)

    assert detect_credential_channels({}, fs_root=str(tmp_path)) == []

    (drop_in / "private.conf").write_text("machine repo login u password p\n", encoding="utf-8")

    assert detect_credential_channels({}, fs_root=str(tmp_path)) == ["apt_auth"]




def test_the_probe_names_the_interpreter_it_ran():
    closure, _assertions = probe_environment_closure(sys.executable, env=os.environ)
    assert closure["interpreter"] == sys.executable
