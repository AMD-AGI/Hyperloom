# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A kernel phase on a gfx1100 card asks GEAK whether it names the card once the session has read it.

GEAK reads the card with its own ``scripts/gpu_identity.py`` before its kernel phase and takes a gfx1100 card only as
``w7900``, so the answer GEAK would give hours into the run is asked for before the session starts.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom_common import gpu_card
from hyperloom.inference_optimizer.cli import geak_target
from hyperloom.inference_optimizer.cli.install_event import _begin_install_event
from hyperloom.inference_optimizer.session.sbd_v6 import pending_install_event
from hyperloom.orchestrator.tests._fixtures import MI355X_CARD, publish_card

from .conftest import cli_call_sequence

W7900_DS = gpu_card.GpuCard(
    name="AMD Radeon Pro W7900 Dual Slot",
    device_id="744a",
    gfx="gfx1100",
    compute_units=96,
    memory_mib=49136,
    memory_bandwidth_gbps=None,
    engine_clock_mhz=1760,
)
W7800 = replace(W7900_DS, name="AMD Radeon PRO W7800", device_id="745e", compute_units=70, memory_mib=32752)

_REFUSAL_HEAD = "ERROR: the kernel phase hands {card} to GEAK, which takes a gfx1100 card only as w7900, but "
_NEWER_GEAK = "Re-run install.sh so it fetches a GEAK whose scripts/gpu_identity.py names the card w7900"


@pytest.fixture(autouse=True)
def _no_geak(monkeypatch):
    for name in ("GEAK_E2E_RUNNER", "GEAK_ROOT", "HYPERLOOM_CACHE_DIR", "KERNEL_OPT_BACKEND_ORDER"):
        monkeypatch.delenv(name, raising=False)


def _geak_root(parent: Path, identity_helper: str | None) -> Path:
    """A GEAK checkout as ``resolve_e2e_runner`` finds one, whose ``scripts/gpu_identity.py`` is ``identity_helper``."""
    root = parent / "GEAK"
    (root / "interface").mkdir(parents=True)
    (root / "interface" / "run_e2e.py").write_text("", encoding="utf-8")
    if identity_helper is not None:
        (root / "scripts").mkdir()
        (root / "scripts" / "gpu_identity.py").write_text(identity_helper, encoding="utf-8")
    return root


def _use_geak(monkeypatch, root: Path) -> Path:
    """Point the launch at GEAK checkout ``root`` as install.sh does: GEAK_ROOT and the runner inside it."""
    monkeypatch.setenv("GEAK_ROOT", str(root))
    monkeypatch.setenv("GEAK_E2E_RUNNER", str(root / "interface" / "run_e2e.py"))
    return root


def _names(target: str, gfx: str = "gfx1100") -> str:
    """An identity helper that names the card ``target`` on ``gfx``."""
    return f"import json\nprint(json.dumps({{'gfx': {gfx!r}, 'target': {target!r}, 'visible_gpu_agents': 1}}))\n"


def _check(monkeypatch, card: gpu_card.GpuCard | None, *, nodes: int = 1, no_kernel: bool = False):
    """Run the check on a session that published ``card``; returns the parsed flags, carrying the install event."""
    if card is None:
        monkeypatch.delenv(gpu_card.SESSION_CARD_ENV, raising=False)
    else:
        publish_card(monkeypatch, card)
    args = argparse.Namespace(no_kernel=no_kernel)
    _begin_install_event(args)
    geak_target.check_geak_target(args, nodes=nodes)
    return args


def _step(args: argparse.Namespace) -> dict | None:
    steps = [row for row in pending_install_event(args)["ext"]["steps"] if row["step_id"] == "check_geak_target"]
    assert len(steps) <= 1
    return steps[0] if steps else None


def _refused(monkeypatch, capsys, card: gpu_card.GpuCard = W7900_DS) -> str:
    args = argparse.Namespace(no_kernel=False)
    _begin_install_event(args)
    publish_card(monkeypatch, card)
    with pytest.raises(SystemExit) as exc:
        geak_target.check_geak_target(args, nodes=1)
    assert exc.value.code == 2
    assert pending_install_event(args)["ext"]["hard_fail_step_id"] == "check_geak_target"
    err = capsys.readouterr().err
    assert err.startswith(_REFUSAL_HEAD.format(card=card.describe()))
    assert err.rstrip().endswith("Refusing to start.")
    return err


def test_a_w7900_whose_geak_names_it_starts_and_records_the_check(tmp_path, monkeypatch, capsys):
    root = _use_geak(monkeypatch, _geak_root(tmp_path, _names("w7900")))

    step = _step(_check(monkeypatch, W7900_DS))

    assert step is not None
    assert (step["status"], step["target"], step["detail"]) == (
        "applied",
        str(root.resolve()),
        {"geak_target": "w7900", "geak_gfx": "gfx1100"},
    )
    assert f"GEAK target     : w7900 on gfx1100 ({root.resolve()})" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("helper", "message"),
    [
        (_names("unknown"), "identifies this GPU as unknown on gfx1100"),
        (_names("r9700", "gfx1201"), "identifies this GPU as r9700 on gfx1201"),
        (None, "has no scripts/gpu_identity.py"),
    ],
    ids=["geak-before-629-names-it-unknown", "geak-sees-another-card", "geak-without-the-helper"],
)
def test_a_w7900_whose_geak_does_not_name_it_exits_2_pointing_at_the_install(
    tmp_path, monkeypatch, capsys, helper, message
):
    _use_geak(monkeypatch, _geak_root(tmp_path, helper))

    err = _refused(monkeypatch, capsys)

    assert message in err
    assert _NEWER_GEAK in err
    assert "set GEAK_E2E_RUNNER to such a checkout's interface/run_e2e.py (it takes precedence over GEAK_ROOT)" in err


def test_a_w7900_with_no_geak_checkout_exits_2(tmp_path, monkeypatch, capsys):
    _use_geak(monkeypatch, tmp_path / "absent")

    err = _refused(monkeypatch, capsys)

    assert "no GEAK checkout was found (GEAK_E2E_RUNNER, GEAK_ROOT, HYPERLOOM_CACHE_DIR)" in err
    assert _NEWER_GEAK in err


@pytest.mark.parametrize(
    ("helper", "message"),
    [
        (
            "import sys\nprint('E_GPU_IDENTITY: visible GPU agents have mixed identities', file=sys.stderr)\n"
            "raise SystemExit(2)\n",
            "gpu_identity.py exited 2: E_GPU_IDENTITY: visible GPU agents have mixed identities",
        ),
        ("print('not json')\n", "gpu_identity.py printed no identity"),
    ],
    ids=["helper-exits-2", "helper-prints-no-json"],
)
def test_a_geak_helper_that_cannot_read_the_card_exits_2_with_what_it_said(
    tmp_path, monkeypatch, capsys, helper, message
):
    _use_geak(monkeypatch, _geak_root(tmp_path, helper))

    err = _refused(monkeypatch, capsys)

    assert message in err
    assert "GEAK runs the same helper before its kernel phase and stops on the same error" in err


def test_a_geak_helper_that_hangs_exits_2(tmp_path, monkeypatch, capsys):
    _use_geak(monkeypatch, _geak_root(tmp_path, "import time\ntime.sleep(30)\n"))
    monkeypatch.setattr(geak_target, "_IDENTITY_TIMEOUT_SEC", 0.5)

    assert "gpu_identity.py did not finish" in _refused(monkeypatch, capsys)


def test_another_gfx1100_card_geak_does_not_take_exits_2_naming_no_kernel(tmp_path, monkeypatch, capsys):
    """A newer GEAK would refuse it too, so the fix is to run it without the kernel phase."""
    _use_geak(monkeypatch, _geak_root(tmp_path, _names("unknown")))

    err = _refused(monkeypatch, capsys, card=W7800)

    assert "GEAK takes no other gfx1100 card, so pass --no-kernel to run this one without the kernel phase." in err
    assert _NEWER_GEAK not in err


def test_an_installs_geak_e2e_runner_wins_over_a_newer_geak_root(tmp_path, monkeypatch, capsys):
    """Exporting GEAK_ROOT alone leaves the install's runner in charge, as it is when GEAK runs."""
    stale = _use_geak(monkeypatch, _geak_root(tmp_path / "geak-stale", _names("unknown")))
    monkeypatch.setenv("GEAK_ROOT", str(_geak_root(tmp_path / "geak-new", _names("w7900"))))

    err = _refused(monkeypatch, capsys)

    assert f"GEAK at {stale.resolve()} identifies this GPU as unknown on gfx1100" in err


@pytest.mark.parametrize(
    ("nodes", "no_kernel", "env", "skip_reason"),
    [
        (1, True, {}, "no_kernel"),
        (1, False, {"KERNEL_OPT_BACKEND_ORDER": "forge"}, "forge_enabled"),
        (2, False, {}, "remote_gpus"),
    ],
    ids=["no-kernel", "forge", "multi-node"],
)
def test_geak_is_not_asked_when_it_will_not_be_handed_the_card(
    tmp_path, monkeypatch, nodes, no_kernel, env, skip_reason
):
    _use_geak(monkeypatch, _geak_root(tmp_path, _names("unknown")))
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    step = _step(_check(monkeypatch, W7900_DS, nodes=nodes, no_kernel=no_kernel))

    assert step is not None
    assert (step["status"], step["skip_reason"]) == ("skipped", skip_reason)


@pytest.mark.parametrize(
    "card", [MI355X_CARD, replace(W7900_DS, gfx="gfx1201"), None], ids=["mi355x", "gfx1201", "none"]
)
def test_a_card_geak_does_not_check_by_product_records_no_check(tmp_path, monkeypatch, card):
    _use_geak(monkeypatch, _geak_root(tmp_path, _names("unknown")))

    assert _step(_check(monkeypatch, card)) is None


def test_a_check_with_no_install_event_open_still_refuses(tmp_path, monkeypatch):
    _use_geak(monkeypatch, _geak_root(tmp_path, _names("unknown")))
    publish_card(monkeypatch, W7900_DS)

    with pytest.raises(SystemExit) as exc:
        geak_target.check_geak_target(argparse.Namespace(), nodes=1)

    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("opener", "card_read", "session_opened"),
    [
        ("_seed_fresh_session", "_resolve_target_gpu", "_create_fresh_session"),
        ("_resume_session", "read_session_card", "_begin_resume_leg"),
    ],
    ids=["fresh", "resume"],
)
def test_both_session_openers_ask_geak_once_the_card_is_read(opener, card_read, session_opened):
    calls = cli_call_sequence(opener)

    assert calls.count("check_geak_target") == 1
    assert calls.index(card_read) < calls.index("check_geak_target") < calls.index(session_opened)
