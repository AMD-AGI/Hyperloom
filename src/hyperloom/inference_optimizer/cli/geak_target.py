# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Whether GEAK will take the session's card, asked once the session has read it instead of at the kernel handoff.

With the kernel phase on, GEAK's ``run_e2e.py`` reads the card with its own ``scripts/gpu_identity.py`` before it
picks a policy. On gfx1100 GEAK takes only a card that helper names ``w7900`` and refuses any other, hours into the
run; a GEAK from before AMD-AGI/GEAK#629 names a W7900 ``unknown`` and runs it without the W7900's policy.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, NoReturn

from hyperloom.common.dep_checkouts import resolve_e2e_runner
from hyperloom_common import gpu_card
from hyperloom_common.env import forge_explicitly_enabled

from ..session.sbd_v6 import pending_install_event
from .install_event import _run_install_step

#: The product GEAK must name a card of each arch it checks by product.
GEAK_PRODUCT_OF_ARCH = {"gfx1100": "w7900"}

_IDENTITY_TIMEOUT_SEC = 30

_NEWER_GEAK = (
    "Re-run install.sh so it fetches a GEAK whose scripts/gpu_identity.py names the card {product} (GEAK_REF "
    "defaults to main, which does), or set GEAK_E2E_RUNNER to such a checkout's interface/run_e2e.py (it takes "
    "precedence over GEAK_ROOT), or pass --no-kernel."
)
_HELPER_FAILED = (
    "GEAK runs the same helper before its kernel phase and stops on the same error: fix what it reports (for cards "
    "of two kinds, give the session one through ROCR_VISIBLE_DEVICES or the container's render nodes), or pass "
    "--no-kernel."
)
_OTHER_CARD = "GEAK takes no other {gfx} card, so pass --no-kernel to run this one without the kernel phase."


def check_geak_target(args: argparse.Namespace, *, nodes: int) -> None:
    """Exit 2 when GEAK would not take the card the session published; an open install event records the step."""
    card = gpu_card.session_card()
    product = GEAK_PRODUCT_OF_ARCH.get(card.gfx) if card else None
    if card is None or product is None:
        return
    event = pending_install_event(args)
    if event is None:
        _check(args, card, product, nodes=nodes)
        return
    _run_install_step(
        event,
        step_id="check_geak_target",
        category="check",
        action=lambda: _check(args, card, product, nodes=nodes),
    )


def _check(args: argparse.Namespace, card: gpu_card.GpuCard, product: str, *, nodes: int) -> dict[str, Any]:
    if getattr(args, "no_kernel", False):
        return _skipped("no_kernel")
    if forge_explicitly_enabled():
        return _skipped("forge_enabled")
    if nodes >= 2:
        return _skipped("remote_gpus")
    try:
        root: Path | None = Path(resolve_e2e_runner()).resolve().parents[1]
    except FileNotFoundError:
        root = None
    if root is None:
        _refuse(card, product, "no GEAK checkout was found (GEAK_E2E_RUNNER, GEAK_ROOT, HYPERLOOM_CACHE_DIR)")
    helper = root / "scripts" / "gpu_identity.py"
    if not helper.is_file():
        _refuse(card, product, f"the GEAK checkout at {root} has no scripts/gpu_identity.py")
    identity = _read_identity(card, product, helper)
    target, gfx = identity.get("target"), identity.get("gfx")
    if (target, gfx) != (product, card.gfx):
        fix = _NEWER_GEAK if gpu_card.board_label(card.name) == product else _OTHER_CARD
        _refuse(card, product, f"GEAK at {root} identifies this GPU as {target} on {gfx}", fix)
    print(f"GEAK target     : {target} on {gfx} ({root})")
    return {"target": str(root), "detail": {"geak_target": target, "geak_gfx": gfx}}


def _read_identity(card: gpu_card.GpuCard, product: str, helper: Path) -> dict[str, Any]:
    """What GEAK's identity helper reads from this machine, the way ``run_e2e.py`` runs it."""
    try:
        out = subprocess.run(  # nosec B603
            [sys.executable, str(helper)],
            capture_output=True,
            text=True,
            timeout=_IDENTITY_TIMEOUT_SEC,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _refuse(card, product, f"GEAK's {helper} did not finish ({exc})", _HELPER_FAILED)
    if out.returncode != 0:
        detail = (out.stderr or out.stdout).strip().splitlines()
        _refuse(
            card,
            product,
            f"GEAK's {helper} exited {out.returncode}" + (f": {detail[-1]}" if detail else ""),
            _HELPER_FAILED,
        )
    try:
        identity = json.loads(out.stdout)
    except ValueError:
        identity = None
    if not isinstance(identity, dict):
        _refuse(card, product, f"GEAK's {helper} printed no identity", _HELPER_FAILED)
    return identity


def _skipped(reason: str) -> dict[str, Any]:
    return {"status": "skipped", "skip_reason": reason}


def _refuse(card: gpu_card.GpuCard, product: str, reason: str, fix: str = _NEWER_GEAK) -> NoReturn:
    print(
        f"ERROR: the kernel phase hands {card.describe()} to GEAK, which takes a {card.gfx} card only as {product}, "
        f"but {reason}. {fix.format(product=product, gfx=card.gfx)} Refusing to start.",
        file=sys.stderr,
    )
    sys.exit(2)
