# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A branch's sandbox lease on the hosted backend, against the E2B stand-in: real envd processes behind a simulated
control plane that caps the live sandboxes of a role (429 ``grant_quota_exceeded``) and can be made to fail a call.

The tests skip where the stand-in cannot run (it needs root, ``unshare`` and an envd binary, ``HYPERLOOM_E2B_ENVD``).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import pytest

from hyperloom.sandbox.e2b import E2BSandboxProvider, RetryPolicy
from hyperloom.sandbox.socket import (
    CreateOptions,
    Role,
    Sandbox,
    SandboxInfo,
    SandboxQuotaExceeded,
)
from hyperloom.sandbox.tests.e2b_standin import ENVD_ENV, StandIn, StandInTemplate, unavailable_reason
from hyperloom_multibranch.contracts.toolbox import RequestRejected
from hyperloom_multibranch.toolbox.hosted_leases import (
    LIFETIME_MARGIN_SEC,
    DevSession,
    GrantLimits,
    HostedBranchLeases,
    LeaseTuning,
    lease_shortfall,
)

#: The ``dev`` templates by card count; the names are opaque, the cards are the keys.
_BY_CARDS = {1: "run-dev-a1", 2: "run-dev-b7", 4: "run-dev-c3", 8: "run-dev-d0"}
_NAMES = tuple(_BY_CARDS.values())
_RETRY = RetryPolicy(budget_sec=3.0, first_delay_sec=0.02, max_delay_sec=0.1)
#: Quick enough for a test, slow enough that the second attempt is not the first.
_FAST = LeaseTuning(wait_sec=20.0, first_backoff_sec=0.02, max_backoff_sec=0.05)


class _Recorder:
    """A provider that remembers the metadata of each create it was asked for, and how long it was told to wait."""

    name = "recorder"

    def __init__(self, inner: E2BSandboxProvider) -> None:
        self._inner = inner
        self.creates: list[tuple[str, Mapping[str, str]]] = []
        self.waits: list[float] = []
        self.refused = 0

    def create(
        self,
        template: str,
        *,
        role: Role,
        timeout_sec: int,
        metadata: Mapping[str, str],
        options: CreateOptions = CreateOptions(),
    ) -> Sandbox:
        self.creates.append((template, dict(metadata)))
        self.waits.append(options.wait_sec)
        try:
            return self._inner.create(template, role=role, timeout_sec=timeout_sec, metadata=metadata, options=options)
        except SandboxQuotaExceeded:
            self.refused += 1
            raise

    def connect(self, sandbox_id: str, *, role: Role) -> Sandbox:
        return self._inner.connect(sandbox_id, role=role)

    def find(self, metadata: Mapping[str, str], *, role: Role) -> list[SandboxInfo]:
        return self._inner.find(metadata, role=role)


@dataclass
class Hosted:
    standin: StandIn
    provider: _Recorder
    leases: HostedBranchLeases

    def running(self) -> list[str]:
        return [info.sandbox_id for info in self.provider.find({}, role="dev")]


Make = Callable[..., Hosted]


@pytest.fixture
def make(tmp_path: Path) -> Iterator[Make]:
    """``make(gpus=8, tp=2, sandboxes=8, quota=None, tuning=..., templates=..., retry=..., runtime=600)``: leases on a fresh
    stand-in whose ``dev`` role holds at most ``quota`` live sandboxes."""
    reason = unavailable_reason(os.environ.get(ENVD_ENV))
    if reason is not None:
        pytest.skip(reason)
    stack = ExitStack()
    made: list[Hosted] = []

    def build(
        gpus: int = 8,
        tp: int = 2,
        sandboxes: int = 8,
        quota: int | None = None,
        tuning: LeaseTuning = _FAST,
        templates: Mapping[int, str] | None = None,
        retry: RetryPolicy = _RETRY,
        runtime: int = 600,
    ) -> Hosted:
        workdir = tmp_path / f"standin-{len(made)}"
        workdir.mkdir()
        known = [StandInTemplate(name, "dev") for name in _NAMES]
        caps = {} if quota is None else {"dev": quota}
        standin = stack.enter_context(StandIn(Path(os.environ[ENVD_ENV]), workdir, known, max_sandboxes=caps))
        provider = _Recorder(
            E2BSandboxProvider(standin.keys, api_url=standin.api_url, sandbox_url=standin.sandbox_url, retry=retry)
        )
        session = DevSession("run-1", tp, templates or _BY_CARDS)
        leases = HostedBranchLeases(provider, GrantLimits(sandboxes, gpus, 400.0, runtime), session, tuning)
        made.append(Hosted(standin, provider, leases))
        return made[-1]

    yield build
    for hosted in reversed(made):
        hosted.leases.close()
    stack.close()


# -- what a lease is -------------------------------------------------------------------------------------------------


# -- accounting ------------------------------------------------------------------------------------------------------


# -- a full quota ----------------------------------------------------------------------------------------------------


# -- how long a lease waits ------------------------------------------------------------------------------------------


# -- every exit path -------------------------------------------------------------------------------------------------


# -- the pieces ------------------------------------------------------------------------------------------------------


def test_a_sandbox_lives_its_holders_term_and_a_margin_within_the_grants_runtime() -> None:
    leases = HostedBranchLeases(object(), GrantLimits(4, 8, 10.0, 7200), DevSession("run-1", 2, _BY_CARDS))  # type: ignore[arg-type]
    assert leases.lifetime_sec(None) == 7200 - LIFETIME_MARGIN_SEC
    assert leases.lifetime_sec(1799.5) == 1800 + LIFETIME_MARGIN_SEC
    assert leases.lifetime_sec(6 * 3600) == 7200 - LIFETIME_MARGIN_SEC


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("sandboxes", [1, 2, 3])
def test_the_shortfall_of_a_grant_is_what_refuses_its_first_lease(tp: int, sandboxes: int) -> None:
    """``lease_shortfall`` says a grant can admit a lease exactly where the leases themselves admit the first one."""
    for gpus in range(tp, 3 * tp + 1):
        grant = GrantLimits(sandboxes, gpus, 10.0, 7200)
        leases = HostedBranchLeases(object(), grant, DevSession("run-1", tp, _BY_CARDS))  # type: ignore[arg-type]
        shortfall = lease_shortfall(grant, tp)
        try:
            leases._promise("b1", tp)
        except RequestRejected as refused:
            assert refused.code == "lease_leaves_no_measurement"
            assert shortfall is not None, (gpus, sandboxes, tp)
        else:
            assert shortfall is None, (gpus, sandboxes, tp, shortfall)
        assert (shortfall is None) == (gpus >= 2 * tp and sandboxes >= 2)


def test_the_session_needs_a_template_of_its_own_card_count_and_a_run() -> None:
    with pytest.raises(ValueError, match="no dev template has the session's 4 cards"):
        DevSession("run-1", 4, {1: "a", 2: "b"})
    with pytest.raises(ValueError, match="run id"):
        DevSession("", 1, {1: "a"})
    assert DevSession("run-1", 2, {1: "a", 2: "b"}).template == "b"
