# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A hosted run does not run in legs, whatever its environment says of one.

A session told when its leg is over hands itself over one CLOSE grace before that time and its process exits 75:
the next job of the chain carries it on with ``run --resume``. A hosted run has no next job. Its host starts it
again when it was cut, and takes an exit it calls final as the run's end, so a hosted run that took a leg's time
would end for good with its session handed over to nobody. A grant's runtime is not what keeps it from that: a
host may state none, as for a run measured on its container's cards.

The session here is a real one, on the stage of ``test_skeleton``, with what the hosted entry gave its host: the
test reads how the run ended from the ``exit.json`` its host reads.
"""

from __future__ import annotations

import functools
import logging
import math
from pathlib import Path

import pytest

from hyperloom.cli import session as cli
from hyperloom.scheduling import leg_lock
from hyperloom.scheduling.budget import LEG_UNTIL_ENV
from hyperloom.scheduling.session_types import SessionHost, SessionOutcome
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.session.layout import SessionLayout
from hyperloom.tests import test_skeleton
from hyperloom.tests.test_cli import (  # noqa: F401 - fixtures of the hosted entry
    LOCAL,
    SANDBOX_INPUTS,
    Host,
    agent_binaries,
    bubblewrap,
    eight_cards,
    host,
    isolated_launches,
    operator_env,
    ready_environment,
)
from hyperloom.tests.test_skeleton import START, Stage, _stage

#: When the leg the environment speaks of is over: well inside the session's budget, on the stage's clock.
LEG_END = START + 1000.0


class _Staged:
    """The session of a hosted run, put on a stage: what the entry told its host, and whether the session's lock
    was held while it ran."""

    def __init__(self, tmp_path: Path) -> None:
        self._tmp_path = tmp_path
        self.stage: Stage | None = None
        self.hand_offs: list[float] = []
        self.held: list[bool] = []

    def create(self, *_: object) -> SessionLayout:
        """In place of ``create_session``: the stage's session directory, in the host's workspace."""
        self.stage = _stage(self._tmp_path)
        return self.stage.layout

    def session(self, settings: object, peer_factory: object, session_host: SessionHost, services: object) -> _Staged:
        """In place of ``Session``: the stage's own, told the leg's time the entry gave ``session_host``."""
        self.hand_offs.append(session_host.hand_off)
        return self

    async def run(self, cap: object) -> SessionOutcome:
        assert self.stage is not None
        self.held.append(self.stage.layout.final_only_lock.exists())
        with pytest.MonkeyPatch.context() as patch:
            host_of_the_leg = functools.partial(SessionHost, hand_off=self.hand_offs[-1])
            patch.setattr(test_skeleton, "SessionHost", host_of_the_leg)
            return await self.stage.run()


@pytest.mark.usefixtures("ready_environment", "agent_binaries")
def test_a_hosted_run_whose_host_states_no_grant_takes_no_leg_s_time_and_is_not_handed_over(
    host: Host, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("HYPERLOOM_GRANT_LIMITS", *SANDBOX_INPUTS):
        monkeypatch.delenv(name)
    host.spec(**LOCAL)
    monkeypatch.setenv(LEG_UNTIL_ENV, str(LEG_END))
    monkeypatch.setenv(leg_lock.LEG_ENV, "job-1041")
    staged = _Staged(tmp_path)
    monkeypatch.setattr(cli, "create_session", staged.create)
    monkeypatch.setattr(cli, "Session", staged.session)
    handlers = list(logging.getLogger().handlers)

    try:
        code = cli.main(["hosted", "run"])
    finally:  # the session's own log, which the session adds as it is created
        for handler in set(logging.getLogger().handlers) - set(handlers):
            logging.getLogger().removeHandler(handler)
            handler.close()

    ended = SessionStopReason.TIME_EXHAUSTED.value  # the session's own end, past the time the environment names
    assert code == 0, "not 75: the session was not handed over"
    assert host.exit_document() == {"final": True, "returncode": 0, "stop_reason": ended}
    assert staged.stage is not None and staged.stage.time.now() > LEG_END
    assert staged.hand_offs == [math.inf], "the session was told no leg's time"
    assert staged.held == [False], "and held no lock, as a session's first leg does"
