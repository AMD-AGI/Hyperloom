# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Keep a test of an agent launch off the host's bubblewrap, for the agent runtime's tests and the session's."""

from __future__ import annotations


def isolate_agent_isolation(monkeypatch) -> None:
    """Launch every specialist, and announce at start-up, as on a host without bubblewrap, unless a test picks a tier
    itself; each test starts with nothing said or counted for the session report.

    The tests of the launch paths run fake CLIs that read and write where a sandbox would not let them, so where
    bubblewrap works (CI installs it) they would run sandboxed. The account tier and the refusals are unchanged.
    """
    import functools

    from hyperloom.common.isolation.bwrap import BwrapProbe
    from hyperloom.common.isolation import agent_isolation
    from hyperloom.agent_runtime import launch_env

    absent = BwrapProbe(None, None, ("bubblewrap: not found on PATH",))

    def without_bwrap(decide):
        """``decide`` as the module runs it, with its ``bwrap_probe`` finding no bubblewrap while it does."""

        @functools.wraps(decide)
        def decided(*args, **kwargs):
            probe = agent_isolation.bwrap_probe
            agent_isolation.bwrap_probe = lambda *_args: absent
            try:
                return decide(*args, **kwargs)
            finally:
                agent_isolation.bwrap_probe = probe

        return decided

    monkeypatch.setattr(launch_env, "choose_agent_isolation", without_bwrap(agent_isolation.choose_agent_isolation))
    monkeypatch.setattr(
        agent_isolation, "announce_agent_isolation", without_bwrap(agent_isolation.announce_agent_isolation)
    )
    monkeypatch.setattr(agent_isolation, "_STATE", agent_isolation._Process())
