# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Component mode: what a config says of the mode, and the module's small readers and writers.

A part of ``arbor.component`` (``arbor/component.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import itertools
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from arbor import rawline

from arbor.component_parts.names import (
    CLOCK_FILE,
    COMPONENT,
    HOST,
    KEEPS,
    KEEPS_CAMPAIGN,
    KEEPS_HOST,
    KEEP_CHECKS,
    KEEP_CHECKS_KEY,
    LAUNCHER_HOST,
    MODES,
    NO_DEADLINE,
    STANDALONE,
    STATE_FILE,
    _CONFIG_ATTR,
    _SESSION_FILE,
)


def log(msg: str) -> None:
    print(f"[arbor] component: {msg}", flush=True)


def _raw_log(msg: str, prefix: str = "component: ", exc_info: BaseException | None = None) -> None:
    """``log`` for a signal handler and for the watchdog's last step: one os.write, never print and never a
    logger (arbor/rawline.py says why). With ``exc_info``, the line ends with where that error came from."""
    rawline.write(msg, prefix, exc_info)


def iso(epoch: float | None) -> str | None:
    """An epoch as ISO 8601 UTC with a Z, to the second."""
    if epoch is None:
        return None
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_tmp_ids = itertools.count()


def _write_json(path: Path, doc: dict) -> None:
    """Atomically: a temp file beside it, then a rename. A host polls these files.

    Each write has its own temp name: the SIGTERM handler may write a file while the
    code it interrupted, on the same thread, is half-way through writing it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{next(_tmp_ids)}.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, path)


def _read_json(path: Path) -> dict | None:
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


# ── the switch ─────────────────────────────────────────────────────────────────

def mode_of(config) -> str:
    """The mode a config (or a Campaign) names, lower-case; standalone when it names none."""
    config = getattr(config, _CONFIG_ATTR, config) or {}
    return str(config.get("mode") or STANDALONE).strip().lower()


def is_component(config) -> bool:
    """True for a config, or a Campaign, in component mode. An unknown mode is not."""
    return mode_of(config) == COMPONENT


def server_on_host(config) -> bool:
    """Whether the server Arbor serves is its own process on this host (``"docker_container": "@host"``): started
    in its own process group, with its PID file and log under the session, and without the GPU masks, which the
    host owns. Otherwise it runs in the container the config names, reached with ``docker exec``.

    Where a server runs is not a question of who drives the run: a host's run may name a container too
    (``arbor.host`` 2.33), and then this is false while :func:`is_component` is true. A call that only cares about
    the PID file, the log, the masks or the container asks this one."""
    raw = getattr(config, _CONFIG_ATTR, config) or {}
    return is_component(config) and (raw.get("docker_container") or HOST) == HOST


def block(config) -> dict:
    config = getattr(config, _CONFIG_ATTR, config) or {}
    b = config.get("component")
    return b if isinstance(b, dict) else {}


def critic_required(config) -> bool:
    """Whether a KEEP needs its critic's review to land: always in a standalone run, and under a host unless its
    block says ``"critic": "advisory"`` (``CRITIC``)."""
    return not is_component(config) or block(config).get("critic") != "advisory"


def keeps_by(config) -> str:
    """Who owns the run's KEEPs (``KEEPS``): the campaign in a standalone run, and under a host whose block says
    ``"keeps": "campaign"``; else the host."""
    if not is_component(config):
        return KEEPS_CAMPAIGN
    said = block(config).get("keeps")
    return said if said in KEEPS else KEEPS_HOST


def host_gates(config) -> bool:
    """Whether a host gates and merges every KEEP of this run itself (``keeps_by`` is the host). What follows it
    is ``KEEPS_SITES``. A question about who owns the result, not about who drives the run (``is_component``) or
    where its server is (``server_on_host``)."""
    return keeps_by(config) == KEEPS_HOST


def no_deadline(config) -> bool:
    """Whether a host's run says it has no deadline (``"deadline": "none"``, ``NO_DEADLINE``)."""
    said = block(config).get("deadline")
    return is_component(config) and isinstance(said, str) and said.strip().lower() == NO_DEADLINE


def keep_checks(config) -> dict[str, bool]:
    """Which of the two checks on every KEEP this run makes (``KEEP_CHECKS``): each under a host unless the
    config's ``keep_checks`` turns it off; neither in a standalone run. A value that does not read
    (``keep_checks_errors`` refuses it) turns nothing off."""
    raw = getattr(config, _CONFIG_ATTR, config) or {}
    said = raw.get(KEEP_CHECKS_KEY)
    on = is_component(config) and said is not False
    named = said if isinstance(said, dict) else {}
    return {name: bool(on and named.get(name) is not False) for name in KEEP_CHECKS}


def keep_checks_errors(config) -> list[str]:
    """Why the config's ``keep_checks`` is refused: it is ``false`` (both off), or an object that gives one of
    ``KEEP_CHECKS`` as true or false. In either mode: a wrong value is wrong where the key is not read too."""
    raw = getattr(config, _CONFIG_ATTR, config) or {}
    if KEEP_CHECKS_KEY not in raw or raw[KEEP_CHECKS_KEY] is False:
        return []
    said = raw[KEEP_CHECKS_KEY]
    shape = (f"{KEEP_CHECKS_KEY} is false (neither check on a KEEP runs) or an object that turns one off, such "
             f"as {{\"short_prompts\": false}} ({', '.join(KEEP_CHECKS)})")
    if not isinstance(said, dict):
        return [f"config: {shape}: {said!r}"]
    return [f"config: {KEEP_CHECKS_KEY}.{name} is {'not a check' if name not in KEEP_CHECKS else 'true or false'}"
            f" ({shape}): {value!r}" for name, value in said.items()
            if name not in KEEP_CHECKS or not isinstance(value, bool)]


def may_change_hands(config, session_dir, recorded: str) -> bool:
    """Whether a session recorded in ``recorded`` mode may be continued by this config's run, whose mode is the
    other one. It may when the campaign owned its KEEPs before and owns them after: a standalone session taken up
    by a host's run whose block says ``"keeps": "campaign"`` (Arbor's launcher), and such a host's session
    taken up by a standalone run. A session a gating host started stays that host's: its KEEPs were the host's
    to merge. What the session's last host run said is in ``component.json`` (``keeps``; a record from before the
    key is the launcher's when its host is ``LAUNCHER_HOST``)."""
    now = mode_of(config)
    if recorded == STANDALONE and now == COMPONENT:
        return keeps_by(config) == KEEPS_CAMPAIGN
    if recorded == COMPONENT and now == STANDALONE:
        rec = _read_json(Path(session_dir) / STATE_FILE) or {}
        return rec.get("keeps") == KEEPS_CAMPAIGN or (rec.get("keeps") is None
                                                    and rec.get("host") == LAUNCHER_HOST)
    return False


def changing_from(config, session_dir) -> str | None:
    """The mode the session was last run in, when this config's run would take it over from the other mode
    (``may_change_hands``); None for a new session, for one that stays in its mode, and for one that may not
    change (the start refuses that)."""
    if not session_dir:
        return None
    recorded = (_read_json(Path(session_dir) / _SESSION_FILE) or {}).get("mode")
    if not isinstance(recorded, str) or recorded not in MODES or recorded == mode_of(config):
        return None
    return recorded if may_change_hands(config, session_dir, recorded) else None


def spent_s(session_dir) -> float | None:
    """The Arbor time a standalone session has spent, in seconds (``CLOCK_FILE``); None for a session that has no
    such record (a new one, or one a host has always run: its time is the host's deadline)."""
    try:
        return max(0.0, float(json.loads((Path(session_dir) / CLOCK_FILE).read_text()).get("spent_s")))
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def session_root(config) -> Path:
    """The session directory a config names, as load_campaign resolves it."""
    config = getattr(config, _CONFIG_ATTR, config) or {}
    return Path(os.path.expandvars(os.path.expanduser(config.get("session_root", ""))))
