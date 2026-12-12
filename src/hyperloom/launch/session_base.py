# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session's frozen base launch, ``base_launch.json``: the one writer and the one reader of it.

A fresh launch resolves the base once and freezes it here; every later read, a resume's included, takes it from this
file and never resolves it again. Every round's server starts from the base: its argv sits below the round's own args
(last wins) and its environment below the round's envs. The file must be the one the freeze recorded by digest in
``base_launch.digest`` beside it; a session that froze no base (a scriptable workload) starts from nothing. A round
runs the client this install stages, which is keyed by the InferenceX pin, so a base whose client names another commit
is refused rather than measured with one client and signed with the other.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from hyperloom.common.env_safety import redact_secret_values
from hyperloom.common.session_files import shared_options
from hyperloom.common.url_userinfo import strip_url_userinfo
from hyperloom.common.workspace import session_dir
from hyperloom.launch.server_args import server_arg_groups
from hyperloom.launch.server_pins import ServerPins
from hyperloom_common.io import atomic_write_json, atomic_write_text
from inference_suite import INFERENCEX_CLIENT_COMMIT, runner_owned
from inference_suite.argv import canonical_flag_name
from inference_suite.contracts import BaseLaunch, RunnerOwned, SourceKind

BASE_LAUNCH_FILE = "base_launch.json"
#: Holds the digest of the base the session froze, so a file that is another base, or gone, is told from the frozen one.
BASE_LAUNCH_DIGEST_FILE = "base_launch.digest"
#: The parts of the frozen base a session breakdown reports: where it was resolved from (with the sha256 of each file
#: read), the image it named and the topology it runs at. Its args and env stay in the file.
BASE_LAUNCH_METADATA_KEYS = ("source", "image", "topology")


def base_launch_path(session: Path) -> Path:
    return Path(session) / BASE_LAUNCH_FILE


def read_base_launch(session: Path) -> BaseLaunch | None:
    """The session's frozen base, or ``None`` for a session that froze none (a scriptable or AgentX workload)."""
    try:
        text = base_launch_path(session).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    return BaseLaunch.from_document(json.loads(text))


def base_launch_metadata(session: Path) -> dict[str, Any] | None:
    """The :data:`BASE_LAUNCH_METADATA_KEYS` of the base frozen in ``session``, or ``None`` when it froze none.

    Every location in ``source`` is reported without a URL's userinfo or a recognizable credential value, and an
    operator's file (``user_file``) without a URL's query and fragment too: it is recorded as given and may be a signed
    URL, whose signature carries no credential-like name. A recipe source's query names the point it read, and stays.

    Raises:
        OSError: The file exists and cannot be read.
        ValueError: It is no base launch, or fails its digest check (which covers what the base launches, not
            ``source`` or ``image``).
    """
    base = read_base_launch(session)
    if base is None:
        return None
    document = base.to_document()
    found = {key: document[key] for key in BASE_LAUNCH_METADATA_KEYS}
    found["source"] = _redacted_source(found["source"])
    return found


#: The ``source`` fields that name a location: a repository, a file, a variant or an API response.
_SOURCE_LOCATIONS = ("repo", "path", "entry", "locator")


def _without_query(location: str) -> str:
    try:
        parts = urlsplit(location)
    except ValueError:
        return location
    if not (parts.scheme and parts.netloc):
        return location
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _redacted_location(location: Any, *, drop_query: bool) -> Any:
    if not isinstance(location, str):
        return location
    redacted = redact_secret_values(strip_url_userinfo(location))
    return _without_query(redacted) if drop_query else redacted


def _redacted_source(source: Any) -> Any:
    if not isinstance(source, dict):
        return source
    drop_query = source.get("kind") == SourceKind.USER_FILE.value
    redacted = {
        key: _redacted_location(value, drop_query=drop_query) if key in _SOURCE_LOCATIONS else value
        for key, value in source.items()
    }
    files = source.get("files")
    if isinstance(files, dict):
        redacted["files"] = {_redacted_location(path, drop_query=drop_query): sha256 for path, sha256 in files.items()}
    return redacted


class BaseLaunchMismatch(RuntimeError):
    """``base_launch.json`` is not the base the session recorded, the session recorded none as this release does, or
    its client is off the InferenceX pin."""


@dataclass(frozen=True)
class ServerBase:
    """The server half of the base, its golden layer last: argv as one string and the environment a launch may set.

    A redacted value is a credential the runner fills from its host and stays in ``base_launch.json``; every other
    setting is served as the base holds it, which the freeze already held to what a launch may take from a source.
    """

    args: str = ""
    env: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))


def server_argv(base: BaseLaunch) -> tuple[str, ...]:
    """The server argv of ``base`` word by word, its golden layer last."""
    golden = base.golden_al
    return (*base.args, *golden.args) if golden is not None else base.args


def server_base(base: BaseLaunch) -> ServerBase:
    """The server half of ``base`` as a launch is seeded with: its argv and its environment but the redacted values."""
    return _seeded(base, base.args, base.env)


def server_base_at(base: BaseLaunch, conc: int, pins: ServerPins = ServerPins()) -> ServerBase:
    """The server half a point of ``base``'s arm at ``conc`` is seeded with: the source's own launch at ``conc``, else
    at the nearest higher concurrency it publishes (a launch tuned for more concurrency serves less), else at its
    highest, under ``base``'s golden layer; ``base``'s own for a base whose source publishes no launch per concurrency.
    The session's ``pins``, taken from ``base``'s own launch, are held in the source's (:meth:`ServerPins.hold`).
    """
    launches = sorted(base.point.source_launches, key=lambda launch: launch.conc)
    if not launches:
        return server_base(base)
    launch = next((each for each in launches if each.conc >= conc), launches[-1])
    if not pins:
        return _seeded(base, launch.args, launch.env)
    golden = () if base.golden_al is None else base.golden_al.args
    return _seeded(base, pins.hold(launch.args, golden, base.framework), launch.env)


def launch_change(base: BaseLaunch, args: str, env: Mapping[str, str], removes: Sequence[str]) -> ServerBase:
    """What ``args`` and ``env``, laid over ``base``'s own launch after ``removes``, change of it: a flag or variable
    they set to the value that launch already has is left out, so a point seeded at another concurrency keeps the
    source's value there; a flag ``removes`` names stays, as it is what puts the flag back. Args that do not open with
    a flag are taken whole."""
    own = server_base(base)
    changed_env = MappingProxyType({name: value for name, value in env.items() if own.env.get(name) != value})
    if args.split() and not args.split()[0].startswith("-"):
        return ServerBase(args, changed_env)
    had = server_arg_groups(own.args)
    removed = {canonical_flag_name(spec.split()[0].partition("=")[0]) for spec in removes if spec.split()}
    kept = [
        " ".join(tokens)
        for name, tokens in server_arg_groups(args).items()
        if name in removed or had.get(name) != tokens
    ]
    return ServerBase(" ".join(kept), changed_env)


def _seeded(base: BaseLaunch, args: tuple[str, ...], env: Mapping[str, object]) -> ServerBase:
    golden = base.golden_al
    argv = (*args, *golden.args) if golden is not None else args
    layers = {**env, **golden.env} if golden is not None else env
    kept = {name: value for name, value in layers.items() if isinstance(value, str)}
    return ServerBase(args=" ".join(argv), env=MappingProxyType(kept))


@dataclass(frozen=True)
class FrozenBase:
    """The session's base launch and the file it is frozen in, which a suite config names by path and digest."""

    path: Path
    launch: BaseLaunch


def frozen_session_base() -> FrozenBase | None:
    """The current session's frozen base, ``None`` when it froze none.

    Raises:
        BaseLaunchMismatch: The file and the digest the session recorded disagree, or the base's client is off the
            InferenceX pin.
    """
    return frozen_base(session_dir())


def frozen_base(session: Path) -> FrozenBase | None:
    """The frozen base of the session at ``session``, ``None`` when it froze none.

    Raises:
        BaseLaunchMismatch: The file and the digest the session recorded disagree, or the base's client is off the
            InferenceX pin.
    """
    recorded = _recorded_digest(session)
    base = read_base_launch(session)
    found = base.digest() if base is not None else ""
    if base is not None and not recorded:
        raise BaseLaunchMismatch(
            f"{base_launch_path(session)} has digest {found} but the session recorded (none) in "
            f"{BASE_LAUNCH_DIGEST_FILE}: another Hyperloom release or tree wrote this session, or the file was removed. A "
            "session is continued only by the tree that wrote it: finish it under that tree, or start a new one"
        )
    if found != recorded:
        raise BaseLaunchMismatch(
            f"{base_launch_path(session)} has digest {found or '(no file)'} but the session recorded "
            f"{recorded or '(none)'}; the session's base launch changed after it was frozen"
        )
    if base is not None and base.client is not None and base.client.commit != INFERENCEX_CLIENT_COMMIT:
        raise BaseLaunchMismatch(
            f"{base_launch_path(session)} was frozen with the InferenceX client at {base.client.commit}, but this "
            f"install pins {INFERENCEX_CLIENT_COMMIT}; start a new session to measure with the pinned client"
        )
    return None if base is None else FrozenBase(base_launch_path(session), base)


def _recorded_digest(session: Path) -> str:
    try:
        return (Path(session) / BASE_LAUNCH_DIGEST_FILE).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


def freeze_base(session: Path, base: BaseLaunch) -> FrozenBase:
    """Freeze ``base`` as the base of the session at ``session``: its ``base_launch.json``, ``664`` below shared
    storage unless it holds a credential, and its digest beside it, so :func:`frozen_base` reads it back."""
    path = base_launch_path(session)
    document = base.to_document()
    digest = base.digest()
    # shared: a later leg of the session may be another account; the digest first, so a freeze cut short leaves a
    # recorded base with no file rather than a file the session never recorded
    atomic_write_text(Path(session) / BASE_LAUNCH_DIGEST_FILE, f"{digest}\n", options=shared_options(digest))
    atomic_write_json(path, document, options=shared_options(document))
    return FrozenBase(path, base)


def session_cards(session: Path, tp: int) -> int:
    """The GPUs a launch at ``tp`` of the session at ``session`` occupies: its frozen base's cards, ``tp`` when it
    froze none.

    Raises:
        BaseLaunchMismatch: As :func:`frozen_base`.
    """
    frozen = frozen_base(session)
    return tp if frozen is None else frozen.launch.cards


def session_runner_owned(session: Path) -> RunnerOwned:
    """What the runner sets on every round of the session at ``session``, nothing when it froze no base.

    Raises:
        BaseLaunchMismatch: As :func:`frozen_base`.
    """
    frozen = frozen_base(session)
    return RunnerOwned() if frozen is None else runner_owned(frozen.launch)


def session_server_base() -> ServerBase:
    """The current session's server base; raises :class:`BaseLaunchMismatch` as :func:`frozen_base` does."""
    frozen = frozen_session_base()
    return ServerBase() if frozen is None else server_base(frozen.launch)


__all__ = [
    "BASE_LAUNCH_DIGEST_FILE",
    "BASE_LAUNCH_FILE",
    "BASE_LAUNCH_METADATA_KEYS",
    "BaseLaunchMismatch",
    "FrozenBase",
    "ServerBase",
    "base_launch_metadata",
    "base_launch_path",
    "freeze_base",
    "frozen_base",
    "frozen_session_base",
    "launch_change",
    "read_base_launch",
    "server_argv",
    "server_base",
    "server_base_at",
    "session_cards",
    "session_runner_owned",
    "session_server_base",
]
