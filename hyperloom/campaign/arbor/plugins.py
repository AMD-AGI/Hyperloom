# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Points: the named places in a campaign where code outside Arbor's core takes part, and the plugins that do.

A **point** is declared here, in ``POINTS``: its name, its grade, and what a function registered there is given. A
plugin cannot make one. The three grades:

  - **listen**: the function is told after the fact. What it returns is ignored, and what it raises is journaled
    and goes no further.
  - **hold**: the function answers before a step goes on (a check a start must pass).
  - **replace**: the function does a step in core's place.

Every lifecycle event (arbor/lifecycle/__init__.py ``EVENTS``) is a listen point. No point of the other two grades is declared
yet: each arrives with the code that calls it and its first user.

A **plugin** is a Python module with one object in it, ``PLUGIN``, a ``Plugin``: a name, a version, and for
each point it uses the grade, the key where the point has keys, and the function::

    from arbor.plugins import Plugin

    PLUGIN = Plugin("keep-counter", version="0.1")

    @PLUGIN.listen("keep")
    def count(event): ...

Importing the module must do nothing else: Arbor imports it at a start and at a check.

A campaign's config names its plugins (``plugins``): each entry is a module's import path, or ``{"module":
path, "options": {...}}``. Nothing is switched on by being installed. A start is refused for an entry that is
malformed, a module that does not import or holds no ``PLUGIN``, a point that does not exist, a grade its point does not
allow, a key on a point without keys (or none on a point with them), two plugins of one name, and a replace point
(or one key of a keyed one) taken twice: which code ran a step must not depend on an order nobody chose.

What the session keeps: each start's make-up (arbor/lifecycle/makeup.py) lists the campaign's plugins with a hash of their
files, and the journal has one ``plugin`` entry for each listener told.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import logging
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from arbor import lifecycle

log = logging.getLogger(__name__)

#: The campaign config's key, and the one object a plugin's module holds.
KEY = "plugins"
OBJECT = "PLUGIN"
#: The key's first name, before any release. A config that still says it is refused: read as an unknown key, the
#: campaign would run without the code it names, and nothing would say so.
OLD_KEY = "extensions"

LISTEN, HOLD, REPLACE = "listen", "hold", "replace"
GRADES = (LISTEN, HOLD, REPLACE)

#: The journal's kind for a listener that was told (arbor/lifecycle/__init__.py ``record``), and its two statuses.
JOURNAL_KIND = "plugin"
TOLD, FAILED = "told", "failed"


@dataclass(frozen=True)
class Point:
    """One place code may take part: ``keyed`` points take one function a key, the others one in all (replace) or any
    number (listen, hold). ``version`` is the version of what its function is given and returns (``says``)."""

    name: str
    grade: str
    keyed: bool = False
    version: int = 1
    says: str = ""


#: What a listener at a lifecycle event is given.
EVENT_SAYS = (
    "one argument, a dict: the event's journal entry (arbor/lifecycle/__init__.py: `seq`, `at`, `name`, "
    "`iteration` and the event's own fields), with `session`, the session's directory. Its return is "
    "ignored"
)

#: Every point there is. A plugin that names another is refused.
POINTS: dict[str, Point] = {name: Point(name, LISTEN, says=EVENT_SAYS) for name in lifecycle.EVENT_NAMES}


@dataclass(frozen=True)
class Use:
    """One thing a plugin does: ``function`` at ``point``, in ``grade``, under ``key`` where the point has keys."""

    point: str
    grade: str
    function: object
    key: str | None = None


class Plugin:
    """What a plugin's module declares: its ``name``, its ``version`` and its ``uses``. ``options`` is the
    campaign config's block for it, set when the campaign's plugins are loaded ({} when it gives none)."""

    def __init__(self, name: str, version: str = "0"):
        self.name, self.version = str(name), str(version)
        self.uses: list[Use] = []
        self.options: dict = {}

    def _at(self, grade: str, point: str, key: str | None):
        def register(function):
            self.uses.append(Use(str(point), grade, function, None if key is None else str(key)))
            return function

        return register

    def listen(self, point: str):
        """Register the decorated function as a listener at ``point``."""
        return self._at(LISTEN, point, None)

    def hold(self, point: str):
        """Register the decorated function as a check at ``point``."""
        return self._at(HOLD, point, None)

    def replace(self, point: str, key: str | None = None):
        """Register the decorated function in core's place at ``point`` (under ``key`` on a keyed point)."""
        return self._at(REPLACE, point, key)


@dataclass
class Active:
    """A plugin a campaign loaded: its config entry (``module``, ``options``) and its ``plugin``."""

    module: str
    options: dict
    plugin: Plugin
    files: list[str] = field(default_factory=list)
    sha256: str | None = None

    def record(self) -> dict:
        """What a start's make-up says of it (arbor/lifecycle/makeup.py ``FIELDS``)."""
        return {
            "name": self.plugin.name,
            "version": self.plugin.version,
            "module": self.module,
            "points": [{"point": u.point, "grade": u.grade, "key": u.key} for u in self.plugin.uses],
            "files": len(self.files),
            "sha256": self.sha256,
        }


@dataclass
class Loaded:
    """A campaign's plugins, in the config's order, and why a start with them is refused (``refused``)."""

    plugins: list[Active] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)

    def listeners(self, point: str) -> list[tuple[Active, object]]:
        """The functions listening at ``point``, each with its plugin, in the config's order."""
        return [(a, u.function) for a in self.plugins for u in a.plugin.uses if u.grade == LISTEN and u.point == point]

    def records(self) -> list[dict]:
        return [a.record() for a in self.plugins]


def entries(config: dict | None) -> tuple[list[tuple[str, dict]], list[str]]:
    """The config's plugins as (module, options) in its order, and what is wrong with the key."""
    old = (
        [f"`{OLD_KEY}` is `{KEY}` now: rename the key (the campaign would run without what it names)"]
        if OLD_KEY in (config or {})
        else []
    )
    named = (config or {}).get(KEY)
    if named is None:
        return [], old
    if not isinstance(named, list):
        return [], old + [
            f'`{KEY}` must be a list of module paths (or of {{"module": path, "options": '
            f"{{...}}}}), not {type(named).__name__}"
        ]
    found: list[tuple[str, dict]] = []
    wrong: list[str] = list(old)
    for i, entry in enumerate(named):
        module, options = (
            (entry, {})
            if isinstance(entry, str)
            else ((entry.get("module"), entry.get("options", {})) if isinstance(entry, dict) else (None, None))
        )
        if not isinstance(module, str) or not module.strip() or not isinstance(options, dict):
            wrong.append(f'`{KEY}[{i}]` must be a module path, or {{"module": path, "options": {{...}}}}')
        elif isinstance(entry, dict) and set(entry) - {"module", "options"}:
            wrong.append(
                f"`{KEY}[{i}]` ({module}) has keys Arbor does not read: "
                f"{', '.join(sorted(set(entry) - {'module', 'options'}))}"
            )
        else:
            found.append((module.strip(), options))
    return found, wrong


def _files(module) -> list[Path]:
    """The files a plugin is: its module's source, or every ``.py`` of its package."""
    origin = getattr(module, "__file__", None)
    if not origin:
        return []
    path = Path(origin)
    if getattr(module, "__path__", None):
        return sorted(p for p in path.parent.rglob("*.py") if p.is_file())
    return [path]


def digest(paths: list[Path]) -> str | None:
    """One sha256 over the files' names and content, None when there are none or one cannot be read."""
    if not paths:
        return None
    root = paths[0].parent
    total = hashlib.sha256()
    try:
        for path in paths:
            total.update(str(path.relative_to(root)).replace("\\", "/").encode() + b"\0")
            total.update(hashlib.sha256(path.read_bytes()).digest())
    except (OSError, ValueError):
        return None
    return total.hexdigest()


def _use_problems(module: str, plugin: Plugin, table: dict[str, Point]) -> list[str]:
    wrong: list[str] = []
    for use in plugin.uses:
        point = table.get(use.point)
        where = f"plugin {plugin.name} ({module})"
        if point is None:
            wrong.append(
                f"{where} names the point `{use.point}`, which this Arbor does not have "
                f"(`python3 -m arbor version --json` lists them under `plugin_points`)"
            )
        elif point.grade != use.grade:
            wrong.append(f"{where} would {use.grade} at `{use.point}`, which is a {point.grade} point")
        elif point.keyed and use.key is None:
            wrong.append(f"{where} gives no key at `{use.point}`, a keyed point")
        elif not point.keyed and use.key is not None:
            wrong.append(f"{where} gives the key `{use.key}` at `{use.point}`, which has no keys")
        elif not callable(use.function):
            wrong.append(f"{where} registers something at `{use.point}` that cannot be called")
    return wrong


def _hidden(text: str) -> str:
    """``text`` through the engine's redaction. A plugin that calls a service can raise with an address or a
    header in its words, and the line of its file that raised can hold them too."""
    from arbor import checkpoints

    return str(checkpoints.redact(text))


def _words(error: BaseException, limit: int) -> str:
    """An error's words as a refusal or the journal may hold them: redacted first, then cut to ``limit``."""
    return _hidden(str(error))[:limit]


def load(config: dict | None, table: dict[str, Point] | None = None) -> Loaded:
    """Import the config's plugins and hold them to the points (``table``, ``POINTS`` by default). It never
    raises: what is wrong is in ``refused``, and a plugin that is refused is not in ``plugins``."""
    table = POINTS if table is None else table
    found, refused = entries(config)
    out = Loaded(refused=list(refused))
    names: dict[str, str] = {}
    taken: dict[tuple[str, str | None], str] = {}
    for module, options in found:
        try:
            mod = importlib.import_module(module)
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - whatever an import raises, an exit too, refuses it
            log.debug("a plugin could not be imported: %s", _hidden(traceback.format_exc()))
            out.refused.append(f"plugin {module} cannot be imported: {type(exc).__name__}: {_words(exc, 200)}")
            continue
        plugin = getattr(mod, OBJECT, None)
        if not isinstance(plugin, Plugin):
            out.refused.append(f"plugin {module} holds no `{OBJECT}` (an arbor.plugins.Plugin)")
            continue
        wrong = _use_problems(module, plugin, table)
        if plugin.name in names:
            wrong.append(f"plugin {module} and plugin {names[plugin.name]} share the name `{plugin.name}`")
        for use in plugin.uses:
            slot = (use.point, use.key)
            if use.grade == REPLACE and not wrong:
                if slot in taken:
                    at = f"`{use.point}`" + (f" for `{use.key}`" if use.key is not None else "")
                    wrong.append(
                        f"plugin {plugin.name} ({module}) and plugin {taken[slot]} both replace {at}: one of them only"
                    )
                else:
                    taken[slot] = f"{plugin.name} ({module})"
        if wrong:
            out.refused += wrong
            continue
        names[plugin.name] = module
        plugin.options = dict(options)
        paths = _files(mod)
        out.plugins.append(Active(module, dict(options), plugin, [str(p) for p in paths], digest(paths)))
    return out


_CACHE: dict[str, Loaded] = {}


def of(config: dict | None) -> Loaded:
    """The config's plugins, loaded once a process for each distinct ``plugins`` value."""
    key = _key(config)
    if key not in _CACHE:
        _CACHE[key] = load(config)
    return _CACHE[key]


#: The config's ``plugins`` this process started with: those of the last config a start or a check asked the
#: refusals of. A start asks twice when a person reviews the campaign, before the review and for the reviewed
#: config, and the reviewed one is what runs. The loop reads the campaign's config again as it runs and asks
#: nothing; a plugin a changed config adds was checked by no start and is in no make-up, so it is not imported
#: and not told.
_STARTED: list[str] = []


def _key(config: dict | None) -> str:
    named, old = (config or {}).get(KEY), OLD_KEY in (config or {})  # the old key refuses, so it is in the key
    try:
        return json.dumps([named, old], sort_keys=True, default=str)
    except (TypeError, ValueError):
        return repr([named, old])


def refusals(config: dict | None) -> list[str]:
    """Why a start with the config's plugins is refused; [] when it names none or every one loads. Each call
    sets the set the process's events are told to (``_STARTED``): a start's last check is of the config that runs,
    which after a review is the reviewed one."""
    loaded = of(config)
    _STARTED[:] = [_key(config)]
    return list(loaded.refused)


def listing() -> list[dict]:
    """The points, as ``python3 -m arbor version --json`` lists them."""
    return [{"name": s.name, "grade": s.grade, "keyed": s.keyed, "version": s.version} for s in POINTS.values()]


def tell(config: dict | None, point: str, entry: dict, session_dir=None) -> int:
    """Tell the listeners at ``point`` of ``entry`` (the event's journal entry), in the config's order; how many
    were told. A listener runs in this process and is waited for; nothing bounds its time. One that raises, or
    exits (``sys.exit``, as a command's ``main()`` does), is journaled as failed and the next is told: nothing
    raised here reaches the session but a keyboard interrupt. Each is given a copy of its own, so what one changes
    reaches neither the next listener nor the entry.

    The listeners are those of the config the process started with (the last one ``refusals`` was asked of: the
    reviewed config, after a review), whatever ``config`` says now."""
    loaded = _CACHE[_STARTED[0]] if _STARTED and _STARTED[0] in _CACHE else of(config)
    if loaded.refused:  # a start with these was refused; a process that got here some other way tells nobody
        return 0
    told = 0
    for active, function in loaded.listeners(point):
        event = {**copy.deepcopy(entry or {}), "session": str(session_dir) if session_dir is not None else None}
        status, error = TOLD, None
        try:
            function(event)
            told += 1
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - a listener never stops a campaign, by an exit either
            log.debug("a plugin's listener failed: %s", _hidden(traceback.format_exc()))
            status, error = FAILED, f"{type(exc).__name__}: {_words(exc, 300)}"
        if session_dir is not None:
            try:
                # The kind is written out, as every journal entry's is: a test holds the journal's kinds
                # (lifecycle.KINDS) to the literals the code writes. It is ``JOURNAL_KIND``.
                lifecycle.record(
                    session_dir,
                    "plugin",
                    active.plugin.name,
                    point=point,
                    grade=LISTEN,
                    status=status,
                    seq_of=(entry or {}).get("seq"),
                    iteration=(entry or {}).get("iteration"),
                    **({"error": error} if error else {}),
                )
            except OSError:  # a listener's entry that is not written stops no campaign
                pass
    return told
