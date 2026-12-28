intent: Let a campaign name extensions, modules that register functions at named seams, so outside code takes part without an edit to the loop. Every lifecycle event is a listen seam.
author: named in the engine's own repository

## history

a campaign's config names its extensions, and every lifecycle event is a seam one may listen at. The additions of
the last months each edited the loop's core to take part in a campaign, because the only ways in from outside
were a skill and a command started on an event, which nothing waits for. A seam is a named place where code
outside the core takes part, declared in Arbor (arbor/seams.py) with a grade: ``listen`` (told after the fact),
``hold`` (answers before a step goes on) or ``replace`` (does a step in core's place). This change declares the
means and the first seams, all of grade ``listen``: one for each lifecycle event. Four things change. The
campaign config takes ``extensions``, in any mode: a list whose entries are a Python module's import path or
``{"module": path, "options": {...}}``. A module holds one object, ``EXT`` (an ``arbor.seams.Extension``: a name,
a version, and the functions it registers with ``EXT.listen(seam)``); its ``options`` are the config's. A function
that listens at an event is called in Arbor's own process once the event is journaled and its trigger skills and
callbacks are started, with the event's journal entry and ``session``; it is waited for, its return is ignored,
and one that raises or exits stops nothing; the listeners are those of the config a process started with (the
reviewed config, when a person reviewed the campaign first), so a config changed mid-run adds none. Each call is a journal entry of the new kind ``extension``: ``name`` (the
extension's), ``seam``, ``grade``, ``status`` (``told``, or ``failed`` with ``error``), ``seq_of`` (the event's
``seq``) and ``iteration``. ``python3 -m arbor version --json`` lists the seams (``seams``: each ``name``,
``grade``, ``keyed`` and ``version``). And the make-up of ``arbor check`` and of a start's invocation record gains
``extensions``: each extension's ``name``, ``version``, ``module``, ``seams`` (``seam``, ``grade``, ``key``),
``files`` and ``sha256``, one hash over its source files; a start prints a row for each. A start is refused, in
either mode, for an entry that is malformed, a module that does not import or holds no ``EXT``, a seam this Arbor
does not have, a grade the seam does not allow, a key on a seam without keys, two extensions of one name, and a
replace seam taken twice. What does not change: a config that names no extension runs as before, with an empty
``makeup.extensions`` and no new journal entry; nothing is switched on by being installed; a dealt worker's
config carries the key as it carries the campaign's others, so its own events reach the same listeners; and no
seam of grade ``hold`` or ``replace`` exists yet, so an extension that asks for one is refused.

## guide

A reader of `lifecycle.jsonl` may meet entries of kind `extension`, and a reader of `arbor check` or of an
invocation record a `makeup.extensions` list; both are absent or empty for a config that names no extension. To
take part in a campaign from your own code, write a module with an `EXT` and name it under `extensions`
(docs/extensions.md).
