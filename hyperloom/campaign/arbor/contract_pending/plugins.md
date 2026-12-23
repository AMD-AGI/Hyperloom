intent: Rename a campaign's extensions and seams to plugins and points, before any release: the config key, the object, the journal's kind and the make-up's key.
author: named in the engine's own repository

## history

a campaign's extensions are plugins, and a seam is a point. The change before this one gave the means its first
names, and no release carried them. Five names change. The module is ``arbor/plugins.py``, and a plugin's module
holds one object, ``PLUGIN`` (an ``arbor.plugins.Plugin``). The campaign config's key is ``plugins``; a config
that still says ``extensions`` is refused at a start and by ``arbor check``, because read as an unknown key the
campaign would run without the code it names. The journal's kind is ``plugin``, and its entry names the place as
``point``. The make-up's key is ``plugins``, and each record lists its ``points`` (each ``point``, ``grade`` and
``key``). And ``python3 -m arbor version --json`` lists the points under ``plugin_points``. What does not change:
what a plugin does at a point, the three grades, what refuses a start, the hash a start records, and that nothing
is switched on by being installed. A skill family that Arbor builds as a plugin for the coding agent keeps that
word too; docs/plugins.md says how the two differ.

## guide

In a campaign's config, `extensions` becomes `plugins`; in a plugin's module, `from arbor.seams import Extension`
becomes `from arbor.plugins import Plugin` and `EXT` becomes `PLUGIN`. A reader of `lifecycle.jsonl` meets the
kind `plugin` with a `point`; a reader of `arbor check` or of an invocation record meets `makeup.plugins`, each
with its `points`; and `python3 -m arbor version --json` has `plugin_points` (docs/plugins.md).
