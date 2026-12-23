intent: Share every campaign's gated iterations with the team's Experience KB when its URL and token are set, with no KB on the machine: a separate script had to install one and edit each config.
author: named in the engine's own repository

## history

a run's gated iterations are shared with the team's Experience KB, under the config's ``kb`` (``true`` or
``false``; absent, on, except under a host that gates the KEEPs, whose own config turns it on). On, each command's
start says in one ``[arbor] kb:`` line whether the campaign's records will be shared. They are when the global KB's
``HYPERLOOM_GLOBAL_KB_URL`` and ``HYPERLOOM_GLOBAL_KB_TOKEN`` are both set: the start then adds one ``end`` callback
of its own, which collects the campaign into that KB (``python3 -m arbor.collect kb``, at the campaign's end only,
its output in ``<session>/kb.log``) with the copy of Hyperloom-KB's client side Arbor carries
(``arbor/collect/kb/vendor/``). A tree that does not carry it (Arbor's public tree, until Hyperloom-KB's release
is approved) shares nothing, and its start says so. The callback names the two variables, never their values. A write the KB cannot take
waits on disk, in Hyperloom-KB's spool, for the next collection to send. Without them nothing runs, and the session
folder stays the campaign's record. No KB runs on the machine. A config whose own ``end`` callback already runs
``arbor.collect kb`` gets none. Nothing about the KB fails a run. ``false`` leaves a run as it was.

## guide

A new config key, `kb`: a run's gated iterations are shared with the team's Experience KB. Each start says in one
`[arbor] kb:` line whether they will be; with `HYPERLOOM_GLOBAL_KB_URL` and `HYPERLOOM_GLOBAL_KB_TOKEN` set, an `end`
callback of Arbor's own collects the campaign into that global KB (`<session>/kb.log`), and without them nothing runs.
A tree that does not carry Hyperloom-KB's client shares nothing, and its start says so.
No KB runs on the machine. On unless the key is `false`, and off under a host that gates the KEEPs unless its config
turns it on. Nothing about the KB fails a run.
