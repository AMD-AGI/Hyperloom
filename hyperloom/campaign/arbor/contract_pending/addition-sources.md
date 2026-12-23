intent: Record the commit of each outside checkout a candidate reads, on a round's base and on an addition, and do not measure an addition whose source moved.
author: named in the engine's own repository

## history

a candidate's pinned sources are on the records, and the master's integration holds an addition to them. Some of
what a server reads is in no workspace and no editable package: a kernel library mounted from shared storage,
which an environment name points the server at. A change that turns such a library on is two names in the server's
environment; the patch carries the names and not the library, so a KEEP made that way cannot be rebuilt from the
session and changes when the checkout moves, and nothing said whether the master measured the content the worker
made its candidate on. Three things change. The campaign config takes ``pinned_sources``, a list of ``{name,
path}``: git checkouts the served stack reads and the campaign does not change. ``arbor slots base`` answers with
``sources`` and writes it in the round's ``base.json``: ``{name, path, commit, clean}`` for each, as the master's
container holds it. ``arbor slots addition`` writes ``sources`` in ``addition.json`` (``arbor.addition/3``), the
same as the slot's container holds it: ``commit`` is the checkout's HEAD, null where the path is no git checkout,
and ``clean`` says whether its tracked files are as that commit has them (a file git does not track is not looked
at). And the master's integration does not apply or measure an addition one of whose sources has no commit
(``source_unpinned``), had changed tracked files (``source_changed``), has no commit in the round's base
(``source_unrecorded``) or stood at another commit than the round's base recorded (``source_moved``); and it reads
each source again in its own container just before it merges the addition, and refuses the same way when the
checkout no longer stands at that commit (``source_moved``) or holds changed tracked files (``source_changed``),
since the two records are both of the past and the A/B serves what the checkout holds now. A refused addition's entry in
``integration.json`` (``arbor.integration/3``) is ``not_integrated`` with that ``because`` and ``source``, the
source's name, where a package's refusal has ``package``; its row's ``integration`` carries the same two; and its
directions are unsettled for the next map, as for a package the master cannot integrate. An addition that is
merged carries ``sources`` on its entry, ``{name, path, commit}``: the commit of each as the master read it before
the merge, which a KEEP was measured on; a source that moved while the A/B ran makes the addition ``unmeasured``.
``commit`` is null for a path that is not the top of a checkout, and ``clean`` null where git could not say, which
is refused as ``source_changed``.
Arbor reads a source and never writes it: it checks nothing out and resets nothing there. What does not change: a
config with no ``pinned_sources`` writes empty lists and nothing is compared; an addition with no ``sources``, as
one written before @since(addition-sources) or one a policy builds, is integrated as before; a slot is not held to
the master's sources when it is prepared; and a source nobody named is not noticed.

## guide

Name in `pinned_sources` each checkout your served stack reads from outside the workspace and the editable
packages. A reader of `integration.json` or of a row's `integration` may meet a `because` that starts `source_`,
with `source` where a package's refusal has `package`, and `sources` on a merged addition's entry. A config that
names none sees no change.
