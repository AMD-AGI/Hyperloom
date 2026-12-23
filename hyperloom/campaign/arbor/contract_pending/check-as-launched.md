intent: Judge the config the launcher will run: a check of a campaign's own config refuses what the launcher's start refuses, so arbor check and arbor run give one answer for one file.
author: named in the engine's own repository

## history

``python3 -m arbor check`` judges the config that ``python3 -m arbor run`` would run. Until now it judged the file
it was given. A campaign's own config goes to Arbor's launcher (``runs_under`` ``launcher``), which runs the same
campaign as a host's config (``mode: component``, the launcher as its host, the own config's ``component`` block
kept) and checks that one before it starts anything. So one file could get two answers. A workspace with a
project's history whose start the config names (``component.root``) was refused by the check, where a root counts
only in a host's config, and started by the command, whose launcher keeps the root. And a start the launcher
refuses passed the check: a config with no time budget and a policy that runs in one process only were said in a
warning with ``ok`` true, and a ``component`` block that a host's config may not hold was not looked at. Now, where
``runs_under`` is ``launcher``, the check makes the launcher's config in memory and judges that: ``refused``,
``warnings`` and ``waits`` are what the launcher's own check of its config says, and the two refusals the command
makes before that check (the launcher cannot derive the config; the policy) are in ``refused``, each beginning
"`python3 -m arbor run` runs this config under Arbor's launcher, and that start is refused:". A check still writes
nothing in the session. What does not change: ``mode`` is the given config's own; ``makeup`` and ``plan`` are
computed as before; a config that runs in one process (``runs_under`` ``process``: ``ARBOR_STANDALONE=1``,
``ARBOR_ROLL=1``, ``--split processes``) and a host's config (``host``) are judged as they are, so a
``component.root`` in a config with no ``mode`` still counts for nothing in one process; no key is added to the
check's answer or to a config.

## guide

A host or a script that runs `python3 -m arbor check` on a campaign's own config before `python3 -m arbor run`
reads `ok` and `refused` as before, and from @since(check-as-launched) they are the answer the command gives: a
config that passed with the warning "that start will be refused" is now refused (exit 2), and a workspace with
history whose start the config names in `component.root` now passes. Nothing changes for a host that checks its own
`mode: component` config, or for a run in one process.
