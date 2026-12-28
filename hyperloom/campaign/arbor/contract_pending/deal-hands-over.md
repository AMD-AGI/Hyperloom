intent: A dealing master held under a round's floor by its job's hand-off time alone hands over: it ended the campaign `done` with hours of it left, and a host read a campaign that had finished.
author: named in the engine's own repository

## history

a dealing master that only this job's hand-off time holds under the round's floor ends ``handed_off``, not
``done``. Since 2.78 a dealing master (``arbor master --deal``, ``arbor run --split workers``) starts a round only
with the round's floor left, and with less it ended the campaign. The time it asked was the earlier of the
campaign's deadline and this job's hand-off time (``component.handoff``). So in a job whose hand-off time came long
before the deadline, a campaign with hours left ended ``done``, exit 0: its host, Arbor's launcher among them, read
a campaign that had finished, and no next job went on with it. The master now asks which of the two is short. Under
the floor by the campaign's own time (its deadline, or its time budget), it ends ``done`` with the detail it had.
Under the floor by the hand-off time alone, it ends ``handed_off``, exit 75, and the detail says what is left of the
job and of the campaign. Before it ends that way the master writes a checkpoint of its tree as it stands: after an
integration's KEEP the tree is ahead of the last pass's checkpoint, and a hand-over's checkpoint is the session's
own iteration. Arbor's launcher then hands over as it does for any command that ends ``handed_off``. What does not
change: the floor, a run that is given no hand-off time, and a round that the next job deals: where the first job's
integration kept something and the map's round is still open, the next launch is refused the round's second base,
as before.

## guide

A host that gives ``component.handoff`` and runs ``arbor master --deal`` treats its ``handed_off`` as any command's:
it starts its next job's command, and has nothing new to send. ``done`` from a dealing master now always means
that the campaign's own time is under the round's floor.
