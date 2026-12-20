intent: Start no forge that a host's time bound leaves under its least time: told 28 of its 120 minutes, one ran nothing and its stage lost an attempt. The row says the minutes a forge got.
author: named in the engine's own repository

## history

a forge has a least time, and its row says the minutes it got. A forge runs inside what a host's time bound
leaves the agent's phase, so it can be given much less than the config's ``forge.minutes``, and under some length
it does nothing: a KernelForge campaign whose command was told 28 minutes kept them all to finalize, ran no
iteration, and its stage lost an attempt. The check that an iteration fits had let it start: that check is made
before the last turn's stage is judged, so the iteration after a stage passes or fails is taken for an ordinary
one and can turn out to be a forge's. Three things change. The config's ``forge`` block
takes ``least_minutes``, the least the command must be told (its ``{minutes}``) for a forge to start: 60 by
default for the default command, 121 when that command carries ``--profiling`` (KernelForge profiles only a call
of more than two hours, and a shorter one would be another forge than the one asked for), and none for a command
of the config's own. A start refuses a ``forge.minutes`` whose command could never be told its least, and, under a
host with the forge on, an agent phase whose own cap could not (a forge runs inside that phase, and its cap is
every job's). Where such a cap is only met at the forge's step, the forge is ``skipped`` and the agent does the
stage. The estimate
of an iteration that carries a forge is never under that least, the margin to end and report, and one ordinary
iteration, so a forge the checks see coming is held however short the last ones were. And where a bound leaves a
forge under its least when the iteration reaches it, no forge is started: the row's ``forge.status`` is ``waits``, the
iteration is that bound's cut (``handoff``, ``deadline``) with no agent turn, and the stage spends no attempt and
the item none of its two tries. The row's ``forge`` gains ``minutes``, ``{asked, given, told, bound, least}``:
what ``forge.minutes`` asks, what the forge got, what its command was told, the bound that took the rest, and the
least it starts with. A call that only reads a result it already has is never held. The item file a forge is
given gains ``rewrite_snr_db``, the first SNR bar of the rewrite's pinned plan, which the default adapter puts
ahead of the memo in its workspace; where the item's own gate is an SNR too, the greater of the two is the
threshold. A forge that gets all it asked for runs as before.

## guide

A forge that a host's time bound leaves less than its least time is not started: its row carries `forge.status`
`waits` and the bound's own cause, and the next job runs it. A reader that counts forges by their rows leaves
`waits` out, as it does `skipped`; `forge.minutes` says what each forge asked, got and was told. A config with the
default forge and `forge.minutes` under 70 is refused at the start: give it more, or say `forge.least_minutes`.
