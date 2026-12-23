intent: Declare layout on a bench_divisor row: a bench whose told layout is not the served launch's is not run, and a campaign whose own config is so is refused at its start.
author: named in the engine's own repository

## history

the cause ``bench_divisor`` is wider, and its row says more. Until now the cause meant one thing: the bench ran,
its output said another tensor-parallel size than the server ran with, and the row's ``divisor`` held the two
({served, bench, from}). A bench was told its layout from the campaign's own ``server_env``, unchecked: a KEEP that
served on more cards was still benched with the campaign's card count, and its per-GPU figure rose with nothing
served faster. Now the pack's bench is told seven layout variables from the workspace's live config
(``GPU_COUNT``, ``TP``, ``DP_SIZE``, ``EP_SIZE``, ``PP_SIZE``, ``PCP_SIZE``, ``DCP_SIZE``), and five of them are
held to the served launch before the bench runs: ``GPU_COUNT`` against the launch's cards (its tensor- x data- x
pipeline- x prefill-context-parallel size), and ``TP``, ``DP_SIZE``, ``PP_SIZE``, ``PCP_SIZE`` each against its
size, read from the live server's own command line where the arm check read it, else from the command line the
launch builds. A bench told one that the launch does not serve, or told one under a launch whose layout cannot be
read (a size with no number, a ``--config`` file), is not run: the iteration is NOT_MEASURED with the cause
``bench_divisor``, by ``harness``, and its row holds ``layout`` in place of ``divisor``: {VARIABLE: {told, served},
..., from} for each variable that is off, or {unread, told, from}. An A/B's arm and a round end's reading are held
the same way: the bench's failed row in ``results.jsonl`` and the result of ``run_bench`` hold ``cause:
"bench_divisor"`` and ``layout``, and the A/B's summary says the cause as before. A campaign whose own config tells
the bench a layout that its own launch does not serve is refused at its start, in both modes, with the two numbers:
its root would set a bar on one scale, and a count corrected in the live config later would be read on another.
Where such a campaign runs all the same, its root is not benched and none of its iterations is measured; the
reason then asks the person who wrote the config, not the agent. The host's own bench command
(``component.bench_command``) is told none of these variables, and nothing of it is held. What does not change: a
row whose bench ran and reported another tensor-parallel size has ``divisor`` as before, and no ``layout``; a
config that tells its bench no layout variable is not checked; no key is added to a config.

## guide

A reader of the cause `bench_divisor` (@since(bench-layout)) reads `layout` where the row has no `divisor`: the
bench was not run, and `layout` names the variables told and the sizes served. A host whose configs tell the bench
`GPU_COUNT`, `TP`, `DP_SIZE`, `PP_SIZE` or `PCP_SIZE` checks that each is what its launch's flags serve: a start is
refused where one is not, and `python3 -m arbor check` says so without starting. A host that runs its own
`bench_command` has nothing to do.
