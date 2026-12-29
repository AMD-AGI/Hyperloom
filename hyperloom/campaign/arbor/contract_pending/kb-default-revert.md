intent: Undo kb-default-address, which let "kb": true alone share: a campaign shares with the global KB again only when both HYPERLOOM_GLOBAL_KB_* variables are set, and a config without kb is on.
author: named in the engine's own repository

## history

the config's ``kb`` is as it was before kb-default-address, the change that gave the global KB a default address.
A config that says nothing of it is on, except under a host that gates
the KEEPs, where only ``"kb": true`` turns it on; ``"kb": false`` turns it off. A campaign with ``kb`` on shares into
the global KB only when ``HYPERLOOM_GLOBAL_KB_URL`` and ``HYPERLOOM_GLOBAL_KB_TOKEN`` are both set: the tree carries no
address, and the token is required. Without them nothing is shared, and the start says the variables are not set. A
campaign that relied on ``"kb": true`` alone, as kb-default-address allowed, shares nothing until both variables are set.

## guide

To share, set both `HYPERLOOM_GLOBAL_KB_URL` and `HYPERLOOM_GLOBAL_KB_TOKEN`; a config without `kb` then shares (under a
host that gates the KEEPs, only with `"kb": true`). `"kb": true` alone no longer shares.
