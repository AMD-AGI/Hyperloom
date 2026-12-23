intent: Tell an A/B's bench the iterations' operating point, and set aside a round end's measurement that is not of what the bar measures: a reading at another input length set a bar nothing could reach.
author: named in the engine's own repository

## history

every bench of a campaign is told one operating point, and a round end's measurement moves the bar only when
it measured what the bar measures. An iteration's bench took its point from the config's ``concurrency`` and
``num_prompts`` with the server's env over them; the bench of an A/B's arm and of a round end's reading set
``ISL``, ``OSL``, ``CONCURRENCY`` and ``NUM_PROMPTS`` from the config's top-level keys after the server's env, with
defaults of its own (1024, 1024, 64, 640). A campaign that states its point in ``server_env``, as the shipped
templates do, so had its iterations at one input length and its A/Bs at 1024. A round end's reading taken that
way read three times the kept tree's figure and was averaged into the bar, and the next round kept nothing. Now
both take one rule: the config's own ``concurrency``, ``num_prompts``, ``isl`` and ``osl`` where it states them,
and the server's env over them; a length nobody states is the bench script's own default. Arbor's A/B writes the
point its current arm's bench says it ran at into its summary (``point``: ``concurrency``, ``isl``, ``osl`` and
``num_prompts``, each where the bench's output says one; the campaign's count of prompts is what its benches are
told). A round end sets a measurement aside, and moves no bar, in three cases, the
``ROUND_AB`` row and the end in ``round_end.json`` saying which in ``aside``: ``other_point``, its point differs
from the campaign's iterations' (any verdict: an A/B's two arms agree with each other, so its verdict is of that
other point); ``bar_not_kept_tree``, a reading where the KEEPs since the bar was set were frontier points, which
change the tree and move no bar; ``out_of_band``, a reading better than the bar by more than the policy's
``round_reading_band_pct`` (25 by default). Such a row has verdict ``reading``, ``metric`` the bar as it stays,
``reading`` what was read, and ``judged`` when an A/B's verdict was set aside. The next round starts; nothing is
stopped, and at a reached target the next target is set from the bar as it stands. A reading that is worse than
the bar still joins it. A summary that says no point, a launcher's hook's for one, is held to none.

## guide

An A/B of Arbor's and a round end's reading now run at the campaign's own operating point also when the config
states it in `server_env`: a config that gave `isl` or `osl` at its top level to work around this can keep them. A
reader of a session's `ROUND_AB` rows meets `aside` on one that moved no bar, with what was read in `reading`;
such a row's `metric` is the bar as it stays. A launcher's hook that writes `point` in its summary is held to the
campaign's point too.
