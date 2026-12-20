intent: A config key bounds one turn of the proposing agent: past it the harness ends the turn and the same iteration goes on in the next, whose prompt holds the notes sent meanwhile.
author: named in the engine's own repository

## history

the config key ``agent_turn_minutes``, which bounds one turn of the proposing agent. A ``note`` sent to a session
goes into the agent's next prompt, and the next prompt was the next iteration's: Arbor has no way into a turn that
is running. A proposing turn may run for hours under its cap (240 minutes standalone), so a note about the work in
flight waited that long, and the turn's cap is no way to shorten the wait: a turn cut at its cap is booked NOT
MEASURED, its uncommitted work is discarded, and it counts toward the streak that ends a run. With the key (a
number of minutes, at least 10, in either mode) the harness ends a proposing turn that still runs after that long
and starts the next turn of the same iteration. The ended turn is cancelled as a cap cancels one, so what it
started and left running is stopped first, on the host and in the container; what it changed stays in the trees,
no row is written for it and no streak moves. The next turn's prompt says that the iteration goes on, quotes the
ended turn's last words from the session's account, and holds the notes that arrived since the iteration's first
prompt, each then answered ``applied``. An iteration's row gains ``agent_turns_ended``, the number of turns ended
so, absent when none was. The next turn starts cold, so a skill owed before the code is read is asked of it
again: the ended turn's ``Skill`` call lets no read of the next turn pass, while the row's ``skills_owed`` stays
the iteration's account over its turns. A note's ``acted_at`` in the contract's messages names the second moment. Only the
proposing turn is under the key: a kernel lane's forge runs before it, and the server's, the bench's, the critic's
and a chapter's own turns are not ended by it, so no bench of the harness is cut by it. The turns together stay
inside the agent phase's cap and a host's time bounds, which end the iteration as before. The bound counts from
the turn's first message from its model, and not before: a turn that waits for a model it cannot reach has not
run, and its end is that wait's (``ARBOR_AGENT_CONNECT_WAIT_S``, 900 s), after which the iteration is booked
``agent_unreachable`` as in a run without the key, and never ``agent_turn_cap`` by this key; the agent phase's cap
and a host's time bounds end such a wait as before. The key bounds the default agent backend's turns only: a
turn of the other backend (``ARBOR_AGENT_BACKEND``) runs in a thread, which cannot be ended, so there no turn is
ended, the prompt says nothing of a bound, a note waits for the iteration's end, and the start warns of it.
Without the key nothing
changes: no turn is ended early, no prompt gains a line and no row gains a key.

## guide

To have a note reach the agent inside a long iteration, set `agent_turn_minutes` in the config (a number of
minutes, at least 10): a `note` then waits for that bound at most (and for a turn's wait for a model that is out of
reach, which the bound does not count), and is answered `applied` when the iteration's next turn starts. This holds on the default agent backend; on the other one the key ends no turn, and the start warns of it. A reader of rows may meet `agent_turns_ended` on any row of such a run; a run without the key
is as before, and a message's kinds, answers and files do not change.
