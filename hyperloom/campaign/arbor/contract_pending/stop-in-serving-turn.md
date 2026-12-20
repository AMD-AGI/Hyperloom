intent: Count the reading of a turn that both served a lane's booked stage and stopped it: judged before that turn's row, the stop killed a kernel that had just read faster.
author: named in the engine's own repository

## history

a stop declared in the turn that served a booked stage counts that turn's own reading. A turn's STAGE line
is judged before the campaign's rows are read, so a stop of a booked stage (S5, and AB in an upstream lane) in the
turn that served it saw nothing of that turn's row. Three results were wrong. After a first reading above the kept
tree's and under the bar the stage closed ``killed``, the case 2.94 set right for a stop one turn later. After an
earlier such reading and a loss in the stop's own turn it closed ``below_floor``, and a kernel whose last reading
was a loss joined the bundle. And with a change that the gate kept and booked in that turn, the stage closed
``killed`` though it had passed. Now that turn's row is booked first, as the attempt it is by the rule the rows are
always read with (a measured WIN whose DONE line cites the item: a pass when booked, a fail otherwise, with its
``under_bar`` when the row has one), and the stop is judged after it. A row that closes the stage, a booked KEEP
or its last attempt, leaves no stop to judge. The stage's attempts then hold the reading and the stop, both of
that iteration. No record gains a key; a stop in a later turn is judged as in 2.94.

## guide

A stop of a kernel lane's booked stage, declared in the turn that served it, counts that turn's own row before
it is judged. Such a stop closed `killed` after a first reading under the bar, `below_floor` after a loss that
followed an earlier reading under the bar, and `killed` over a change the gate had kept and booked. A reader that
counts a lane's `killed` and `below_floor` stages sees those three cases change; no record gains a key.
