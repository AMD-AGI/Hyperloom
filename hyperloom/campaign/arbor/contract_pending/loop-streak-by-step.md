intent: End a run whose served iterations all fail the same way at the third: turns that stopped before any server started were starting the count again.
author: named in the engine's own repository

## history

the unmeasured streak starts again only from an iteration that got as far as the step that failed. A run ends
``aborted`` when as many iterations in a row as its policy allows (three) could not be measured, and until now any
iteration that was not one of them started the count again: a KEEP, a REVERT, a finding. Some of those stop before
any server starts (a LEARN that changes nothing and records a finding, an empty turn, a commit that changes nothing
served, a rule that refuses the change before any GPU time), and so say nothing about a failure in serving or
measuring. With such turns between them, a check that failed the same way at every served iteration went on for as
long as the campaign did. Now the count starts again only when an iteration gets at least as far as the furthest
step that failed in the streak (the agent's turn, the rules, the server's start, the bench and its checks, the
gate), and through it; an iteration that stopped earlier leaves it where it is. The count never starts again more
often than before, so the same number of unmeasured iterations in a row still ends the run, and a run whose only
iterations between two failures stopped short of them ends sooner. A deliberate stop holds the count, as before. Two
cases are coarser than the steps. The critic is asked only about what the gate did not revert, and its failure is
booked at the gate's step: a change the gate reverted got that far, and so still starts the count again after a
critic that failed. And a death or a harness error after the change was committed is booked at the bench's step
wherever it struck, so only an iteration that got through the bench starts the count again after one. Nothing of the
exit changes: the end is ``aborted``, and its ``cause`` and ``by`` are the last unmeasured iteration's, as they
were. ABORTED.md and the exit record's detail name the unmeasured iterations and the ones between them when there
were any. A row and a record gain no key. The session's state gains ``invalid_streak_step`` beside
``invalid_streak``, the furthest step of the streak: it is the harness's own, and no host reads it.

## guide

The unmeasured streak that ends a run `aborted` starts again only from an iteration that got as far as the step that
failed. One that stopped earlier (a finding with no change, an empty turn, a commit that changes nothing served)
leaves the count where it is, so a failure that repeats at every served iteration ends the run at the third. A
critic's failure is the exception: a change the gate reverted still starts the count again after it. The exit's
`cause` and `by` are unchanged.
