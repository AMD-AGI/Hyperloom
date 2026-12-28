intent: Keep on the row what the critic decided and why: an uphold's reason was printed and lost, and nothing in the session said what had reviewed a KEEP.
author: named in the engine's own repository

## history

an iteration's row says what the critic decided, and why. The critic reviews what the gate did not revert, and can
uphold it, revert it, or say the run itself cannot be trusted (RECHECK). Its reason reached the row only when it
changed the outcome, inside ``reason`` behind the harness's own words ("critic override: ...", "critic: the
measurement cannot be trusted: ..."); an uphold's was printed and lost, so nothing in the session said what had
reviewed a KEEP or what it had answered. A row gains ``critic``, ``{decision, reason}``, for every iteration the
critic was asked about. ``decision`` is ``UPHOLD``, ``REVERT`` or ``RECHECK`` as the critic said it, or
``unavailable`` when it gave none: its turn failed or was cut, or its answer had no DECISION line, and ``reason``
then says which, in the harness's words. ``reason`` is otherwise the critic's own free text, bounded, with any
credential-shaped value taken out of it. An iteration the gate reverted, or that was not measured before the
critic's turn, has no ``critic``: it was not asked. Nothing else of the row changes: its verdict, its cause and its
``reason`` are as they were, so ``reason`` still quotes the critic where it did, and ``critic`` is where that quote
comes from. That quote in ``reason`` is neither bounded nor cleaned of credentials, as before: only ``critic`` is.
A critic's REVERT is on the row as it said it also where the outcome did not take it.

## guide

A row gains `critic` ({decision, reason}) for every iteration the critic was asked about: `UPHOLD`, `REVERT` or
`RECHECK` as it said it, or `unavailable` when it gave none. An uphold's reason was not kept anywhere. The row's
verdict, cause and `reason` are unchanged.
