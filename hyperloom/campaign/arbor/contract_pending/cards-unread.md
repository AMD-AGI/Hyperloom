intent: Say in the record how many rows amd-smi printed that Arbor could not read, and refuse a declared value while any stands; and declare the missing key an earlier fix added without one.
author: named in the engine's own repository

## history

The cards' half of ``platform.json`` holds a reading, and a declared value is refused where the reading does not
meet it. Two cards could stand outside that check. A row ``amd-smi`` printed that Arbor could not read -- not an
object, no card number, or a number that does not read as one -- was passed over without a word, so a declared cap
was held to the cards that were read and passed while a card of the node was never looked at. Under a lease such a
row already showed as a card ``missing``, because its number never reached the cards that were found; without one
nothing noticed. And a card one ``amd-smi`` call printed as ``0`` and the other as ``"0"`` was two rows keyed by
their text, of which the later replaced the earlier, so the fields of the losing call went missing and a healthy
node with a declared cap was refused for a cap that could not be read.

Both are settled by keying a card on its number rather than on the text it was printed as. ``gpu`` now carries
``unread``, the count of rows that could not be read, absent where there were none. Where the campaign named no
cards a declared value is refused while it stands, because any card of the node may be its own. Where it named
them it is not: every leased card is already held to the value, one with no row as ``missing`` and one with a
field unread field by field, so an unread row there is another lease's card or none, and a start whose own cards
were every one of them at the declared value is not ended for it. This version also declares ``missing`` itself, which an
earlier change added without a fragment: ``gpu``, ``declared`` and ``declared_problems`` were added the same way and
the host's own keys took one, so the cards' half is declared here rather than left half in and half out.

## guide

Two keys on ``platform.json``'s ``gpu``, both absent where they do not apply: ``missing``, the leased cards
``amd-smi`` listed no row for, and ``unread``, an integer count of rows it printed that Arbor could not read. A
reader holding a start's cards to a declared value should treat either as a card that was not checked rather than
one that passed. Card numbers under ``gpu.cards`` are each a number as text; a record an older Arbor wrote may name
a card otherwise, and readers that sort them should tolerate that.
