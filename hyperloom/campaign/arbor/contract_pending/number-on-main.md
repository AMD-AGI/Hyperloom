intent: Give a contract change its number when it reaches main, not on its branch: open changes all wrote the next number into the same lines, and each but the first was pushed and reviewed again.
author: named in the engine's own repository

## history

a change to the contract takes its number when it reaches ``main``, and the contract says what is merged since
the last release.
Every change wrote the next number into its own branch (the version, a fingerprint, its paragraph here, the guide's
line, the change list, the client's ``SPEAKS``), so two open changes met in the same lines whatever they changed,
and each but the first to merge was pushed again with the next number and reviewed again for it. A change is now a
file under ``arbor/contract_pending/`` with no number in it (arbor/contract.py), and a branch leaves the numbered
places and the generated pages as they are. The change gets its number when it reaches ``main``: a workflow
creates the tag ``contract/<major>.<minor>`` on the commit that brought it, the next after the highest given, in
the order the changes arrived. A release writes the numbers into the files, from the tags
(``python3 -m arbor.contract number``). The contract gains ``pending``: the changes that are merged and whose
number is not written into the files yet, each ``{change, intent}``, empty when the contract is exactly its version's. While it is not empty the
contract is ahead of ``interface``: it speaks the last numbered version and what the pending changes add, which is
additions only, as a minor is, and its fingerprint is not that version's. A version's fingerprint in the files
is the contract's at the release that wrote the number; the tag's message holds the one at the merge. A tagged
Arbor (``v*``) has nothing pending: a release is numbered first.
No record, row, event or exit changes with this version.

## guide

`python3 -m arbor interface --json` gains `pending`: the changes merged since the last release, each with its
name and its intention. Empty means the contract is exactly `interface`'s version; otherwise it is ahead of it, by
additions only. Each pending change's number is in a tag, `contract/2.N`, on the commit that brought it. A release
(`v*`) has none pending, so a host that pins a release reads a numbered contract.
