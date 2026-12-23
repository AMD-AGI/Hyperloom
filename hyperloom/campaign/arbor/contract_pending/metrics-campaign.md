intent: Let a `pct` metric be a relative change, negative or above 100: the campaign's gains against its baseline are written as metrics, and the unit said a share from 0 to 100.
author: named in the engine's own repository

## history

a percentage can be a relative change, and the campaign's own metrics are written. The unit ``pct`` was "a
share, 0 to 100". From this version the session's file also holds what the campaign booked (arbor/row_metrics.py):
each iteration's verdict, cause and reading, the campaign's baseline and bar, the map's counts. Two of those are a
reading against the baseline in percent, ``campaign.gain_baseline_pct`` and ``campaign.compounded_gain_pct``: a loss
is negative, and a gain can pass 100. So ``pct`` is now a percentage: a share (0 to 100), or a relative change, which
can be negative or above 100; each metric's meaning says which it is. A reader that drew every ``pct`` on an axis
from 0 to 100 draws these two wrong. The record's shape, the kinds, the other units and the labels are unchanged, and
a metric written before this version means what it did.

## guide

`pct` is a percentage: a share (0 to 100), or a relative change, which can be negative or above 100; a
metric's meaning says which. The campaign's own metrics are written to `metrics.jsonl` from this version
(`campaign.*`, `map.directions.*`, `time.iteration.wall_s`); two are relative changes,
`campaign.gain_baseline_pct` and `campaign.compounded_gain_pct`. A reader that took every `pct` for a share
between 0 and 100 must not for these.
