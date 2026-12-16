---
myst:
    html_meta:
        "description": "Kernel optimization variables for Hyperloom: aiter tuned-config hit logging."
        "keywords": "Hyperloom, environment variables, kernel optimization, AITER_LOG_TUNED_CONFIG"
---
# Hyperloom kernel optimization variables

The following variable controls aiter's tuned-config hit logging.

| Variable                       | Default                       | Description                                                                                                                                                                                       |
|--------------------------------|-------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `AITER_LOG_TUNED_CONFIG`       | `1` (set for every serving run) | Makes aiter log each tuned-config lookup it *hits*, not only the ones it misses. The apply verdict has no input without it: it cannot tell "the tuned table was never read" from "it was read and did not help". A scan of 60 production logs found it set in none of them, so it is now injected by default. A session runs every measured point with `1` and refuses a recipe that launches with any other value. Every miss already prints a line regardless of this setting; hit logging adds roughly one line per lookup that succeeds. |
