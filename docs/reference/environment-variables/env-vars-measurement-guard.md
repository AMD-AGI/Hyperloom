---
myst:
    html_meta:
        "description": "Measurement card guard variable for Hyperloom: controls what happens when a process outside a test holds one of the test's GPU cards during measurement."
        "keywords": "Hyperloom, environment variables, measurement card guard, HYPERLOOM_CARD_GUARD, GPU cards, foreign process, enforce, observe"
---
# Hyperloom Measurement card guard

What is done about a process outside a test that holds one of the test's GPU cards. The local toolbox reads it once, when
it is built (the `card_guard` option wins over it), applies it to the cards it hands out to tests and leases, and passes
the same value to every measurement runner it starts.

| Variable | Default | Description |
|----------|---------|-------------|
| `HYPERLOOM_CARD_GUARD` | `enforce` | `enforce`: a card some process holds is not handed out (the test waits for a free one; the log names the card, the process and the memory it holds, once per holder), and a test whose card a process outside it holds is ended at the first look that finds it (about once a second) and still finds it when it reads the card again every 0.5 s for up to 6 s from that first read, and refused as the infrastructure failure `foreign_process_on_card`, which is retried on other cards. A holder gone within those 6 s refuses nothing: the result says `clean` and the runner's note names what the first read saw, the card and when. A holder first seen only once a test that completed has ended (its measured work done and its server stopped) refuses nothing either: the kept result says `foreign` with the holder and carries a warning. After a test that failed, a holder first seen then is refused as before. `observe`: cards are handed out and tests run to their end; a look during or after the test does not read again, and the signed result says `foreign` with every process a look found, the card and when, and carries a warning. Any other value is refused at start-up. Where the cards cannot be read, both modes go on and the result says `unknown` and why. |
| `HYPERLOOM_SHARE_MEASUREMENT_CARDS` | unset (off) | `1`: a local single-GPU TP=1 session may lend its idle card to a dev sandbox or autonomous agent. Tests take priority. A long dev lease renews in five-minute slices only while busy and no test waits. A queued test triggers reclaim with a 60-second shutdown budget; driver cleanup can take longer. Shared handoffs require a readable kernel GPU process list with no remaining memory or compute queues. The `share_cards` option overrides this variable. No effect on hosted sessions, larger pools or tool jobs. |
| `HYPERLOOM_SHARED_AGENT_HOURS` | `3` | Positive number of hours for an autonomous agent such as GEAK on the borrowed card. The branch deadline and waiting tests can end the run sooner. The agent returns the card before waiting for measurements. |
