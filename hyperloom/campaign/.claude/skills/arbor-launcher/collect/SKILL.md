---
name: collect
description: "Take an Arbor run's results: its KEEP snapshots (the chain from the root, the patches and tables, what each carries or left out, retractions), the map, a worker's report and the Experience KB export; and send the launcher's verdict on each KEEP back. Use when importing Arbor's KEEPs into another system or deciding what to merge."
metadata:
  arbor:
    type: launcher
---

# Collect results, and give verdicts back

1. **The KEEP snapshots** (component mode): `keeps/NNNN/keep.json` (`arbor.keep/1`), one per KEEP, written whole
   before the KEEP is booked; `keeps/LATEST` names the newest. In the reference client, `Run.keeps` reads them from
   LATEST back through each `previous` to the first, and checks the chain: each snapshot's `problems`, `gap` and
   `complete`.
   - **Apply** `change.patch` on its `parent` (the snapshot before's `commit`), or `served.patch` on the `root`;
     then its `config.json`, then its `tables/`, each table checked by its sha256.
   - **Refuse or flag an incomplete one:** files over the size limit are named in `left_out`, and are in neither
     patch.
   - **A gap** (`previous` is not the number before) means a snapshot failed to be written: its change is in the
     next `change.patch`. `carries` names the changes in the tree that no gate judged on their own.
   - **A retraction:** a snapshot with `retracts` takes an earlier KEEP back. Undo that KEEP on your side too.
   - `accuracy` and `switches`: the accuracy check the KEEP was held to, and the switches it lands, served on.
2. **The map:** `directions.json`, its directions open and closed. A dossier pass ends `mapped`, with its map.
3. **A worker's report:** `worker_report.json` (`arbor.worker_report/3`), when a command hands over `reported`.
4. **The Experience KB:** `python3 -m arbor.collect kb --session D` writes `collector/kb/arbor-kb-export.json`
   (`arbor-kb-export.v1`), each gated iteration as an Experience, once the campaign has ended. Run it by hand, or from
   an `end` callback (the watch skill); a host whose stop kills the run's processes runs it after the run has ended.
5. **Verdicts back.** After you measure a KEEP, send a `verdict` message (the steer skill): `confirmed`, `merged`,
   `refused` (with `why`) or `invalid`. Arbor books it as a note its agent reads, so the iterations after it know.
