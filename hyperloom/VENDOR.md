# Vendored sources

Each folder named below is a copy of another repository's tree at one commit. A script makes it, and nothing
here edits it. A section a source.

## Rules

- **A copy is an export.** Its source keeps a branch whose every commit is the export of one commit of its main
  branch, made and tested in the source. `exports:` names that branch, `commit:` the export, and `from:` the
  commit it was made from, which the export's own file `.export` names too.
- **A copy is its export's tree, whole:** every file, its content and its mode. Where the source keeps a file
  `.commit`, that file alone differs: the source holds a placeholder there, and the copy the commit's id.
- **Do not edit a copy, and add nothing to it.** A fix goes to the source first. Then the copy is made again,
  `bash scripts/vendor.sh <the section's heading> <a checkout of the source> <commit or tag>`, and the folder
  and this page are committed as one change.
- **A copy is read by this tree's checks as the rest of the tree is:** the lint and the formatter by this tree's
  settings, the code-metrics gate, the tests' collection and their runs, coverage and the scans. No setting
  names a copy's folder to pass it by. What a check finds is mended in the source, and the copy is made again.
- **A test holds each copy to `tree:`** (`scripts/tests/test_vendored.py`), with no network and no git. What a
  copy's own `.gitignore` names (a build, a cache) is left out of that comparison.
- **A copy's licence is its own:** its `LICENSE`, and its `THIRD_PARTY.md` for what is not AMD's. What it holds
  of other owners is declared in this tree's `REUSE.toml` too, and the same test holds that.
- **A new source gets its section here first,** by hand: its heading, `path:` (the copy's folder, one or two
  folders below `hyperloom`), `source:` and `exports:`. The script writes the rest. It replaces the folder
  whole, so it refuses a `path:` that is no copy's place.

## ruppell

A graph-aware GPU tracer.

path: hyperloom/tools/ruppell
source: https://github.com/AMD-AGI/ruppell
exports: rocm-only
commit: 024443d751082943ded209a2b5704b76f98c9620
from: d226993d38b86bdfa9888c9455fff222af0347f8
tree: 1a72bf439409585e0be2b9afe2d9d77f9debed6a
date: 2026-12-18

## arbor

The campaign engine: what searches for a better recipe.

path: hyperloom/campaign
source: https://github.com/AMD-AGI/Arbor
exports: hyperloom-cut
commit: c38a2cae7afb1b18ce40cf5b571d4c57fecf4a0e
from: 7785f9014dc0e948e7f7f35dfd9dd86cb2db1d2d
tree: 4fdfa01a55ee57cbfe5505b4925a38af0c2a731a
date: 2026-12-20
