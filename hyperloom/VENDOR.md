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
