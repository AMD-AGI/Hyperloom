#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Make the copy of one vendored source, at one commit, and write what names it into the source's section of the
# pin file (hyperloom/VENDOR.md): the commit, the commit it was made from, its tree and its date.
#
#   bash scripts/vendor.sh <a section of the pin file> <a checkout of its source> <commit or tag>
#
# Which source, and where its copy goes, is the pin file's to say. A source's section is written there first, by
# hand: its heading, and the lines path: (the copy's folder in this tree), source: (the repository's address) and
# exports: (the branch of the source that holds its exports); trunk: names the source's main branch when it is
# not main. This script names no source.
#
# The copy's folder is replaced whole. So before anything is asked or removed, a path: that is no copy's place
# is refused: one that is not one or two folders below hyperloom, one that is or lies below a link, and a folder
# that is there already and is neither an earlier copy nor a page alone.
#
# What is copied is an export. The source keeps a branch whose every commit is the export of one commit of its
# main branch, made and tested in the source. The export's tree says which commit in a file, .export, whose last
# line is that commit's id. The copy is such a commit's tree, whole: every file, its content and its mode. Where
# the source keeps a file .commit, a placeholder that an archive fills in, that file alone differs: it holds the
# commit's id here. Nothing is added to the folder and nothing in it is edited: a change goes to the source
# first, and this script is run again. scripts/tests/test_vendored.py holds the copy to its section's tree.
#
# A copy must be one its source can give again. So the source's own address is asked, afresh: the commit must be
# on its exports' branch, and the commit it was made from on its main branch. A commit that only the checkout
# has, or only another remote of it, or only a branch that may be deleted, is refused, and so is a tree that is
# no export. A tag goes into the section when the source has it on that commit.
#
# Where this tree is a repository, the script ends in an error when an ignore rule of the tree would hide a file
# of the copy from a plain git add: what is committed must be the copy, whole.
#
# The licence lint reads the licence texts in this tree's own LICENSES folder, not a copy's. So a text the copy
# brings in its LICENSES folder and this tree lacks is added to the tree's, as the copy has it, and the script
# says which; a text the tree has stays as it is. Where the tree has a REUSE.toml, the script ends by running
# the lint (reuse lint) on the tree with the copy in it, and a lint that does not pass is its error: what a copy
# asks of the tree's licence file and texts is found here, before a commit.
#
# VENDOR_ROOT names another tree to work in than the one this script is in (the tests use it).
set -euo pipefail

usage="usage: vendor.sh <a section of hyperloom/VENDOR.md> <a checkout of its source> <commit or tag>"
name=${1:?$usage}
src=${2:?$usage}
ref=${3:?$usage}

fail() {
    echo "$*" >&2
    exit 1
}

# The tree's root in one form, however it was given: with a slash at its end, or by a path from here.
root=${VENDOR_ROOT:-$(dirname "$0")/..}
root=$(cd "$root" 2> /dev/null && pwd) || fail "no such tree: ${VENDOR_ROOT:-$(dirname "$0")/..}"
pin=$root/hyperloom/VENDOR.md

# What a line of the source's section says: what follows `<its name>: `, without the white space around it.
setting() {
    awk -v name="## $name" -v key="$1: " '
        { sub(/\r$/, "") }
        /^## / { on = ($0 == name) }
        on && index($0, key) == 1 {
            value = substr($0, length(key) + 1)
            gsub(/^[ \t]+|[ \t]+$/, "", value)
            print value
            exit
        }
    ' "$pin"
}

# Refuse a folder that is no copy's place. The folder is replaced whole, so one wrong word in a section must not
# cost a tree: the place is one or two folders below hyperloom, by plain names; neither it nor a folder above
# it is a link, which would lead out of this tree; and a folder that is there already is an earlier copy (it
# holds a .export) or holds no more than its page. A place that is not there yet is made, and the folder above
# it too when that is not there either.
a_copy_s_place() {
    local part=$path more
    if ! [[ $path =~ ^hyperloom(/[A-Za-z0-9_][A-Za-z0-9._-]*){1,2}$ ]]; then
        fail "refusing: path: $path is no copy's place (one or two folders below hyperloom, by plain names)"
    fi
    # Each folder from the place up to hyperloom: the path's own parts, so the walk ends whatever the root is.
    while [ "$part" != . ]; do
        [ ! -L "$root/$part" ] || fail "refusing: $part is a link, and a copy's place is in this tree"
        part=$(dirname "$part")
    done
    [ -e "$root/$path" ] || return 0
    [ -d "$root/$path" ] || fail "refusing: $path is there and is no folder"
    [ ! -f "$root/$path/.export" ] || return 0
    more=$(find "$root/$path" -mindepth 1 ! -path "$root/$path/README.md" -print -quit)
    [ -z "$more" ] || fail "refusing: $path is no earlier copy and holds more than a page: ${more#"$root"/}"
}

# The head of a branch at the source's own address, asked now.
head_of() {
    git -C "$src" fetch --quiet "$source" "refs/heads/$1" || fail "could not ask $source for its branch $1"
    git -C "$src" rev-parse --verify --quiet "FETCH_HEAD^{commit}"
}

# Put the lines that name the copy into the source's section, in the place of the ones it has: at the section's
# end, before the blank lines that close it. Every other line of the page stays as it is.
write_record() {
    {
        echo "commit: $commit"
        echo "from: $from"
        [ -z "$tag" ] || echo "tag: $tag"
        echo "tree: $tree"
        echo "date: $date"
    } > "$tmp/record"
    awk -v name="## $name" -v record="$tmp/record" '
        function put(   line) { while ((getline line < record) > 0) print line; close(record) }
        function blanks(   i) { for (i = 0; i < held; i++) print ""; held = 0 }
        { sub(/\r$/, "") }
        /^## / { if (on) put(); blanks(); on = ($0 == name); print; next }
        on && /^(commit|from|tag|tree|date): / { next }
        $0 == "" { held++; next }
        { blanks(); print }
        END { if (on) put(); blanks() }
    ' "$pin" > "$tmp/pin"
    cat "$tmp/pin" > "$pin"
}

[ -f "$pin" ] || fail "no pin file at $pin: write the source's section there first (path:, source:, exports:)"
path=$(setting path)
source=$(setting source)
exports=$(setting exports)
trunk=$(setting trunk)
trunk=${trunk:-main}
if [ -z "$path" ] || [ -z "$source" ] || [ -z "$exports" ]; then
    fail "the section \`$name\` of $pin must name path:, source: and exports:"
fi
a_copy_s_place
dest=$root/$path

at_exports=$(head_of "$exports")
at_trunk=$(head_of "$trunk")
commit=$(git -C "$src" rev-parse --verify --quiet "${ref}^{commit}") || fail "unknown commit in $src: $ref"
git -C "$src" merge-base --is-ancestor "$commit" "$at_exports" \
    || fail "refusing: $commit is not on $exports of $source"

# The export says which commit of the source's main branch it was made from.
made=$(git -C "$src" show "$commit:.export" 2> /dev/null | tr -d '\r') \
    || fail "refusing: $commit holds no .export, so it is no export of the source's $trunk"
from=$(echo "$made" | sed '/^[[:space:]]*$/d' | tail -n 1)
case $from in
    *[!0-9a-f]* | "") from= ;;
esac
[ "${#from}" -eq 40 ] || fail "refusing: the last line of .export in $commit is no commit's id"
if ! git -C "$src" cat-file -e "$from^{commit}" 2> /dev/null \
    || ! git -C "$src" merge-base --is-ancestor "$from" "$at_trunk"; then
    fail "refusing: $commit says it was made from $from, which is not on $trunk of $source"
fi

tree=$(git -C "$src" rev-parse "${commit}^{tree}")
date=$(git -C "$src" log -1 --format=%cd --date=short "$commit")
tag=$(git -C "$src" ls-remote --tags "$source" \
    | awk -v commit="$commit" '$1 == commit && !seen++ { print $2 }' \
    | sed -e 's|^refs/tags/||' -e 's|\^{}$||')

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/tree"
git -C "$src" -c core.autocrlf=false archive --format=tar "$commit" | tar -x -C "$tmp/tree"
if [ -f "$tmp/tree/.commit" ] && [ "$(cat "$tmp/tree/.commit")" != "$commit" ]; then
    fail "refusing: the archive's .commit does not hold $commit; does the source still mark it export-subst?"
fi

rm -rf "$dest"
mkdir -p "$dest"
(cd "$tmp/tree" && tar -cf - .) | tar -x -C "$dest"
write_record

# The copy's licence texts that this tree lacks, added to the tree's own folder of them.
added=""
for text in "$dest"/LICENSES/*; do
    [ -f "$text" ] || continue
    if [ ! -e "$root/LICENSES/$(basename "$text")" ]; then
        mkdir -p "$root/LICENSES"
        cp "$text" "$root/LICENSES/"
        added="$added LICENSES/$(basename "$text")"
    fi
done

echo "vendored $name $commit${tag:+ ($tag)}, tree $tree, of $date"
echo "an export of $from, on $exports of $source"
echo "its section: $pin"
[ -z "$added" ] || echo "added to this tree, from the copy's own licence texts:$added"
executable=$(git -C "$src" ls-tree -r "$commit" | awk '$1 == "100755" { print $4 }')
if [ -n "$executable" ]; then
    echo "executable in the source; a checkout that keeps no file modes needs, before the commit,"
    echo "  git update-index --chmod=+x on each:"
    echo "$executable" | sed "s|^|  $path/|"
fi

# A plain `git add` leaves out, without a word, a file that an ignore rule of this tree names, and what is
# committed would then not be the source's tree. So where this tree is a repository, git is asked, and a copy
# with such a file ends in an error that names it.
hidden=""
if git -C "$root" rev-parse --is-inside-work-tree > /dev/null 2>&1; then
    hidden=$(cd "$root" && find "$path" ! -type d | git check-ignore --stdin || true)
fi
if [ -n "$hidden" ]; then
    echo "the copy is made, and an ignore rule of this tree hides these files of it from a plain git add:" >&2
    echo "$hidden" | sed 's|^|  |' >&2
    fail "add each with git add -f, or mend the rule: a copy committed without them is not its source's tree"
fi

# The licence lint, on the tree with the copy in it. A tree with no REUSE.toml has nothing to lint.
if [ -f "$root/REUSE.toml" ]; then
    if ! command -v reuse > /dev/null 2>&1; then
        echo "reuse is not installed here: run \`reuse lint\` in the tree before the commit"
    elif (cd "$root" && reuse lint > "$tmp/lint" 2>&1); then
        echo "reuse lint passes on the tree with the copy"
    else
        echo "the copy is made, and the licence lint does not pass on the tree with it:" >&2
        { grep -E '^\* ' "$tmp/lint" || tail -n 20 "$tmp/lint"; } | sed 's|^|  |' >&2
        fail "mend the tree's REUSE.toml or its LICENSES (scripts/tests/test_vendored.py says what a copy asks)"
    fi
fi
