#!/usr/bin/env bash
# Step 1 of the review-pr skill: collect the PR evidence every later step reads.
#
# usage: fetch.sh <PR-NUMBER> [WORK_DIR [EXPECTED_HEAD [EXPECTED_BASE_TIP]]]
# Writes the artifacts listed in SKILL.md into WORK_DIR and prints WORK_DIR last.
# Anything that cannot be collected exits non-zero with the reason: reviewing on
# partial evidence produces a confident review of a diff nobody read.

set -euo pipefail

die() {
  echo "fetch.sh: $1" >&2
  exit 1
}

[ "$#" -ge 1 ] && [ "$#" -le 4 ] \
  || die "usage: fetch.sh <PR-NUMBER> [WORK_DIR [EXPECTED_HEAD [EXPECTED_BASE_TIP]]]"
case "$1" in
  '' | *[!0-9]*) die "usage: fetch.sh <PR-NUMBER> [WORK_DIR [EXPECTED_HEAD [EXPECTED_BASE_TIP]]]" ;;
esac

PR="$1"
WORK="${2:-/tmp/hl-review-$PR}"
EXPECTED_HEAD="${3:-}"
EXPECTED_BASE_TIP="${4:-}"
command -v gh >/dev/null 2>&1 || die "gh (GitHub CLI) is required"
command -v python3 >/dev/null 2>&1 || die "python3 is required"

REPO="${HL_REPO:-$(gh repo view --json nameWithOwner --jq .nameWithOwner 2>/dev/null || true)}"
[ -n "$REPO" ] || die "cannot resolve the repository: run inside a checkout or set HL_REPO=owner/name"

mkdir -p "$WORK"

# The skill's version and the reviewer's model, which the card's Checked line names. The version is this directory's
# tree hash at HEAD, so two cards that name the same one ran the same skill text; uncommitted edits to it add +dirty.
SKILL_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SKILL_TREE=$(git -C "$SKILL_DIR" rev-parse --short=12 HEAD:./) \
  || die "cannot name this skill's version: $SKILL_DIR is not in a git checkout"
if [ -n "$(git -C "$SKILL_DIR" status --porcelain -- .)" ]; then
  SKILL_TREE="$SKILL_TREE+dirty"
fi
printf 'skill: %s\nmodel: %s\n' "$SKILL_TREE" "${ANTHROPIC_MODEL:-${PR_REVIEW_MODEL:-unknown}}" > "$WORK/skill.txt"

# GitHub computes mergeability lazily: the first read of a cold PR returns UNKNOWN and only
# starts the background job. Queried once, meta.txt says UNKNOWN for every PR nobody looked at
# recently, and the conflict check in SKILL.md Step 8 then never fires on a conflicting PR.
for attempt in 1 2 3 4 5; do
  gh pr view "$PR" --repo "$REPO" \
    --json number,title,author,state,headRefOid,baseRefName,baseRefOid,url,mergeable,labels \
    --template '{{printf "number: %v\ntitle: %v\nauthor: %v\nstate: %v\nhead: %v\nbase_ref: %v\nbase_tip: %v\nurl: %v\nmergeable: %v\n" .number .title .author.login .state .headRefOid .baseRefName .baseRefOid .url .mergeable}}{{range .labels}}{{printf "label: %v\n" .name}}{{end}}' \
    > "$WORK/meta.txt" || die "gh pr view failed for #$PR"
  grep -q '^mergeable: UNKNOWN$' "$WORK/meta.txt" || break
  # A merged or closed PR has no mergeability to compute and stays UNKNOWN for good; only an
  # open one is expected to settle. Re-reviewing a merged PR is a supported case, so it must
  # not be the thing that aborts the fetch.
  grep -q '^state: OPEN$' "$WORK/meta.txt" || break
  [ "$attempt" = 5 ] && die "GitHub did not settle mergeability for open #$PR; rerun rather than review the conflict axis blind"
  sleep 3
done

sed -n 's/^title: //p' "$WORK/meta.txt" > "$WORK/title.txt"
HEAD_SHA=$(sed -n 's/^head: //p' "$WORK/meta.txt")
BASE_TIP=$(sed -n 's/^base_tip: //p' "$WORK/meta.txt")
[ -n "$HEAD_SHA" ] && [ -n "$BASE_TIP" ] || die "PR metadata carries no head sha or base sha"
[ -z "$EXPECTED_HEAD" ] || [ "$HEAD_SHA" = "$EXPECTED_HEAD" ] \
  || die "head mismatch: expected $EXPECTED_HEAD, got $HEAD_SHA"
[ -z "$EXPECTED_BASE_TIP" ] || [ "$BASE_TIP" = "$EXPECTED_BASE_TIP" ] \
  || die "base tip mismatch: expected $EXPECTED_BASE_TIP, got $BASE_TIP"

gh pr view "$PR" --repo "$REPO" --json body --jq '.body // ""' > "$WORK/body.txt"

# The merge base, never the base-branch tip. A diff taken against the tip attributes
# every commit main gained since the branch point to this PR, which is how a
# pre-existing behaviour gets reported as a regression (rule V1).
#
# Resolved from the base sha the PR recorded, not from the base branch name: once the PR is
# merged, the branch contains its commits, so the merge base against the branch is the head
# itself and the diff comes back empty. Re-reviewing a merged PR is a supported case.
BASE_SHA=$(gh api "repos/$REPO/compare/$BASE_TIP...$HEAD_SHA" --jq '.merge_base_commit.sha')
case "$BASE_SHA" in
  [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]*) ;;
  *) die "no merge base for $BASE_TIP...$HEAD_SHA" ;;
esac
printf '%s\n' "$BASE_SHA" > "$WORK/base.txt"

# Both endpoints that list a PR's commits return the OLDEST ones and stop: gh pr view at 100,
# compare at 250. X2 cares about the newest commit, the one that pushed the description out of
# date, so a silent stop would hide exactly the commit the rule is about. Say what was dropped
# and name the head commit, which is the newest by definition.
gh api "repos/$REPO/compare/$BASE_SHA...$HEAD_SHA" \
  --jq '.total_commits, (.commits[].commit.message | split("\n")[0])' > "$WORK/.commits.raw"
TOTAL_COMMITS=$(head -1 "$WORK/.commits.raw")
tail -n +2 "$WORK/.commits.raw" > "$WORK/commits.txt"
rm -f "$WORK/.commits.raw"
# X9 reads whole messages: a trailer is how a link to an internal discussion reaches the base branch's history.
gh api "repos/$REPO/compare/$BASE_SHA...$HEAD_SHA" \
  --jq '.commits[] | "--- \(.sha)\n\(.commit.message)"' > "$WORK/messages.txt"
LISTED_COMMITS=$(wc -l < "$WORK/commits.txt" | tr -d ' ')
if [ "$LISTED_COMMITS" -lt "$TOTAL_COMMITS" ]; then
  HEAD_MESSAGE=$(gh api "repos/$REPO/commits/$HEAD_SHA" --jq '.commit.message')
  printf '# TRUNCATED: %s of %s commits listed, oldest first. Head commit: %s\n' \
    "$LISTED_COMMITS" "$TOTAL_COMMITS" "${HEAD_MESSAGE%%$'\n'*}" >> "$WORK/commits.txt"
  printf '# TRUNCATED: %s of %s messages listed, oldest first; the head commit follows.\n--- %s\n%s\n' \
    "$LISTED_COMMITS" "$TOTAL_COMMITS" "$HEAD_SHA" "$HEAD_MESSAGE" >> "$WORK/messages.txt"
fi

gh api -H "Accept: application/vnd.github.v3.diff" \
  "repos/$REPO/compare/$BASE_SHA...$HEAD_SHA" > "$WORK/diff.txt"
[ -s "$WORK/diff.txt" ] || die "the diff against $BASE_SHA is empty"

# files.txt and numstat.txt come from diff.txt rather than a second API call, so the
# three can never disagree about which paths this review covers.
awk '
  function flush() {
    if (path != "") {
      if (binary) printf "-\t-\t%s\n", path
      else printf "%d\t%d\t%s\n", add, del, path
    }
    path = ""; add = 0; del = 0; binary = 0; inhunk = 0; apath = ""
  }
  /^diff --git / { flush(); i = index($0, " b/"); if (i > 0) path = substr($0, i + 3); next }
  /^@@/ { inhunk = 1; next }
  !inhunk && /^--- / { apath = substr($0, 5); next }
  !inhunk && /^\+\+\+ / {
    bpath = substr($0, 5)
    if (bpath != "/dev/null") path = substr(bpath, 3)
    else if (apath != "/dev/null") path = substr(apath, 3)
    next
  }
  !inhunk && /^Binary files / { binary = 1; next }
  inhunk && /^\+/ { add++; next }
  inhunk && /^-/ { del++; next }
  END { flush() }
' "$WORK/diff.txt" > "$WORK/numstat.txt"
cut -f3- "$WORK/numstat.txt" > "$WORK/files.txt"
[ -s "$WORK/files.txt" ] || die "the diff names no changed path"
python3 "$SKILL_DIR/risk.py" <(cat "$WORK/files.txt"; sed -n 's/^rename from //p' "$WORK/diff.txt") \
  > "$WORK/risk.txt" || die "risk.py could not grade the changed paths"

grep -E '(^|/)tests/' "$WORK/files.txt" > "$WORK/testfiles.txt" || : > "$WORK/testfiles.txt"

# E3 turns on one number: production lines added minus deleted, src/, hyperloom/ and examples/multi-run/ outside
# tests/. Binary rows carry "-" instead of a count and are not arithmetic, so they are excluded and reported
# separately.
awk -F'\t' '
  $1 == "-" { binary++; next }
  $3 ~ /^(src|hyperloom|examples\/multi-run)\// && $3 !~ /(^|\/)tests?\// { added += $1; deleted += $2; files++ }
  END {
    printf "production files: %d\nadded: %d\ndeleted: %d\nnet: %+d\nbinary excluded: %d\n",
      files, added, deleted, added - deleted, binary
  }
' "$WORK/numstat.txt" > "$WORK/netlines.txt"


# The X family's mechanical input, the counterpart of testfiles.txt for the T family. An empty
# docfiles.txt beside a changed hyperloom/ or examples/multi-run/ file is the shape X3 fires on, so the emptiness is the signal.
grep -E '(^|/)docs/|(^|/)prompts/|\.md$|\.rst$' "$WORK/files.txt" > "$WORK/docfiles.txt" \
  || : > "$WORK/docfiles.txt"

# Queried by head sha, not by PR: gh pr checks reports the PR's checks whatever commit
# they ran against, so a green from an earlier push reads as a pass for the current one.
# Commit statuses too -- an external reporter posts a status, not a check run, and
# missing it turns a failing required status into an invisible pass.
printf '# check runs at head %s\n' "$HEAD_SHA" > "$WORK/ci.txt"
gh api --paginate "repos/$REPO/commits/$HEAD_SHA/check-runs" \
  --jq '.check_runs[] | [.name, (.conclusion // .status), .html_url] | @tsv' >> "$WORK/ci.txt"
gh api --paginate "repos/$REPO/commits/$HEAD_SHA/status" \
  --jq '.statuses[] | [.context, .state, (.target_url // "")] | @tsv' >> "$WORK/ci.txt"

# Only the author, users with write access and this bot reach comments.txt, so an outside comment
# cannot steer the review. Each entry names its time: the three lists are written one after another,
# so their order does not tell a re-review which card came last (references/re-review.md).
raw=$(mktemp -d)
trap 'rm -rf "$raw"' EXIT
gh api --paginate --slurp "repos/$REPO/pulls/$PR/reviews" | jq -s '[.[][][]]' > "$raw/reviews.json"
gh api --paginate --slurp "repos/$REPO/pulls/$PR/comments" | jq -s '[.[][][]]' > "$raw/inline.json"
gh api --paginate --slurp "repos/$REPO/issues/$PR/comments" | jq -s '[.[][][]]' > "$raw/issue.json"

PR_AUTHOR=$(sed -n 's/^author: //p' "$WORK/meta.txt")
# jq writes CRLF on some platforms; a login carrying CR matches no author and makes the
# permission URL below unparseable, which empties comments.txt without failing the fetch.
# Two shapes cost this block a silent failure already. A bare `perm=$(gh api ...)` trips errexit
# on any non-zero exit, so the test below it never ran and the fetch died with no message on the
# 404 it means to accept -- `Copilot`, which GitHub's code review posts under, 404s here. And a
# loop on the left of a pipe runs in a subshell, where `die` ends only that subshell.
jq -r '.[].user.login' "$raw"/{reviews,inline,issue}.json | tr -d '\015' | sort -u > "$raw/logins.txt"
: > "$raw/trusted.txt"
while IFS= read -r login; do
  if [ "$login" = "$PR_AUTHOR" ] || [ "$login" = 'github-actions[bot]' ]; then
    printf '%s\n' "$login" >> "$raw/trusted.txt"
    continue
  fi
  # A 404 is the valid negative: not a collaborator. Any other failure -- a rate limit, a network
  # drop -- must not read as one, or comments.txt silently loses entries the review is required
  # to settle, which is the shape the CR strip above already cost once.
  if perm=$(gh api "repos/$REPO/collaborators/$login/permission" --jq .permission 2>"$raw/perm.err"); then
    case "$perm" in
      admin | write) printf '%s\n' "$login" >> "$raw/trusted.txt" ;;
    esac
  elif ! grep -q 'HTTP 404' "$raw/perm.err"; then
    die "cannot resolve $login's permission: $(tr -d '\r' < "$raw/perm.err" | tail -1)"
  fi
done < "$raw/logins.txt"
jq -Rsc 'split("\n") | map(select(length > 0))' < "$raw/trusted.txt" > "$raw/trusted.json"

jq -nr --slurpfile t "$raw/trusted.json" '
  def trusted: select(.user.login | IN($t[0][]));
  (input[] | trusted | select((.body // "") != "")
    | "[REVIEW \(.user.login) \(.state) \(.submitted_at // "pending")]\n\(.body)\n"),
  (input[] | trusted
    | "[INLINE \(.user.login) \(.created_at)] \(.path):\(.line // .original_line // 0)\n\(.body)\n"),
  (input[] | trusted | "[COMMENT \(.user.login) \(.created_at)]\n\(.body)\n")' \
  "$raw"/{reviews,inline,issue}.json > "$WORK/comments.txt"

# Other open PRs whose changed paths intersect this one's (rule V4). One query: gh
# returns each open PR's file list, and the intersection is computed locally rather
# than with one REST call per PR.
OPEN_PR_LIMIT=100
gh pr list --repo "$REPO" --state open --limit "$OPEN_PR_LIMIT" \
  --json number,title,url,files,changedFiles > "$raw/openprs.json"
LISTED_PRS=$(jq length "$raw/openprs.json")
# gh stops short of the limit only when it ran out of open PRs, so only a full list needs the total.
OPEN_PRS=$LISTED_PRS
if [ "$LISTED_PRS" -ge "$OPEN_PR_LIMIT" ]; then
  # shellcheck disable=SC2016  # $owner and $name are GraphQL variables, not shell ones
  OPEN_PRS=$(gh api graphql -f owner="${REPO%%/*}" -f name="${REPO#*/}" \
    -f query='query($owner: String!, $name: String!) {
      repository(owner: $owner, name: $name) { pullRequests(states: OPEN) { totalCount } } }' \
    --jq '.data.repository.pullRequests.totalCount')
  case "$OPEN_PRS" in
    '' | *[!0-9]*) die "cannot read the open-PR count for $REPO" ;;
  esac
fi
# shellcheck disable=SC2016  # $p is a jq variable, not a shell one
jq -r '.[] | . as $p | $p.files[].path
       | [$p.number, $p.title, $p.url, ., ($p.files | length), $p.changedFiles] | @tsv' \
  "$raw/openprs.json" > "$raw/openprs.tsv"
# gh lists only the newest OPEN_PR_LIMIT open PRs and the first 100 files of each. A PR past
# the limit, or a larger PR overlapping this one on file 101, is then invisible here, and an
# empty openprs.txt reads as "no in-flight conflict" (rule V4), so each cut is named in a
# PARTIAL line rather than dropped.
awk -v self="$PR" -F'\t' '
  NR == FNR { want[$0] = 1; next }
  $1 == self { next }
  { if ($5 < $6) cut[$1] = $6 }
  ($4 in want) {
    key = $1
    if (!(key in seen)) { seen[key] = 1; order[++n] = key; title[key] = $2; url[key] = $3 }
    count[key]++
    paths[key] = paths[key] "    " $4 "\n"
  }
  END {
    for (i = 1; i <= n; i++) {
      k = order[i]
      printf "#%s  %d overlapping file(s)  %s  %s\n%s", k, count[k], title[k], url[k], paths[k]
    }
    for (k in cut)
      printf "# PARTIAL: #%s changes %s files, only its first 100 were compared\n", k, cut[k]
  }
' "$WORK/files.txt" "$raw/openprs.tsv" > "$WORK/openprs.txt"
if [ "$LISTED_PRS" -lt "$OPEN_PRS" ]; then
  printf '# PARTIAL: %s has %s open PRs, only the newest %s were compared\n' \
    "$REPO" "$OPEN_PRS" "$LISTED_PRS" >> "$WORK/openprs.txt"
fi

for artifact in meta.txt title.txt body.txt diff.txt files.txt numstat.txt netlines.txt commits.txt \
  messages.txt base.txt ci.txt comments.txt testfiles.txt docfiles.txt openprs.txt skill.txt risk.txt; do
  printf '%-16s %s line(s)\n' "$artifact" "$(wc -l < "$WORK/$artifact" | tr -d ' ')"
done

printf '%s\n' "$WORK"
