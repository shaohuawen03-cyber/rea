#!/usr/bin/env bash
# Fetch the three-vote FASTA from a public GitHub repo and publish it as a Kaggle
# dataset. Runs on an Actions runner, because that is the only machine in this
# project that can reach both api.github.com and kaggle.com.
#
# The source lives as three ~64 MiB chunks on a tag, not as a release asset:
# neither side could reach uploads.github.com or objects.githubusercontent.com,
# so a release was never going to be fillable. Git blobs come over api.github.com.
#
# Every byte count and the checksum are checked before anything is published. If
# the assembled file is not the verified export, this exits non-zero and Kaggle is
# never touched.
#
# Environment:
#   SRC_REPO        owner/repo            (default shaohuawen03-cyber/0amp)
#   SRC_REF         branch or tag         (default three-vote-r203-handoff)
#   PARTS_DIR       directory in repo     (default .cache/three-vote-handoff)
#   EXPECT_BYTES    exact size            (default 168291387)
#   EXPECT_SHA256   exact sha256          (default 27cc7bb6...)
#   DATASET_SLUG    slug without owner    (default amp-three-vote)
#   DATASET_TITLE   dataset title
#   LICENCE         kaggle licence name   (default other - the owner decides)
#   DRY_RUN         1 to verify only      (default 0)
#   WORK_DIR        scratch dir           (default /tmp/tv)
#
# Requires either GH_TOKEN in the environment (fine for a public source too, it
# just raises the rate limit) or public read access, and for publishing a
# ~/.kaggle/kaggle.json or ~/.kaggle/access_token.
set -euo pipefail

SRC_REPO="${SRC_REPO:-shaohuawen03-cyber/0amp}"
SRC_REF="${SRC_REF:-three-vote-r203-handoff}"
PARTS_DIR="${PARTS_DIR:-.cache/three-vote-handoff}"
EXPECT_BYTES="${EXPECT_BYTES:-168291387}"
EXPECT_SHA256="${EXPECT_SHA256:-27cc7bb6723ee0e2a132fd4ca51e7eb7e2ab802f9e1d7bb6023d26de536b1e1d}"
DATASET_SLUG="${DATASET_SLUG:-amp-three-vote}"
DATASET_TITLE="${DATASET_TITLE:-AMP three-vote sORF candidates (R203)}"
LICENCE="${LICENCE:-other}"
DRY_RUN="${DRY_RUN:-0}"
WORK_DIR="${WORK_DIR:-/tmp/tv}"

say() { printf '\n=== %s\n' "$1"; }

say "1/5 resolve blobs in $SRC_REPO@$SRC_REF"
code="$(curl -sS -o /tmp/tree.json -w '%{http_code}' \
  ${GH_TOKEN:+-H "Authorization: Bearer $GH_TOKEN"} \
  -H "Accept: application/vnd.github+json" \
  "https://api.github.com/repos/$SRC_REPO/git/trees/$SRC_REF?recursive=1")"
echo "tree api: HTTP $code"
case "$code" in
  200) ;;
  401|403|404)
    echo "ERROR: $SRC_REPO@$SRC_REF is not readable (HTTP $code)." >&2
    echo "       The source repo is public only while its owner says so. A 403 with the" >&2
    echo "       default GITHUB_TOKEN means it has gone private again - that token is scoped" >&2
    echo "       to the consuming repo and cannot see another repo's contents." >&2
    echo "       Either make the source public for the length of this run, or pass a token" >&2
    echo "       that can read it as GH_TOKEN (ZEROAMP_TOKEN secret)." >&2
    exit 1 ;;
  *) echo "ERROR: tree api returned $code"; head -c 600 /tmp/tree.json; exit 1 ;;
esac

python3 - "$PARTS_DIR" <<'PY'
import json, os, sys
d = sys.argv[1].rstrip('/')
tree = json.load(open('/tmp/tree.json'))
if tree.get('truncated'):
    print('WARNING: tree listing truncated; using what came back')
parts = sorted((t['path'], t['sha'], t['size']) for t in tree['tree']
               if t['type'] == 'blob' and t['path'].startswith(d + '/'))
if not parts:
    sys.exit(f'ERROR: no blobs under {d}/')
total = 0
with open('/tmp/parts.txt', 'w') as fh:
    for path, sha, size in parts:
        print(f"  {os.path.basename(path):<40} {size:>12,}  {sha[:12]}")
        fh.write(f'{sha} {os.path.basename(path)} {size}\n')
        total += size
print(f"  {'total':<40} {total:>12,}  ({len(parts)} part(s))")
PY

say "2/5 download"
mkdir -p "$WORK_DIR"
: > "$WORK_DIR/parts.list"
while read -r sha name size; do
  echo "fetching $name ($size bytes)"
  # raw media type: base64 would inflate 64 MiB by a third for no reason
  curl -sSL --retry 3 --retry-delay 2 ${GH_TOKEN:+-H "Authorization: Bearer $GH_TOKEN"} \
    -H "Accept: application/vnd.github.raw" \
    "https://api.github.com/repos/$SRC_REPO/git/blobs/$sha" -o "$WORK_DIR/$name"
  got="$(stat -c%s "$WORK_DIR/$name")"
  [ "$got" = "$size" ] || { echo "ERROR: $name is $got bytes, tree said $size" >&2; exit 1; }
  printf '%s\n' "$WORK_DIR/$name" >> "$WORK_DIR/parts.list"
done < /tmp/parts.txt

F="$WORK_DIR/three_vote.fasta.gz"
: > "$F"
while read -r p; do cat "$p" >> "$F"; done < "$WORK_DIR/parts.list"
ls -l "$F"

say "3/5 verify identity"
got_bytes="$(stat -c%s "$F")"
got_sha="$(sha256sum "$F" | cut -d' ' -f1)"
echo "bytes  $got_bytes   (expect $EXPECT_BYTES)"
echo "sha256 $got_sha"
echo "expect $EXPECT_SHA256"
[ "$got_bytes" = "$EXPECT_BYTES" ] || { echo "ERROR: byte count mismatch" >&2; exit 1; }
[ "$got_sha" = "$EXPECT_SHA256" ] || { echo "ERROR: sha256 mismatch - not the verified bytes" >&2; exit 1; }
gzip -t "$F" && echo "gzip ok"

say "4/5 preflight"
python3 "$(dirname "$0")/preflight_fasta.py" "$F" --expect-sha256 "$EXPECT_SHA256" --json \
  | tee "$WORK_DIR/preflight.json"
python3 - "$WORK_DIR/preflight.json" <<'PY'
import json, sys
txt = open(sys.argv[1]).read()
obj = json.loads(txt[:txt.rindex('}') + 1])
b = obj['buckets']
print(f"records {obj['records']:,}  unique {obj['unique']:,}")
print(f"buckets <13 {b['lt13']:,} | 13-30 {b['13to30']:,} | >30 {b['gt30']:,}")
PY

if [ "$DRY_RUN" = "1" ]; then
  say "5/5 dry run - stopping before Kaggle"
  echo "verified only; nothing published"
  exit 0
fi

say "5/5 publish to Kaggle"
if [ -f "$HOME/.kaggle/kaggle.json" ]; then
  echo "credential: ~/.kaggle/kaggle.json present"
elif [ -f "$HOME/.kaggle/access_token" ]; then
  echo "credential: ~/.kaggle/access_token present"
else
  echo "ERROR: no Kaggle credential in \$HOME/.kaggle" >&2
  echo "       add KAGGLE_USERNAME+KAGGLE_KEY or KAGGLE_API_TOKEN as repo secrets" >&2
  exit 1
fi

DS="$WORK_DIR/ds"
mkdir -p "$DS"
cp "$F" "$DS/"

user="$(kaggle config view 2>/dev/null | awk -F': *' '/^username/{print $2; exit}' || true)"
user="${user:-${KAGGLE_USERNAME:-}}"
[ -n "$user" ] || { echo "ERROR: cannot resolve the Kaggle username from the credential" >&2; exit 1; }
echo "publishing as $user/$DATASET_SLUG"

TITLE="$DATASET_TITLE" ID="$user/$DATASET_SLUG" LIC="$LICENCE" python3 - <<'PY'
import json, os
json.dump({
    "title": os.environ["TITLE"],
    "id": os.environ["ID"],
    "licenses": [{"name": os.environ["LIC"]}],
}, open('/tmp/tv/ds/dataset-metadata.json', 'w'), indent=2)
PY
cat "$DS/dataset-metadata.json"

# create the first time, version afterwards; "already exists" is not a failure
if kaggle datasets create -p "$DS" --dir-mode zip; then
  echo "created $user/$DATASET_SLUG"
else
  echo "create returned non-zero - trying version (dataset probably exists)"
  kaggle datasets version -p "$DS" --dir-mode zip \
    -m "R203 three-vote, 12,665,622 sequences, sha256 ${EXPECT_SHA256:0:12}"
  echo "versioned $user/$DATASET_SLUG"
fi

echo
echo "DATASET REF: $user/$DATASET_SLUG"
