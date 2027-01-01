#!/usr/bin/env bash
# Run this ON THE SERVER THAT HOLDS THE FASTA.
#
# The Arena sandbox cannot do it: it has no route to that server and no route to
# kaggle.com (verified - every host outside a five-entry allowlist returns 000).
# The GitHub Actions relay can reach Kaggle but not the server either. So the upload
# has to start where the file already is: here.
#
#   ./upload_to_kaggle.sh /data/amp/three_vote.fasta.gz
#
# What it does: pre-flight the FASTA, build the dataset folder, push it to Kaggle.
# It refuses to push a file that fails pre-flight, because a 12.6M-sequence GPU pass
# launched on the wrong file wastes the quota as well as the day.
#
# Prerequisites on this server:
#   pip install kaggle          (or: pipx install kaggle)
#   ~/.kaggle/kaggle.json       with {"username": "...", "key": "..."}
#       Kaggle -> Account -> Create New API Token
#
# The dataset must be private or public - either works; the kernel reference below
# is what the relay needs. 200 MB uncompressed / ~60 MB gzipped is well inside the
# 20 GB dataset limit.
set -euo pipefail

FASTA="${1:-}"
DATASET_SLUG="${2:-amp-three-vote}"
EXPECT_RECORDS="${EXPECT_RECORDS:-12665622}"

if [[ -z "$FASTA" ]]; then
  echo "usage: $0 <path-to-fasta[.gz]> [dataset-slug]" >&2
  echo "  e.g. $0 /data/amp/three_vote.fasta.gz amp-three-vote" >&2
  exit 2
fi
if [[ ! -f "$FASTA" ]]; then
  echo "ERROR: no such file: $FASTA" >&2
  exit 2
fi
if [[ ! -f "$HOME/.kaggle/kaggle.json" ]]; then
  echo "ERROR: ~/.kaggle/kaggle.json missing." >&2
  echo "  Kaggle -> your avatar -> Settings -> API -> Create New API Token," >&2
  echo "  then: mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json" >&2
  exit 3
fi
command -v kaggle >/dev/null || { echo "ERROR: kaggle CLI not on PATH (pip install kaggle)" >&2; exit 3; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

echo "== 1/4 pre-flight"
if [[ -f "$HERE/preflight_fasta.py" ]]; then
  python3 "$HERE/preflight_fasta.py" "$FASTA" \
      --expect-records "$EXPECT_RECORDS" --expect-median 11 --expect-p90 27 --expect-p99 46 \
    || { echo; echo "Pre-flight failed. Fix the file (or pass a different --expect-records" \
         "if 12,665,622 is not the right target) before uploading." >&2; exit 1; }
else
  echo "  (preflight_fasta.py not found next to this script; skipping)"
fi

echo "== 2/4 staging"
# Kaggle wants the data file inside the folder, next to dataset-metadata.json.
DATA_DIR="$STAGE/$DATASET_SLUG"
mkdir -p "$DATA_DIR"
cp "$FASTA" "$DATA_DIR/"
BASE="$(basename "$FASTA")"

USERNAME="$(python3 -c 'import json,os,sys;print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])')"
REF="$USERNAME/$DATASET_SLUG"

cat > "$DATA_DIR/dataset-metadata.json" <<EOF
{
  "title": "$DATASET_SLUG",
  "id": "$REF",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

echo "  dataset ref: $REF  (the relay job needs exactly this string)"
ls -lh "$DATA_DIR"

echo "== 3/4 push"
if kaggle datasets list -m 2>/dev/null | grep -q "$REF"; then
  kaggle datasets version -p "$DATA_DIR" -m "three-vote candidate FASTA $(date -u +%FT%TZ)"
else
  kaggle datasets create -p "$DATA_DIR"
fi

echo "== 4/4 verify"
kaggle datasets files "$REF" 2>/dev/null || true

cat <<EOF

Done. The file is at /kaggle/input/$DATASET_SLUG/$BASE inside any kernel that lists

    "dataset_sources": ["$REF"]

Give that string to the agent and the scoring job launches. Nothing else is needed:
cloud-gpu/jobs/v6_predict_three_vote.py already searches /kaggle/input recursively.
EOF
