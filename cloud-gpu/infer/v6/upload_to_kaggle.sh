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
# Prerequisites on this server (no root needed on an HPC login node):
#   python3 -m pip install --user kaggle
#   export PATH="$HOME/.local/bin:$PATH"
#   ~/.kaggle/kaggle.json       with {"username": "...", "key": "..."}
#       Kaggle -> avatar -> Settings -> API -> Create New API Token
#   If pip is unavailable, see the curl-only fallback at the bottom of this file.
#
# The dataset must be private or public - either works; the kernel reference below
# is what the relay needs. 200 MB uncompressed / ~60 MB gzipped is well inside the
# 20 GB dataset limit.
set -euo pipefail

FASTA="${1:-}"
DATASET_SLUG="${2:-amp-three-vote}"
# The licence stamped on the Kaggle dataset. Defaults to "other" on purpose: assigning
# CC0 to someone else's unpublished research data is a licensing decision this script
# has no business making. Set DATASET_LICENSE=CC0-1.0 (or any Kaggle licence id) only
# if you actually want that.
DATASET_LICENSE="${DATASET_LICENSE:-other}"
EXPECT_RECORDS="${EXPECT_RECORDS:-12665622}"
# Measured on the 2026-12-05 export (Slurm 127787): median 13, P90 30, P99 48.
# These differ from the 11/27/46 of the 160M-sequence deduplicated set - the
# three-vote subset is longer, because a longer peptide is likelier to satisfy
# three models at once. Passed as expectations, which preflight warns on and never
# blocks on; a hard failure here would reject the real file.
EXPECT_MEDIAN="${EXPECT_MEDIAN:-13}"
EXPECT_P90="${EXPECT_P90:-30}"
EXPECT_P99="${EXPECT_P99:-48}"
# Exact bucket counts from the R203 export. These are counted, not estimated, and
# they are the strongest identity check available before the bytes move: percentiles
# say "a file with a similar distribution", these say "this file".
EXPECT_LT13="${EXPECT_LT13:-6009092}"
EXPECT_13_30="${EXPECT_13_30:-5431376}"
EXPECT_GT30="${EXPECT_GT30:-1225154}"
# sha256 of the verified export; set EXPECT_SHA256="" to skip the check
EXPECT_SHA256="${EXPECT_SHA256:-27cc7bb6723ee0e2a132fd4ca51e7eb7e2ab802f9e1d7bb6023d26de536b1e1d}"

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
if ! command -v kaggle >/dev/null; then
  echo "ERROR: kaggle CLI not on PATH." >&2
  echo "  python3 -m pip install --user kaggle   # no root needed" >&2
  echo "  export PATH=\"\$HOME/.local/bin:\$PATH\"" >&2
  exit 3
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

echo "== 1/4 pre-flight"
if [[ -f "$HERE/preflight_fasta.py" ]]; then
  python3 "$HERE/preflight_fasta.py" "$FASTA" \
      --expect-records "$EXPECT_RECORDS" \
      --expect-median "$EXPECT_MEDIAN" --expect-p90 "$EXPECT_P90" --expect-p99 "$EXPECT_P99" \
      --expect-lt13 "$EXPECT_LT13" --expect-13-30 "$EXPECT_13_30" --expect-gt30 "$EXPECT_GT30" \
      ${EXPECT_SHA256:+--expect-sha256 "$EXPECT_SHA256"} \
    || { echo; echo "Pre-flight found a blocking problem (empty records, or too many" \
         "non-standard residues). Fix the file before uploading. Length or count" \
         "mismatches only warn, so they will not land here." >&2; exit 1; }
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
  "licenses": [{"name": "$DATASET_LICENSE"}]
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

# ---------------------------------------------------------------------------
# If pip is unavailable on the server (no root, or no network for PyPI), do not
# fight it. The zero-tooling path is:
#
#   1. on the server:  scp three_vote.fasta.gz you@your-laptop:/tmp/
#   2. in a browser:   kaggle.com -> Datasets -> New Dataset -> drag the file in
#                      -> title "amp-three-vote" -> Create
#   3. give the agent the ref shown on the dataset page (username/amp-three-vote)
#
# That needs nothing installed on the server and no credential leaves your machine.
# A 168 MB browser upload is well within Kaggle's dataset limits.
#
# Deliberately NOT included: a hand-written curl recipe for the Kaggle REST upload
# endpoint. The multipart contract (field name, zip-vs-raw, metadata part) would have
# to be guessed, and a wrong guess looks like a permissions failure and costs an hour
# of debugging. Use the CLI or the browser.
# ---------------------------------------------------------------------------
