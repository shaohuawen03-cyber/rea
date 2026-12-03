#!/usr/bin/env bash
# Fetch the v9 (and C1) outputs, then decide the pre-registered branch.
#
# The relay copies a kernel's whole output tree into cloud-gpu/results/<job-id>/{arm_*/,...}
# when the job's mode is "output". The per-arm reports and the per-peptide score files are
# what the verdict needs; everything else (logs, npz) is kept beside them.
#
# Usage: cloud-gpu/scripts/v9_fetch_and_judge.sh [branch]
set -uo pipefail

BRANCH="${1:-arena/85a1409e-rea}"
RES="cloud-gpu/results"
PY="${PY:-python3}"

fetch () {  # $1 = kernel slug already pushed
  local slug="$1"
  echo "== fetching $slug =="
  echo "{\"id\": \"${slug}-out\", \"provider\": \"kaggle\", \"mode\": \"output\",
         \"script_path\": \"\", \"script_args\": [], \"accelerator\": \"none\",
         \"extra_pip\": [], \"serve_minutes\": 10.0, \"wait\": false, \"timeout_sec\": 2400,
         \"env\": {}, \"status\": \"pending\", \"target_kernel_slug\": \"$slug\"}" > /tmp/out.json
  $PY cloud-gpu/scripts/queue_add.py --branch "$BRANCH" --jobs /tmp/out.json \
      --message "queue: fetch $slug output" | tail -2
  # the relay needs a couple of minutes: workflow dispatch, download, commit
  for _ in $(seq 1 20); do
    sleep 20
    git fetch -q origin "$BRANCH" && git merge -q --ff-only "origin/$BRANCH" 2>/dev/null
    if [ -f "$RES/${slug}-out/result.json" ]; then
      $PY - "$RES/${slug}-out/result.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("  copied:", len(d.get("copied_files") or []), "files")
for f in (d.get("copied_files") or [])[:12]:
    print("   ", f)
PY
      return 0
    fi
    echo "  waiting for the relay to publish ${slug}-out"
  done
  echo "  !! ${slug}-out never appeared; check the workflow run"
  return 1
}

find_report () {  # $1 = slug, $2 = report basename
  find "$RES/$1" -maxdepth 3 -name "$2" 2>/dev/null | head -1
}

# The twin's kernel is -r3: the first id never got one (Kaggle's 2-session cap refused the
# push while recording it as pushed_async) and -r2 died before training.
for slug in v9-m6-20261203 v9-m6concat-20261203-r3 v8-c1b-20261203; do
  if [ ! -d "$RES/$slug-out" ]; then
    fetch "$slug" || echo "   (continuing; the verdict will say what is missing)"
  fi
done

REPORTS=()
for spec in "v9-m6-20261203:v9_report.json" "v9-m6concat-20261203-r3:v9_report.json" \
            "v8-c1b-20261203:v8_report.json"; do
  slug="${spec%%:*}"; name="${spec##*:}"
  hit="$(find_report "$slug" "$name")"
  if [ -n "$hit" ]; then REPORTS+=("$hit"); echo "report: $hit"; else echo "MISSING: $slug/$name"; fi
done

SCORED=()
# v9 writes one file per arm; v8's control arm writes one file with M1/M2/M3 as columns, so
# the column has to be named explicitly or the pairing would be refused for looking ambiguous
for spec in "M6:v9-m6-20261203:v9_scores_M6.csv.gz" \
            "M6_CONCAT:v9-m6concat-20261203-r3:v9_scores_M6_CONCAT.csv.gz" \
            "C1:v8-c1b-20261203:v8_scores_C1.csv.gz:M3"; do
  arm="${spec%%:*}"; rest="${spec#*:}"; slug="${rest%%:*}"; name="${rest##*:}"
  hit="$(find "$RES/$slug" -maxdepth 3 -name "$name" 2>/dev/null | head -1)"
  if [ -n "$hit" ]; then SCORED+=("$arm=$hit"); echo "scores: $arm -> $hit"; else echo "MISSING scores: $slug/$name"; fi
done

if [ ${#REPORTS[@]} -eq 0 ]; then
  echo "no reports yet - nothing to judge"
  exit 3
fi

ARGS=("${REPORTS[@]}")
if [ ${#SCORED[@]} -gt 0 ]; then ARGS+=(--scores "${SCORED[@]}"); fi
echo
echo "== verdict =="
PYTHONPATH="$PWD/cloud-gpu/jobs" $PY cloud-gpu/scripts/v9_verdict.py "${ARGS[@]}" \
  --json "$RES/v9_verdict_$(date -u +%Y%m%dT%H%M%SZ).json"
