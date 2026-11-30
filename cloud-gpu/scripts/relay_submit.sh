#!/usr/bin/env bash
# relay_submit.sh — append a new run job to queue.json and push it, safely.
#
# The gpu-relay bot commits to the same branch while a job is running, so a plain
# `git push` from a stale checkout is rejected. This refetches and restarts the
# whole edit on rejection instead of trying to merge the file.
#
# Usage: relay_submit.sh <job-json-file> [branch]
set -euo pipefail

JOB_FILE="${1:?path to a JSON file holding one job object}"
BRANCH="${2:-$(git rev-parse --abbrev-ref HEAD)}"

for attempt in 1 2 3 4 5; do
  git fetch -q origin "$BRANCH"
  git reset --hard -q "origin/$BRANCH"

  python3 - "$JOB_FILE" <<'PY'
import json, sys
from datetime import datetime, timezone

job = json.load(open(sys.argv[1]))
path = 'cloud-gpu/jobs/queue.json'
q = json.load(open(path))
now = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

if any(j['id'] == job['id'] for j in q['jobs']):
    raise SystemExit(f"job {job['id']} already in the queue - not re-adding")

# A job that copies a template inherits its kernel_slug, and two jobs sharing a slug
# means the second push *overwrites* the first kernel ("Kernel version 2"). That
# happened: a quota probe cloned from dualamp-v6-r4 replaced the training kernel
# mid-queue. The slug must always be either explicit or derived from the job id.
slug = job.get('kernel_slug') or ''
if slug and slug != job['id']:
    raise SystemExit(
        f"job {job['id']} declares kernel_slug={slug!r}. Two jobs sharing a slug "
        f"overwrite each other's kernel; set kernel_slug={job['id']!r} or drop the field.")
job['kernel_slug'] = job['id']

job.setdefault('status', 'pending')
job.setdefault('created_at_utc', now)
job.setdefault('workflow_run', None)
q['jobs'].append(job)
q['updated_at_utc'] = now
q['updated_at_ts_utc'] = now
json.dump(q, open(path, 'w'), indent=2, ensure_ascii=False)
print(f"queued {job['id']} (provider={job.get('provider')}, "
      f"slug={job.get('kernel_slug') or job.get('script_path')})")
PY

  git add cloud-gpu/jobs/queue.json
  git commit -q -m "v6: queue ${JOB_ID:-job}"
  if git push -q origin "HEAD:${BRANCH}"; then
    echo "pushes on attempt ${attempt}"
    exit 0
  fi
  echo "push rejected (attempt ${attempt}); refetching"
  sleep 15
done

echo "giving up after 5 attempts" >&2
exit 1
