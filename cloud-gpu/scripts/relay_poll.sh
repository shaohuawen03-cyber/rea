#!/usr/bin/env bash
# relay_poll.sh — append a status+output poll pair for a Kaggle/Colab job and push it.
#
# Why this exists: the gpu-relay bot pushes results (cloud-gpu/results/**) to the same
# branch, so a naive `git push` of queue.json loses the race and is rejected. This script
# fetches + hard-resets to origin first, regenerates the poll entries, and retries the
# push a few times. It never rebases (queue.json is append-only, so resetting is safe).
#
# Usage: relay_poll.sh <job-id> <poll-round> [branch]
set -euo pipefail

JOB="${1:?job id}"
ROUND="${2:?poll round}"
BRANCH="${3:-$(git rev-parse --abbrev-ref HEAD)}"

for attempt in 1 2 3 4 5; do
  git fetch -q origin "$BRANCH"
  git reset --hard -q "origin/$BRANCH"

  python3 - "$JOB" "$ROUND" <<'PY'
import json, sys, copy
from datetime import datetime, timezone

job, rnd = sys.argv[1], sys.argv[2]
path = 'cloud-gpu/jobs/queue.json'
q = json.load(open(path))
now = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

base = next((j for j in q['jobs'] if j['id'] == job), None)
if base is None:
    raise SystemExit(f'no job template named {job}')

for suffix, mode in ((f'-s{rnd}', 'status'), (f'-f{rnd}', 'output')):
    if any(j['id'] == job + suffix for j in q['jobs']):
        continue
    e = copy.deepcopy(base)
    e.update({'id': job + suffix, 'mode': mode, 'kernel_slug': job,
              'status': 'pending', 'created_at_utc': now,
              'note': f'poll {rnd}', 'wait': False})
    for k in ('extra_pip', 'accelerator', 'serve_minutes', 'timeout_sec', 'inline_json'):
        e.pop(k, None)
    q['jobs'].append(e)

q['updated_at_utc'] = now
q['updated_at_ts_utc'] = now
json.dump(q, open(path, 'w'), indent=2, ensure_ascii=False)

ids = [j['id'] for j in q['jobs'] if j['id'].startswith(job)]
print(f"poll {rnd}: {len(ids)} entries for {job}")
PY

  if git diff --quiet -- cloud-gpu/jobs/queue.json; then
    echo "nothing to push (poll already present)"
    exit 0
  fi

  git add cloud-gpu/jobs/queue.json
  git commit -q -m "chore(relay): ${JOB} poll ${ROUND}"

  if git push -q origin "HEAD:${BRANCH}"; then
    echo "pushed on attempt ${attempt}"
    exit 0
  fi
  echo "push rejected (attempt ${attempt}); refetching"
  sleep 15
done

echo "giving up after 5 attempts" >&2
exit 1
