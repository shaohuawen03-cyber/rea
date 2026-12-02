#!/usr/bin/env python3
"""Add jobs to queue.json safely, given that the relay also commits to that file.

Why this exists: every time I edited queue.json by hand and pushed, the relay's
"gpu-relay: publish results" commit landed on the same file in between and the rebase
conflicted. Hand-merging a 1,000-entry JSON array is a good way to drop a job silently.

The safe order is: reset to the remote tip, append if absent, push, and retry the whole
thing on rejection. That is what relay_submit.sh does for a single job - this does it for
a batch and keeps the idempotency check, which is the part that matters: adding the same
poll twice would burn a GPU slot, and dropping one loses a run.

Usage
-----
  queue_add.py --branch arena/85a1409e-rea --jobs jobs.json
  (jobs.json: {"jobs": [ {...}, {...} ]} or a bare list)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

QUEUE = "cloud-gpu/jobs/queue.json"
#: A status poll is idempotent and cheap, but a run job is not: adding one twice spends a
#: real GPU allocation. Refusing on id match covers both.
PROTECT_STATUSES = {"pushed_async", "completed", "running"}


def sh(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="JSON file with the jobs to append")
    ap.add_argument("--branch", required=True)
    ap.add_argument("--message", default="queue: add jobs")
    ap.add_argument("--attempts", type=int, default=6)
    args = ap.parse_args()

    payload = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    jobs = payload["jobs"] if isinstance(payload, dict) else payload
    if not jobs:
        print("no jobs to add")
        return 0

    seen: set[str] = set()
    for j in jobs:
        if j["id"] in seen:
            print(f"duplicate id within the batch: {j['id']}")
            return 2
        seen.add(j["id"])
        slug = j.get("kernel_slug") or j["id"]
        if slug != j["id"]:
            print(f"{j['id']}: kernel_slug {slug!r} != id - two jobs sharing a slug "
                  "overwrite each other's kernel")
            return 2
        j["kernel_slug"] = j["id"]

    for attempt in range(1, args.attempts + 1):
        sh(["git", "fetch", "-q", "origin", args.branch])
        # Take the relay's version wholesale. Any local queue edits are re-applied below
        # from the jobs file, which is the only state worth keeping.
        sh(["git", "reset", "--hard", "-q", f"origin/{args.branch}"])

        path = Path(QUEUE)
        queue = json.loads(path.read_text(encoding="utf-8"))
        existing = {j["id"]: j for j in queue["jobs"]}

        added, skipped = [], []
        for j in jobs:
            prev = existing.get(j["id"])
            if prev is not None:
                # Idempotent: if it is already there in any live state, leave it alone.
                if prev.get("status") in PROTECT_STATUSES or prev.get("mode") == "run":
                    skipped.append(j["id"])
                    continue
                # A poll that already ran can legitimately be re-issued; replace in place
                # rather than stacking duplicates under the same id.
                queue["jobs"] = [x for x in queue["jobs"] if x["id"] != j["id"]]
            now = utcnow()
            j.setdefault("status", "pending")
            j.setdefault("created_at_utc", now)
            j.setdefault("workflow_run", None)
            queue["jobs"].append(j)
            added.append(j["id"])

        if not added:
            print(f"nothing to add (already queued: {skipped})")
            return 0

        queue["updated_at_utc"] = utcnow()
        path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        print(f"attempt {attempt}: adding {added}; skipping {skipped}")

        sh(["git", "add", QUEUE])
        sh(["git", "-c", "user.name=arena-agent",
            "-c", "user.email=agent@arena",
            "commit", "-q", "-m", args.message], check=False)
        pushed = sh(["git", "push", "-q", "origin", f"HEAD:{args.branch}"], check=False)
        if pushed.returncode == 0:
            print("pushed")
            return 0
        print(f"push rejected (attempt {attempt}); the relay committed in between, retrying")
        time.sleep(10)

    print("could not push after several attempts", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
