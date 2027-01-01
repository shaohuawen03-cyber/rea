#!/usr/bin/env bash
# Run ON THE SERVER. Answers "which transfer path is actually open here?" without
# printing a single credential.
#
# The three questions that decide everything:
#   1. Is the git remote HTTPS or SSH?  SSH-only means git push works but the GitHub
#      API is unreachable with that key, so a release cannot be created or filled.
#   2. Do api.github.com / uploads.github.com answer from here?  Push working does not
#      imply either: push uses a different host and a different permission.
#   3. Does the existing auth carry write?  Read `permissions.push` from the repo
#      object rather than guessing from the fact that a push once succeeded.
#
# Redaction is by construction: the token is read into a variable and only ever
# interpolated into a header. Nothing echoes it, and the remote URL goes through a
# sed that replaces everything between `//` and `@`.
#
#   ./check_transfer_paths.sh                    # inspects the repo in $PWD
#   ./check_transfer_paths.sh /path/to/repo owner/repo
#
# Exit 0 = a path is open (the report says which), 1 = nothing is open, 2 = bad args.
set -uo pipefail

REPO_DIR="${1:-$PWD}"
TARGET_REPO="${2:-}"
cd "$REPO_DIR" 2>/dev/null || { echo "ERROR: no such directory: $REPO_DIR" >&2; exit 2; }

redact() { sed -E 's#(://)[^@/]*@#\1***:***@#g'; }
say()  { printf '%-34s %s\n' "$1" "$2"; }
ok()   { printf '  %-32s \033[32m%s\033[0m\n' "$1" "$2"; }
bad()  { printf '  %-32s \033[31m%s\033[0m\n' "$1" "$2"; }
warn() { printf '  %-32s \033[33m%s\033[0m\n' "$1" "$2"; }

echo "=== 1. git remote (credentials redacted) ==="
if ! URL="$(git remote get-url origin 2>/dev/null)"; then
  echo "  no 'origin' remote in $REPO_DIR"
  URL=""
else
  echo "  $(printf '%s' "$URL" | redact)"
fi

PROTO="other"
case "$URL" in
  https://*) PROTO="https" ;;
  git@*|ssh://*) PROTO="ssh" ;;
  "") PROTO="none" ;;
esac
say "protocol" "$PROTO"

HAS_INLINE_TOKEN="no"
[[ "$URL" == https://*"@"* ]] && HAS_INLINE_TOKEN="yes"
say "inline token in URL" "$HAS_INLINE_TOKEN"

if [[ -z "$TARGET_REPO" && "$PROTO" == "https" ]]; then
  TARGET_REPO="$(printf '%s' "$URL" | sed -E 's#^https://([^/]+/)?([^/]+)/([^/]+?)(\.git)?$#\2/\3#')"
fi
say "repo under test" "${TARGET_REPO:-<unknown>}"

CRED=""
if [[ "$PROTO" == "https" ]]; then
  if [[ "$HAS_INLINE_TOKEN" == "yes" ]]; then
    # strip scheme, take userinfo, keep the secret half only
    CRED="$(printf '%s' "$URL" | sed -E 's#^https://##; s#/.*$##' | sed -E 's#^[^:]*:##')"
  else
    CRED="$(git config --get credential.helper >/dev/null 2>&1 && echo "helper" || echo "")"
    [[ "$CRED" == "helper" ]] && CRED="__HELPER__"
  fi
fi
say "credential available" "$([[ -n "$CRED" ]] && echo yes || echo no)"

echo
echo "=== 2. endpoint reachability ==="
for host in api.github.com uploads.github.com objects.githubusercontent.com \
            www.kaggle.com github.com; do
  code="$(curl -sS -o /dev/null -m 12 -w '%{http_code}' "https://$host/" 2>/dev/null)"
  case "$code" in
    2*|3*|401|403|404|405) ok "$host" "$code (reachable)" ;;
    000|"")               bad "$host" "unreachable" ;;
    *)                    warn "$host" "$code" ;;
  esac
done

echo
echo "=== 3. does this credential carry write? ==="
if [[ -n "$CRED" && "$CRED" != "__HELPER__" && -n "$TARGET_REPO" ]]; then
  hdr=(-H "Authorization: Bearer $CRED" -H "Accept: application/vnd.github+json")
  body="$(curl -sS -m 20 "${hdr[@]}" "https://api.github.com/repos/$TARGET_REPO" 2>/dev/null)"
  login="$(printf '%s' "$body" | python3 -c 'import sys,json;print(json.load(sys.stdin).get("full_name",""))' 2>/dev/null)"
  perms="$(printf '%s' "$body" | python3 -c 'import sys,json;p=json.load(sys.stdin).get("permissions") or {};print(("push" if p.get("push") else "read") if p else "unknown")' 2>/dev/null)"
  # classic PATs expose scope; fine-grained tokens do not. Never print the token.
  scopes="$(curl -sS -o /dev/null -D - -m 20 "${hdr[@]}" https://api.github.com/user 2>/dev/null \
            | tr -d '\r' | awk 'tolower($1)=="x-oauth-scopes:"{ $1=""; sub(/^ /,""); print }')"
  say "repo readable" "${login:-no}"
  if [[ "$perms" == "push" ]]; then ok "permissions.push" "true - releases likely allowed"
  elif [[ "$perms" == "read" ]]; then bad "permissions.push" "false - cannot create releases"
  else warn "permissions.push" "${perms:-unknown}"; fi
  say "token scopes" "${scopes:-<not exposed: fine-grained token>}"
else
  warn "credential test" "skipped (needs an inline HTTPS token and a repo name)"
fi

echo
echo "=== 4. tooling available here ==="
for t in git python3 pip3 kaggle rclone gh curl gzip sha256sum; do
  if command -v "$t" >/dev/null 2>&1; then ok "$t" "$(command -v "$t")"; else bad "$t" "absent"; fi
done
if command -v python3 >/dev/null 2>&1; then
  say "python version" "$(python3 -V 2>&1)"
  python3 -c 'import sys; sys.exit(0 if sys.version_info>=(3,8) else 1)' \
    && ok "python >= 3.8" "yes" || bad "python >= 3.8" "no"
  python3 -m pip --version >/dev/null 2>&1 \
    && ok "pip module" "usable (pip install --user may work)" \
    || bad "pip module" "absent"
fi
if command -v kaggle >/dev/null 2>&1; then
  [[ -f "$HOME/.kaggle/kaggle.json" ]] \
    && ok "kaggle credential" "present" || bad "kaggle credential" "~/.kaggle/kaggle.json missing"
fi

echo
echo "=== verdict ==="
VERDICT=0
if [[ "$PROTO" == "https" ]] && curl -sS -o /dev/null -m 8 "https://api.github.com/" 2>/dev/null; then
  echo "  PATH D may be open: HTTPS remote + api.github.com reachable."
  echo "    Still needs: write on the source repo, uploads.github.com reachable (step 2),"
  echo "    and a ZEROAMP_TOKEN secret on the consuming repo."
  [[ "$(curl -sS -o /dev/null -m 8 -w '%{http_code}' https://uploads.github.com/ 2>/dev/null)" == "000" ]] \
    && { echo "    BUT uploads.github.com is unreachable here -> asset upload will fail."; VERDICT=1; }
elif [[ "$PROTO" == "ssh" ]]; then
  echo "  PATH D is closed: SSH-only remote. git push works, the GitHub API does not,"
  echo "  and a 168 MB file exceeds the 100 MB per-file git limit. Use path A or B"
  echo "  (kaggle CLI on this host, or scp to a laptop and upload in the browser)."
  VERDICT=1
else
  echo "  No usable GitHub path from this host. Use path A or B."
  VERDICT=1
fi
if command -v kaggle >/dev/null 2>&1 && [[ -f "$HOME/.kaggle/kaggle.json" ]]; then
  echo "  PATH A is open RIGHT NOW: kaggle CLI + credential present. Fastest option."
  VERDICT=0
elif command -v python3 >/dev/null 2>&1 && python3 -m pip --version >/dev/null 2>&1; then
  echo "  PATH A is one command away: python3 -m pip install --user kaggle"
  VERDICT=0
else
  echo "  PATH B (scp + browser) remains available and needs nothing installed."
  VERDICT=0
fi
echo
echo "Paste this output back. It contains no credential."
exit "$VERDICT"
