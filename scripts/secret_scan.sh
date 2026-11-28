#!/usr/bin/env bash
# Scan the git history and every file git could commit (tracked, or new and not ignored).
# Ignored files such as .env hold real keys on purpose and never reach git, so they are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
gitleaks git --redact -v .
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git ls-files -z -co --exclude-standard | while IFS= read -r -d '' f; do
  if [ -f "$f" ]; then
    mkdir -p "$tmp/$(dirname "$f")"
    cp "$f" "$tmp/$f"
  fi
done
gitleaks dir --redact -v "$tmp"
echo "secret scan clean"
