#!/usr/bin/env bash
set -euo pipefail

# Clean-clone acceptance test: verifies env -u PYTHONPATH make targets work end-to-end.
REPO_SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

git clone --quiet "$REPO_SRC" "$TMP_DIR/repo"
cd "$TMP_DIR/repo"

START_TS="$(date +%s)"
env -u PYTHONPATH make install
env -u PYTHONPATH make batch
env -u PYTHONPATH make bench-quick
env -u PYTHONPATH make verify
env -u PYTHONPATH make install-dev
env -u PYTHONPATH make test
END_TS="$(date +%s)"

ELAPSED="$((END_TS - START_TS))"
echo "CLEAN_CLONE_SECONDS=${ELAPSED}"
if [ "$ELAPSED" -ge 180 ]; then
  echo "ERROR: Clean-clone setup+run exceeded 180s (${ELAPSED}s)" >&2
  exit 1
fi
