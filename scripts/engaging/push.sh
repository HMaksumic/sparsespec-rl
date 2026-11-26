#!/usr/bin/env bash
# Copy this repo (with .git, so results record the commit) to Engaging. Run LOCALLY.
# Uses the SSH ControlMaster alias "engaging". BatchMode: fails instead of prompting for Duo.
# Never deletes remote files (no --delete); results/, logs/ and env.sh on the cluster are untouched.
set -euo pipefail
HOST=${ENGAGING_HOST:-engaging}
REMOTE_DIR=${REMOTE_DIR:-sparsespec-rl}
cd "$(git rev-parse --show-toplevel)"
[ -z "$(git status --porcelain --untracked-files=no)" ] || echo "note: uncommitted changes; cluster results will record dirty=true"
rsync -az --stats \
  --exclude results --exclude logs/ --exclude env.sh --exclude __pycache__/ \
  --exclude .pytest_cache/ --exclude .DS_Store --exclude .venv/ --exclude '*.egg-info/' \
  -e "ssh -o BatchMode=yes" ./ "$HOST:$REMOTE_DIR/"
echo "pushed to $HOST:$REMOTE_DIR"
