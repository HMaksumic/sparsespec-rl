#!/usr/bin/env bash
# Copy this repo (including .git, so results record the commit) to an instance.
# Run LOCALLY:   scripts/prime/push.sh root@<ip> [ssh_port]
# Get the IP/port from `prime pods status <pod-id>` or the web console. SSH_KEY=<path> to pick a key.
# Doesn't delete anything on the remote, so code written on the box is never wiped.
set -euo pipefail
HOST=${1:?usage: push.sh user@host [port]}
PORT=${2:-22}
REMOTE_DIR=${REMOTE_DIR:-sparsespec-rl}
cd "$(git rev-parse --show-toplevel)"
[ -z "$(git status --porcelain --untracked-files=no)" ] || echo "note: uncommitted changes; remote results will record dirty=true"
rsync -az --stats \
  --exclude results/ --exclude logs/ --exclude env.sh --exclude __pycache__/ \
  --exclude .pytest_cache/ --exclude .DS_Store --exclude .venv/ \
  -e "ssh -p $PORT ${SSH_KEY:+-i $SSH_KEY}" ./ "$HOST:$REMOTE_DIR/"
echo "pushed to $HOST:$REMOTE_DIR. On the box: cd $REMOTE_DIR && SSRL_INSTANCE_TYPE='...' bash scripts/prime/setup.sh"
