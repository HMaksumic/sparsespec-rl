#!/usr/bin/env bash
# Copy results and logs back from an instance before stopping it (instance disks may not persist).
# Run LOCALLY:   scripts/prime/pull_results.sh root@<ip> [ssh_port] [label]
set -euo pipefail
HOST=${1:?usage: pull_results.sh user@host [port] [label]}
PORT=${2:-22}
LABEL=${3:-${HOST#*@}}
REMOTE_DIR=${REMOTE_DIR:-sparsespec-rl}
cd "$(git rev-parse --show-toplevel)"
DEST="results/remote/$LABEL"
mkdir -p "$DEST"
for d in results logs; do
  rsync -az --stats -e "ssh -p $PORT ${SSH_KEY:+-i $SSH_KEY}" "$HOST:$REMOTE_DIR/$d/" "$DEST/$d/" || echo "note: no $d/ on remote"
done
echo "copied to $DEST"
