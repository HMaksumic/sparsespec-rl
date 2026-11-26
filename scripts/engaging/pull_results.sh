#!/usr/bin/env bash
# Copy results (on cluster scratch, via the results/ link) and logs back. Run LOCALLY.
#   scripts/engaging/pull_results.sh [subpath]      e.g.  smoke/1234567
# Never deletes anything, locally or remotely.
set -euo pipefail
HOST=${ENGAGING_HOST:-engaging}
REMOTE_DIR=${REMOTE_DIR:-sparsespec-rl}
SUB=${1:-}
cd "$(git rev-parse --show-toplevel)"
DEST="results/remote/engaging"
mkdir -p "$DEST/results/$SUB" "$DEST/logs"
rsync -az --stats -e "ssh -o BatchMode=yes" "$HOST:$REMOTE_DIR/results/$SUB/" "$DEST/results/$SUB/"
rsync -az --stats -e "ssh -o BatchMode=yes" "$HOST:$REMOTE_DIR/logs/" "$DEST/logs/"
echo "copied to $DEST"
