#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_exe="${PYTHON:-python3}"
if ! command -v "$python_exe" >/dev/null; then
  echo "Python 3.10+ required. Activate the environment from the README or set PYTHON." >&2
  exit 2
fi
export PYTHONUTF8=1
exec "$python_exe" tools/release_workflow.py "$@"
