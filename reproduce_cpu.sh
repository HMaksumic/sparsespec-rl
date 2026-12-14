#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python_exe="${PYTHON:-python3}"
export PYTHONUTF8=1

case "${1:-results}" in
    results)
        if [[ $# -gt 0 ]]; then shift; fi
        exec "$python_exe" scripts/reproduce_headlines.py "$@"
        ;;
    check|figures)
        exec "$python_exe" tools/release_workflow.py "$@"
        ;;
    *)
        echo "Usage: bash reproduce_cpu.sh [results|check|figures]"
        exit 2
        ;;
esac
