#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python_exe="${PYTHON:-python3}"

if ! command -v "$python_exe" >/dev/null; then
    echo "Python 3.10+ required." >&2
    exit 2
fi

export PYTHONUTF8=1

case "${1:-results}" in
    results)
        if [[ $# -gt 0 ]]; then shift; fi
        exec "$python_exe" scripts/reproduce_headlines.py "$@"
        ;;
    -h|--help|help)
        echo "Quick CPU reproduction:"
        echo "  bash reproduce.sh"
        echo "  bash reproduce.sh results [--out DIR]"
        echo
        exec "$python_exe" tools/release_workflow.py --help
        ;;
    *)
        exec "$python_exe" tools/release_workflow.py "$@"
        ;;
esac
