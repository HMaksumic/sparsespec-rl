#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python_exe="${PYTHON:-python3}"
export PYTHONUTF8=1

case "${1:-}" in
    paper|paper-status|smoke|grpo-smoke)
        exec "$python_exe" tools/release_workflow.py "$@"
        ;;
    *)
        echo "GPU experiment reproduction:"
        echo "  bash reproduce.sh paper --dry-run"
        echo "  bash reproduce.sh paper --submit --yes --account ACCOUNT"
        echo "  bash reproduce.sh paper-status --out DIRECTORY"
        echo "  bash reproduce.sh smoke"
        echo "  bash reproduce.sh grpo-smoke"
        echo
        echo "For archived CPU reproduction, use bash reproduce_cpu.sh."
        exit 0
        ;;
esac
