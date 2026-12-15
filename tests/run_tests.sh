#!/usr/bin/env bash
# Run the dex-rl test suite.
#
# Default: fast unit tests via pytest (no Isaac Sim required).
#
# Usage:
#   scripts/run_tests.sh                  # unit tests only
#   scripts/run_tests.sh --integration    # also run Isaac Sim integration tests
#   scripts/run_tests.sh -k normalizer    # any extra args go to pytest
#
# Environment:
#   PYTHON         python interpreter to use (default: python)
#   ISAAC_SIM_ENV  conda env that has Isaac Sim installed (default: env_isaaclab)

set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"
ISAAC_SIM_ENV="${ISAAC_SIM_ENV:-env_isaaclab}"
RUN_INTEGRATION=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --integration) RUN_INTEGRATION=1; shift ;;
        --help|-h)
            sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) break ;;
    esac
done

echo "=== Running unit tests (pytest tests/) ==="
"$PYTHON" -m pytest tests/ "$@"

if [[ "$RUN_INTEGRATION" -eq 1 ]]; then
    echo ""
    echo "=== Running Isaac Sim integration tests ==="
    ISAAC_SETUP="${ISAAC_SETUP:-${ISAACLAB_PATH:-$HOME/IsaacLab}/_isaac_sim/setup_conda_env.sh}"
    if [[ ! -f "$ISAAC_SETUP" ]]; then
        echo "Isaac Sim setup not found at $ISAAC_SETUP"
        echo "Set ISAAC_SETUP to the correct path and re-run."
        exit 1
    fi

    failed=()
    for t in tests/test_*_integration.py; do
        echo ""
        echo "--- $t ---"
        if ! conda run -n "$ISAAC_SIM_ENV" --no-capture-output bash -c \
                "source '$ISAAC_SETUP' && python '$t'"; then
            failed+=("$t")
        fi
    done

    if [[ ${#failed[@]} -gt 0 ]]; then
        echo ""
        echo "Integration tests FAILED:"
        printf '  %s\n' "${failed[@]}"
        exit 1
    fi
fi

echo ""
echo "All tests passed."
