#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

BUNDLE_DIR="$PWD/termux-arm64-prebuilt"
if [[ -d "$BUNDLE_DIR/vendor" && -d "$BUNDLE_DIR/wheels" ]]; then
    BUNDLE_PYTHONPATH="$BUNDLE_DIR/vendor"
    for wheel in "$BUNDLE_DIR"/wheels/*.whl; do
        [[ -f "$wheel" ]] && BUNDLE_PYTHONPATH="$BUNDLE_PYTHONPATH:$wheel"
    done
    export PYTHONPATH="$BUNDLE_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "Error: Termux Python is missing. Run ./install-termux-deps.sh first." >&2
    exit 1
fi

export DEVICE=cpu
export TERMUX_ARM64=1

if ! policy_output=$(python3 runtime/termux_preflight.py --shell); then
    echo "Error: Termux ARM64 CPU preflight failed." >&2
    echo "Run: python3 runtime/termux_preflight.py" >&2
    exit 1
fi

while IFS='=' read -r name value; do
    case "$name" in
        TILE_SIZE|CPU_THREADS|MAX_CONCURRENT_JOBS)
            export "$name=$value"
            ;;
    esac
done <<< "$policy_output"

exec python3 main.py
