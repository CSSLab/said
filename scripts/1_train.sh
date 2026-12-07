#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -f "$ROOT/scripts/train/env.sh" ] && source "$ROOT/scripts/train/env.sh"

if [ $# -lt 1 ]; then
    echo "usage: MODE=said|grpo|length|random $0 <math|memory|tau2> [verl overrides...]" >&2
    exit 2
fi
DOMAIN=$1
shift

export MODE=${MODE:-said}
export MODEL=${MODEL:-${MODEL_DIR:-Qwen/Qwen3.5-4B}}
export THINKING=${THINKING:-1}
LAYER=${LAYER:-20}
PROBE_DIR=${PROBE_DIR:-$ROOT/runs/probes}

if [ "$MODE" = "said" ] && [ -z "${SAID_PROBE:-}" ]; then
    export SAID_PROBE="$PROBE_DIR/probe_${DOMAIN}_L${LAYER}.pt"
elif [ "$MODE" = "random" ] && [ -z "${SAID_PROBE:-}" ]; then
    export SAID_PROBE="$PROBE_DIR/probe_random_${DOMAIN}_L${LAYER}.pt"
fi

case "$DOMAIN" in
    math)
        export SAID_TREF=${SAID_TREF:-228}
        exec bash "$ROOT/scripts/train/train_math.sh" "$@"
        ;;
    memory)
        export SAID_TREF=${SAID_TREF:-1051}
        exec bash "$ROOT/scripts/train/train_memory.sh" "$@"
        ;;
    tau2)
        export SAID_TREF=${SAID_TREF:-9.2}
        exec bash "$ROOT/scripts/train/train_tau2.sh" "$@"
        ;;
    *)
        echo "unknown domain: $DOMAIN (expected: math | memory | tau2)" >&2
        exit 2
        ;;
esac
