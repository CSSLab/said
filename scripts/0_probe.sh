#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -f "$ROOT/scripts/train/env.sh" ] && source "$ROOT/scripts/train/env.sh"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

MODEL=${MODEL:-${MODEL_DIR:-Qwen/Qwen3.5-4B}}
THINKING=${THINKING:-1}
LAYER=${LAYER:-20}
DATA_DIR=${DATA_DIR:-$ROOT/data}
RUN_DIR=${RUN_DIR:-$ROOT/runs/probe}
PROBE_DIR=${PROBE_DIR:-$ROOT/runs/probes}
DOMAINS=${DOMAINS:-"math memory tau2"}

mkdir -p "$RUN_DIR" "$PROBE_DIR"
FIT_ARGS=()

for domain in $DOMAINS; do
    case "$domain" in
        math)
            python3 "$ROOT/scripts/probe/collect_cuts.py" rollouts \
                --domain math --model "$MODEL" --thinking "$THINKING" \
                --data "$DATA_DIR/deepscaler/train.parquet" \
                --out "$RUN_DIR/math_rollouts.jsonl"
            python3 "$ROOT/scripts/probe/collect_cuts.py" forced \
                --domain math --model "$MODEL" --thinking "$THINKING" \
                --rollouts "$RUN_DIR/math_rollouts.jsonl" \
                --out "$RUN_DIR/math_labels.jsonl"
            python3 "$ROOT/scripts/probe/collect_cuts.py" extract \
                --domain math --model "$MODEL" --thinking "$THINKING" \
                --rollouts "$RUN_DIR/math_rollouts.jsonl" \
                --labels "$RUN_DIR/math_labels.jsonl" \
                --layers all --out "$RUN_DIR/math_acts.npz"
            FIT_ARGS+=(--domain "math=$RUN_DIR/math_acts.npz")
            ;;
        memory)
            python3 "$ROOT/scripts/probe/collect_cuts.py" rollouts \
                --domain memory --model "$MODEL" --thinking "$THINKING" \
                --data "$DATA_DIR/memory/train.parquet" \
                --out "$RUN_DIR/memory_rollouts.jsonl"
            python3 "$ROOT/scripts/probe/collect_cuts.py" forced \
                --domain memory --model "$MODEL" --thinking "$THINKING" \
                --rollouts "$RUN_DIR/memory_rollouts.jsonl" \
                --out "$RUN_DIR/memory_labels.jsonl"
            python3 "$ROOT/scripts/probe/collect_cuts.py" extract \
                --domain memory --model "$MODEL" --thinking "$THINKING" \
                --rollouts "$RUN_DIR/memory_rollouts.jsonl" \
                --labels "$RUN_DIR/memory_labels.jsonl" \
                --layers all --out "$RUN_DIR/memory_acts.npz"
            FIT_ARGS+=(--domain "memory=$RUN_DIR/memory_acts.npz")
            ;;
        tau2)
            python3 "$ROOT/scripts/probe/collect_cuts.py" tau2 \
                --model "$MODEL" \
                --episodes-dir "${TAU2_EPISODES_DIR:-$RUN_DIR/tau2_episodes}" \
                --layers all --out "$RUN_DIR/tau2_acts.npz"
            FIT_ARGS+=(--domain "tau2=$RUN_DIR/tau2_acts.npz")
            ;;
        *)
            echo "unknown domain: $domain (expected: math | memory | tau2)" >&2
            exit 2
            ;;
    esac
done

python3 "$ROOT/scripts/probe/fit_probe.py" \
    "${FIT_ARGS[@]}" \
    --layer "$LAYER" \
    --out-dir "$PROBE_DIR" \
    --save-random-control
