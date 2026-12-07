#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -f "$ROOT/scripts/train/env.sh" ] && source "$ROOT/scripts/train/env.sh"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

STEP=${1:-all}
BASE_MODEL=${BASE_MODEL:-${MODEL_DIR:-Qwen/Qwen3.5-4B}}
POLICY_MODEL=${POLICY_MODEL:-$BASE_MODEL}
DOMAIN=${DOMAIN:-math}
THINKING=${THINKING:-1}
LAYER=${LAYER:-20}
RUN_DIR=${RUN_DIR:-$ROOT/runs/probe}
PROBE_DIR=${PROBE_DIR:-$ROOT/runs/probes}
EVAL_DIR=${EVAL_DIR:-$ROOT/runs/eval}
MECH_DIR=${MECH_DIR:-$ROOT/runs/analysis}
PROBE=${SAID_PROBE:-$PROBE_DIR/probe_${DOMAIN}_L${LAYER}.pt}

run_continuation() {
    mkdir -p "$MECH_DIR"
    python3 "$ROOT/scripts/analysis/continuation_test.py" sample \
        --domain "$DOMAIN" --model "$BASE_MODEL" --thinking "$THINKING" \
        --rollouts "$RUN_DIR/${DOMAIN}_rollouts.jsonl" \
        --labels "$RUN_DIR/${DOMAIN}_labels.jsonl" \
        --out "$MECH_DIR/${DOMAIN}_continuations.jsonl"
    python3 "$ROOT/scripts/analysis/continuation_test.py" score \
        --continuations "$MECH_DIR/${DOMAIN}_continuations.jsonl" \
        --out "$MECH_DIR/${DOMAIN}_continuation_auroc.json"
}

run_probe_sweep() {
    mkdir -p "$MECH_DIR"
    local args=()
    for d in ${DOMAINS:-"math memory tau2"}; do
        [ -f "$RUN_DIR/${d}_acts.npz" ] && args+=(--domain "${d}=$RUN_DIR/${d}_acts.npz")
    done
    python3 "$ROOT/scripts/analysis/probe_sweep.py" layers "${args[@]}" --out "$MECH_DIR/layer_sweep.json"
    python3 "$ROOT/scripts/analysis/probe_sweep.py" transfer "${args[@]}" --layer "$LAYER" --out "$MECH_DIR/transfer_L${LAYER}.json"
}

run_token_decomposition() {
    mkdir -p "$MECH_DIR"
    local rollouts=${POLICY_ROLLOUTS:-$EVAL_DIR/${DOMAIN}_$(basename "$POLICY_MODEL")/rollouts.jsonl}
    python3 "$ROOT/scripts/probe/collect_cuts.py" forced \
        --domain "$DOMAIN" --model "$POLICY_MODEL" --thinking "$THINKING" \
        --rollouts "$rollouts" --out "$MECH_DIR/${DOMAIN}_policy_labels.jsonl"
    python3 "$ROOT/scripts/probe/collect_cuts.py" extract \
        --domain "$DOMAIN" --model "$POLICY_MODEL" --thinking "$THINKING" \
        --rollouts "$rollouts" --labels "$MECH_DIR/${DOMAIN}_policy_labels.jsonl" \
        --layers "$LAYER" --out "$MECH_DIR/${DOMAIN}_policy_own.npz"
    python3 "$ROOT/scripts/analysis/token_decomposition.py" \
        --rollouts "$rollouts" \
        --keys "$MECH_DIR/${DOMAIN}_policy_own.keys.json" \
        --out "$MECH_DIR/${DOMAIN}_token_split.json"
}

run_cross_read() {
    mkdir -p "$MECH_DIR"
    local rollouts=${POLICY_ROLLOUTS:-$EVAL_DIR/${DOMAIN}_$(basename "$POLICY_MODEL")/rollouts.jsonl}
    python3 "$ROOT/scripts/probe/collect_cuts.py" extract \
        --domain "$DOMAIN" --model "$BASE_MODEL" --thinking "$THINKING" \
        --rollouts "$rollouts" --labels "$MECH_DIR/${DOMAIN}_policy_labels.jsonl" \
        --layers "$LAYER" --out "$MECH_DIR/${DOMAIN}_policy_base.npz"
    python3 "$ROOT/scripts/analysis/cross_read.py" \
        --probe "$PROBE" --rollouts "$rollouts" \
        --own-acts "$MECH_DIR/${DOMAIN}_policy_own.npz" \
        --base-acts "$MECH_DIR/${DOMAIN}_policy_base.npz" \
        --out "$MECH_DIR/${DOMAIN}_cross_read.json"
}

run_steering() {
    mkdir -p "$MECH_DIR"
    python3 "$ROOT/scripts/analysis/steering.py" steer \
        --model "$POLICY_MODEL" --probe "$PROBE" \
        --acts "$RUN_DIR/${DOMAIN}_acts.npz" \
        --rollouts "$RUN_DIR/${DOMAIN}_rollouts.jsonl" \
        --labels "$RUN_DIR/${DOMAIN}_labels.jsonl" \
        --out "$MECH_DIR/${DOMAIN}_steering.json"
}

case "$STEP" in
    all)
        run_continuation
        run_probe_sweep
        run_token_decomposition
        run_cross_read
        run_steering
        ;;
    continuation) run_continuation ;;
    probe_sweep) run_probe_sweep ;;
    token_decomposition) run_token_decomposition ;;
    cross_read) run_cross_read ;;
    steering) run_steering ;;
    *)
        echo "usage: $0 [all|continuation|probe_sweep|token_decomposition|cross_read|steering]" >&2
        exit 2
        ;;
esac
