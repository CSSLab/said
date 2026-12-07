#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -f "$ROOT/scripts/train/env.sh" ] && source "$ROOT/scripts/train/env.sh"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

if [ $# -lt 1 ]; then
    echo "usage: MODEL=/path/to/ckpt $0 <math|memory|tau2|early_exit>" >&2
    exit 2
fi
TASK=$1

THINKING=${THINKING:-1}
DATA_DIR=${DATA_DIR:-$ROOT/data}
EVAL_DIR=${EVAL_DIR:-$ROOT/runs/eval}
PROBE_DIR=${PROBE_DIR:-$ROOT/runs/probes}
LAYER=${LAYER:-20}

case "$TASK" in
    math)
        MODEL=${MODEL:-${MODEL_DIR:?set MODEL to checkpoint path}}
        TAG=${TAG:-$(basename "$MODEL")}
        mkdir -p "$EVAL_DIR"
        python3 "$ROOT/scripts/eval/eval_math.py" \
            --model "$MODEL" \
            --data "${MATH_EVAL_DATA:-$DATA_DIR/math_eval.jsonl}" \
            --out "$EVAL_DIR/math_${TAG}" \
            --thinking "$THINKING"
        ;;
    memory)
        MODEL=${MODEL:-${MODEL_DIR:?set MODEL to checkpoint path}}
        TAG=${TAG:-$(basename "$MODEL")}
        mkdir -p "$EVAL_DIR"
        python3 "$ROOT/scripts/eval/eval_memory.py" \
            --model "$MODEL" \
            --data-dir "${MEMORY_EVAL_DIR:-$DATA_DIR/memory/eval}" \
            --out "$EVAL_DIR/memory_${TAG}" \
            --thinking "$THINKING"
        ;;
    tau2)
        TAG=${TAG:-tau2}
        mkdir -p "$EVAL_DIR"
        OUT_JSON="$EVAL_DIR/tau2_${TAG}.json"
        python3 "$ROOT/scripts/eval/eval_tau2.py" run \
            --agent-llm "${AGENT_LLM:-hosted_vllm/agent}" \
            --agent-api-base "${AGENT_API_BASE:-http://127.0.0.1:8200/v1}" \
            --user-llm "${USER_LLM:-hosted_vllm/qwen3-4b-user}" \
            --user-api-base "${USER_API_BASE:-http://127.0.0.1:8201/v1}" \
            --save-to "$OUT_JSON"
        python3 "$ROOT/scripts/eval/eval_tau2.py" summarize --inputs "$OUT_JSON" --out "$EVAL_DIR/tau2_${TAG}_summary.json"
        ;;
    early_exit)
        MODEL=${MODEL:-${MODEL_DIR:?set MODEL to checkpoint path}}
        TAG=${TAG:-$(basename "$MODEL")}
        DOMAIN=${DOMAIN:-math}
        PROBE=${SAID_PROBE:-$PROBE_DIR/probe_${DOMAIN}_L${LAYER}.pt}
        if [ "$DOMAIN" = "tau2" ]; then
            python3 "$ROOT/scripts/eval/early_exit.py" proxy \
                --model "$MODEL" --probe "$PROBE" \
                --upstream "${UPSTREAM_URL:-http://127.0.0.1:8200/v1}" \
                --tau "${TAU:-0.85}" --port "${PROXY_PORT:-8210}"
        else
            mkdir -p "$EVAL_DIR"
            python3 "$ROOT/scripts/eval/early_exit.py" offline \
                --model "$MODEL" --probe "$PROBE" --thinking "$THINKING" \
                --rollouts "${ROLLOUTS:?set ROLLOUTS to rollouts.jsonl}" \
                --labels "${LABELS:?set LABELS to labels.jsonl}" \
                --out "$EVAL_DIR/${DOMAIN}_${TAG}_ee.json"
        fi
        ;;
    *)
        echo "unknown task: $TASK (expected: math | memory | tau2 | early_exit)" >&2
        exit 2
        ;;
esac
