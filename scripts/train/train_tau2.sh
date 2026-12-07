#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
[ -f "$ROOT/scripts/train/env.sh" ] && source "$ROOT/scripts/train/env.sh"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

MODE=${MODE:-said}               # said | grpo | length | random
MODEL=${MODEL:-${MODEL_DIR:?set MODEL or MODEL_DIR}}
DATA=${TAU2_DATA:-${DATA_DIR:-$ROOT/data}/tau2}
EXP_NAME=${EXP_NAME:-tau2_${MODE}}
OUT_DIR=${OUT_DIR:-${CKPT_DIR:-$ROOT/checkpoints}/${EXP_NAME}}
N_GPUS=${N_GPUS:-4}
STEPS=${STEPS:-100}
SEED=${SEED:-42}

export TAU2_ENV_SERVICE_URL="${TAU2_ENV_SERVICE_URL:-http://127.0.0.1:8300}"
export TAU2_TOOL_PARSER="${TAU2_TOOL_PARSER:-qwen3_coder}"
export TAU2_TURN_THINK_TOKENS="${TAU2_TURN_THINK_TOKENS:-1536}"
export TAU2_TURN_CONTENT_TOKENS="${TAU2_TURN_CONTENT_TOKENS:-512}"

export SAID_TOKENIZER="${SAID_TOKENIZER:-$MODEL}"
export SAID_MULTITURN=1
export SAID_TOOL_ONLY=1

case "$MODE" in
    grpo)
        ADV_EST=grpo
        export SAID_ENABLE=0
        ;;
    said|random)
        ADV_EST=grpo_said
        export SAID_ENABLE=1
        export SAID_MODE=tail
        export SAID_PROBE="${SAID_PROBE:?set SAID_PROBE to probe .pt/.npz}"
        export SAID_BETA="${SAID_BETA:-0.25}"
        export SAID_P0="${SAID_P0:-0.75}"
        export SAID_TREF="${SAID_TREF:?set SAID_TREF}"
        export SAID_TURN_NORM="${SAID_TURN_NORM:-1.0}"
        ;;
    length)
        ADV_EST=grpo_said
        export SAID_ENABLE=1
        export SAID_MODE=length
        export SAID_BETA="${SAID_BETA:-0.25}"
        export SAID_TREF="${SAID_TREF:?set SAID_TREF}"
        export SAID_TURN_NORM="${SAID_TURN_NORM:-1.0}"
        ;;
    *)
        echo "unknown MODE=$MODE (expected: said | grpo | length | random)" >&2
        exit 2
        ;;
esac

python3 -m verl.trainer.main_ppo \
    trainer.use_v1=False \
    algorithm.adv_estimator="$ADV_EST" \
    algorithm.norm_adv_by_std_in_grpo=True \
    algorithm.use_kl_in_reward=False \
    data.train_files="$DATA/train.parquet" \
    data.val_files="$DATA/val_base.parquet" \
    data.train_batch_size=16 \
    data.max_prompt_length=12288 \
    data.max_response_length=20480 \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=False \
    data.seed="$SEED" \
    actor_rollout_ref.model.path="$MODEL" \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
    actor_rollout_ref.actor.entropy_checkpointing=True \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.prompt_length=12288 \
    actor_rollout_ref.rollout.response_length=20480 \
    actor_rollout_ref.rollout.max_model_len=32768 \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_UTIL:-0.5}" \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$ROOT/said/env/tau2_agent_loop.yaml" \
    actor_rollout_ref.rollout.agent.num_workers=8 \
    trainer.logger="${LOGGER:-[console]}" \
    trainer.project_name=said \
    trainer.experiment_name="$EXP_NAME" \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.total_epochs=999 \
    trainer.total_training_steps="$STEPS" \
    trainer.default_local_dir="$OUT_DIR" \
    "$@"
