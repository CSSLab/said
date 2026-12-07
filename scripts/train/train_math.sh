#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
[ -f "$ROOT/scripts/train/env.sh" ] && source "$ROOT/scripts/train/env.sh"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

MODE=${MODE:-said}               # said | grpo | length | random
THINKING=${THINKING:-1}          # 1 for Qwen3.5 thinking models, 0 for non-thinking
MODEL=${MODEL:-${MODEL_DIR:?set MODEL or MODEL_DIR}}
DATA=${MATH_DATA:-${DATA_DIR:-$ROOT/data}/deepscaler}
EXP_NAME=${EXP_NAME:-math_${MODE}}
OUT_DIR=${OUT_DIR:-${CKPT_DIR:-$ROOT/checkpoints}/${EXP_NAME}}
N_GPUS=${N_GPUS:-1}
STEPS=${STEPS:-300}
SEED=${SEED:-42}

MAX_PROMPT=${MAX_PROMPT:-1024}
if [ "$THINKING" = "1" ]; then
    MAX_RESPONSE=${MAX_RESPONSE:-8192}
    PPO_MAX_TOKEN=${PPO_MAX_TOKEN:-10000}
else
    MAX_RESPONSE=${MAX_RESPONSE:-3000}
    PPO_MAX_TOKEN=${PPO_MAX_TOKEN:-4096}
fi
MAX_MODEL_LEN=$(( MAX_PROMPT + MAX_RESPONSE + 1 ))

export MATH_THINKING="$THINKING"
export SAID_TOKENIZER="${SAID_TOKENIZER:-$MODEL}"
export SAID_THINK_ONLY="$THINKING"
export SAID_MULTITURN=0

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
        ;;
    length)
        ADV_EST=grpo_said
        export SAID_ENABLE=1
        export SAID_MODE=length
        export SAID_BETA="${SAID_BETA:-0.25}"
        export SAID_TREF="${SAID_TREF:?set SAID_TREF}"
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
    data.val_files="[$DATA/heldout.parquet]" \
    data.train_batch_size=16 \
    data.max_prompt_length="$MAX_PROMPT" \
    data.max_response_length="$MAX_RESPONSE" \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$PPO_MAX_TOKEN" \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_UTIL:-0.6}" \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.seed="$SEED" \
    actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN" \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$PPO_MAX_TOKEN" \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.n=4 \
    model_engine=dp \
    reward.reward_manager.name=naive \
    reward.custom_reward_function.path="$ROOT/said/rewards/math_reward.py" \
    reward.custom_reward_function.name=compute_score \
    trainer.logger="${LOGGER:-[console]}" \
    trainer.project_name=said \
    trainer.experiment_name="$EXP_NAME" \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.total_epochs=2 \
    trainer.total_training_steps="$STEPS" \
    trainer.default_local_dir="$OUT_DIR" \
    "$@"
