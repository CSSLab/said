# SAID

Code for *Concise and Precise Reasoning via RLVR Guided by Internal Probing*.

![SAID](assets/figure1.png)

Reasoning models often keep thinking after their answer has settled, and an outcome reward gives them little incentive to stop. SAID uses a frozen linear probe on a model's hidden states to reward correct responses that spend fewer tokens after commitment. Across math reasoning, agentic tool use, and long-context memory, SAID improves mean pass@1 by 5.8 points over GRPO while cutting token usage by 32%, outperforming length penalties and a random direction control.

## Setup

```bash
pip install -r requirements.txt
bash third_party/apply_patches.sh --install
export PYTHONPATH=$PWD
```

Prepare datasets following [`scripts/data/README.md`](scripts/data/README.md) and copy `scripts/train/env.sh.example` to `scripts/train/env.sh`.

## 1. Commitment probing

Labels commitment points on base-model traces via forced answers, extracts hidden states, and fits one frozen linear probe per base model across domains.

```bash
MODEL=Qwen/Qwen3.5-4B LAYER=20 bash scripts/0_probe.sh
```

## 2. RLVR training

Fine-tunes policies with GRPO using the frozen probe readout to penalize post-commitment reasoning, alongside vanilla GRPO, length-penalty, and random-direction controls.

```bash
MODEL=Qwen/Qwen3.5-4B MODE=said bash scripts/1_train.sh math
MODEL=Qwen/Qwen3.5-4B MODE=said bash scripts/1_train.sh memory

python said/env/tau2_env_service.py --port 8300 &
MODEL=Qwen/Qwen3.5-4B MODE=said bash scripts/1_train.sh tau2
```

## 3. Evaluation

Evaluates trained policies on math reasoning, long-context memory, and agentic tool use, as well as the inference-time probe early-exit baseline.

```bash
MODEL=checkpoints/math_said/hf   bash scripts/2_eval.sh math
MODEL=checkpoints/memory_said/hf bash scripts/2_eval.sh memory
AGENT_API_BASE=http://127.0.0.1:8200/v1 bash scripts/2_eval.sh tau2
MODEL=checkpoints/math_grpo/hf   bash scripts/2_eval.sh early_exit
```

## 4. Mechanism analysis

Analyzes probe generalization across layers and domains, checks where token savings land without probe gaming, and tests whether commitment causally drives stopping.

```bash
BASE_MODEL=Qwen/Qwen3.5-4B POLICY_MODEL=checkpoints/math_said/hf DOMAIN=math \
  bash scripts/3_analysis.sh
```

## Integration with `verl`

`third_party/verl-said.patch` hooks the FSDP actor's log-probability forward pass (`said/inloop.py`) to read hidden states at cut positions and compute each rollout's soft tail, then passes it to the `grpo_said` advantage estimator (`said/advantage.py`). Because these hidden states are already computed during log-probability evaluation, SAID adds no extra rollouts or generations during training, and the probe is removed at inference time.
