# Datasets

Fetch the upstream datasets and build training/evaluation splits into `data/`:

## 1. Math reasoning

- Training: `agentica-org/DeepScaleR-Preview-Dataset` (loaded directly from Hugging Face).
- Evaluation: AIME 2024/2025/2026, AMC 2023/2024/2025, and OlympiadBench (`math_eval.jsonl`, fields `id`, `source`, `problem`, `answer`).

```bash
python scripts/data/build_deepscaler.py --out-dir data/deepscaler
```

## 2. Long-context memory

- Download `MQuAKE-CF.json` from MQuAKE and `Conflict_Resolution-00000-of-00001.parquet` from MemoryAgentBench (`ai-hyz/MemoryAgentBench`).

```bash
python scripts/data/build_memory.py \
  --mquake data/raw/MQuAKE-CF.json \
  --mab-parquet data/raw/Conflict_Resolution-00000-of-00001.parquet \
  --out-dir data/memory
```

Pass `--boxed` to append the `\\boxed{}` instruction used for non-thinking models.

## 3. Agentic tool use

- Clone `tau2-bench` (`sierra-research/tau2-bench`) and point `--telecom-dir` at `data/tau2/domains/telecom`.

```bash
python scripts/data/build_tau2.py \
  --telecom-dir /path/to/tau2-bench/data/tau2/domains/telecom \
  --out-dir data/tau2
```
