"""Build verl parquet splits for DeepScaleR math training and validation."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from datasets import load_dataset

DATASET_ID = "agentica-org/DeepScaleR-Preview-Dataset"
BOXED_INSTR = (
    " Solve the following math problem step by step. Put your final answer "
    "inside \\boxed{}, like \\boxed{42} or \\boxed{\\frac{1}{2}}."
)


def make_row(idx: int, problem: str, answer: str) -> dict:
    return {
        "data_source": "deepscaler",
        "prompt": [{"role": "user", "content": problem + BOXED_INSTR}],
        "ability": "math",
        "reward_model": {"ground_truth": str(answer), "style": "rule"},
        "extra_info": {"index": idx},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build DeepScaleR train and held-out parquet files.")
    ap.add_argument("--out-dir", type=Path, default=Path("data/deepscaler"))
    ap.add_argument("--heldout-n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load_dataset(DATASET_ID, split="train").to_pandas()
    keep = df[df["answer"].astype(str).str.len() > 0].reset_index(drop=True)
    out = pd.DataFrame([make_row(i, r["problem"], r["answer"]) for i, r in keep.iterrows()])

    held = out.sample(n=args.heldout_n, random_state=args.seed)
    train = out.drop(held.index).reset_index(drop=True)
    held = held.reset_index(drop=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train.to_parquet(args.out_dir / "train.parquet", index=False)
    held.to_parquet(args.out_dir / "heldout.parquet", index=False)
    print(f"wrote {len(train)} train + {len(held)} heldout -> {args.out_dir}")


if __name__ == "__main__":
    main()
