"""Evaluate long-context FactConsolidation checkpoints across 6k, 32k, and 64k contexts."""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
from pathlib import Path

import numpy as np

from said.rewards.memory_reward import compute_score


def pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        return float("nan")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate memory checkpoints on 6k/32k/64k FactConsolidation.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory with items_{6k,32k,64k}.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lengths", default="6k,32k,64k")
    ap.add_argument("--thinking", type=int, default=1)
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    thinking = bool(args.thinking)
    os.environ["MEMORY_THINKING"] = "1" if thinking else "0"
    lengths = [x.strip() for x in args.lengths.split(",") if x.strip()]

    tok = AutoTokenizer.from_pretrained(args.model)
    batches = []
    max_plen = 0
    for length_tag in lengths:
        items = [json.loads(line) for line in (args.data_dir / f"items_{length_tag}.jsonl").open()]
        prompts = [
            tok.apply_chat_template(it["msgs"], tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
            for it in items
        ]
        max_plen = max(max_plen, max(len(tok(p, add_special_tokens=False).input_ids) for p in prompts))
        batches.append((length_tag, items, prompts))

    max_model_len = min(131072, max_plen + args.max_tokens + 64)
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=max_model_len,
        enable_prefix_caching=True,
        seed=args.seed,
    )
    sp = SamplingParams(
        n=args.n_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    ks = [k for k in (1, 2, 4, 8, 16) if k <= args.n_samples]
    cells: dict[str, dict] = {}

    with (args.out / "rollouts.jsonl").open("w") as f:
        for length_tag, items, prompts in batches:
            outputs = llm.generate(prompts, sp)
            by_hop: dict[str, list[tuple[int, int, float]]] = collections.defaultdict(list)
            for it, prompt, out in zip(items, prompts, outputs):
                hop_kind = "mh" if "_mh_" in it["src"] else "sh"
                n_corr = 0
                toks = []
                for s_idx, cand in enumerate(out.outputs):
                    graded = compute_score(
                        it["src"],
                        cand.text,
                        json.dumps(it["gold"]),
                        {"old": json.dumps(it.get("old", []))},
                    )
                    corr = int(graded["acc"] > 0.0)
                    n_corr += corr
                    n_tok = len(cand.token_ids)
                    toks.append(n_tok)
                    rec = {
                        "pid": it["id"],
                        "src": it["src"],
                        "length": length_tag,
                        "hop": hop_kind,
                        "sample": s_idx,
                        "prompt": prompt,
                        "gold": it["gold"],
                        "response": cand.text,
                        "n_tokens": n_tok,
                        "finish_reason": cand.finish_reason,
                        "correct": corr,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                by_hop[hop_kind].append((len(out.outputs), n_corr, float(np.mean(toks))))

            for hop_kind, rows in sorted(by_hop.items()):
                cells[f"{length_tag}_{hop_kind}"] = {
                    "n_items": len(rows),
                    "mean_tokens": float(np.mean([t for _, _, t in rows])),
                    "pass_at_k": {str(k): float(np.mean([pass_at_k(n, c, k) for n, c, _ in rows])) for k in ks},
                }

    summary = {
        "macro_pass_at_k": {
            str(k): float(np.mean([cell["pass_at_k"][str(k)] for cell in cells.values()])) for k in ks
        },
        "macro_mean_tokens": float(np.mean([cell["mean_tokens"] for cell in cells.values()])),
        "cells": cells,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
