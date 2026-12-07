"""Evaluate math reasoning checkpoints with unbiased pass@k and mean generated tokens."""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
from pathlib import Path

import numpy as np

from said.rewards.math_reward import compute_score

BOXED_INSTR = (
    " Solve the following math problem step by step. Put your final answer "
    "inside \\boxed{}, like \\boxed{42} or \\boxed{\\frac{1}{2}}."
)


def pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        return float("nan")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate math checkpoints on AIME, AMC, and OlympiadBench.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, required=True, help="JSONL with fields: id, source, problem, answer")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--thinking", type=int, default=1)
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=0, help="Defaults to 8192 (thinking) or 3000 (non-thinking)")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    thinking = bool(args.thinking)
    os.environ["MATH_THINKING"] = "1" if thinking else "0"
    max_tokens = args.max_tokens or (8192 if thinking else 3000)

    items = [json.loads(line) for line in args.data.open()]
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": it["problem"] + BOXED_INSTR}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        for it in items
    ]
    max_plen = max(len(tok(p, add_special_tokens=False).input_ids) for p in prompts)

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=max_plen + max_tokens + 64,
        enable_prefix_caching=True,
        seed=args.seed,
    )
    sp = SamplingParams(
        n=args.n_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=max_tokens,
        seed=args.seed,
    )
    outputs = llm.generate(prompts, sp)

    args.out.mkdir(parents=True, exist_ok=True)
    rollout_path = args.out / "rollouts.jsonl"
    by_source: dict[str, list[tuple[int, int, float]]] = collections.defaultdict(list)
    ks = [k for k in (1, 2, 4, 8, 16) if k <= args.n_samples]

    with rollout_path.open("w") as f:
        for it, prompt, out in zip(items, prompts, outputs):
            n_corr = 0
            toks = []
            for s_idx, cand in enumerate(out.outputs):
                graded = compute_score(it.get("source", "math"), cand.text, str(it["answer"]))
                corr = int(graded["acc"] > 0.0)
                n_corr += corr
                n_tok = len(cand.token_ids)
                toks.append(n_tok)
                rec = {
                    "pid": str(it["id"]),
                    "source": it.get("source", "math"),
                    "sample": s_idx,
                    "prompt": prompt,
                    "gold": str(it["answer"]),
                    "response": cand.text,
                    "n_tokens": n_tok,
                    "finish_reason": cand.finish_reason,
                    "correct": corr,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            by_source[it.get("source", "math")].append((len(out.outputs), n_corr, float(np.mean(toks))))

    all_probs = [x for rows in by_source.values() for x in rows]
    summary = {
        "n_problems": len(all_probs),
        "n_samples": args.n_samples,
        "mean_tokens": float(np.mean([t for _, _, t in all_probs])),
        "pass_at_k": {str(k): float(np.mean([pass_at_k(n, c, k) for n, c, _ in all_probs])) for k in ks},
        "by_source": {
            src: {
                "n_problems": len(rows),
                "mean_tokens": float(np.mean([t for _, _, t in rows])),
                "pass_at_k": {str(k): float(np.mean([pass_at_k(n, c, k) for n, c, _ in rows])) for k in ks},
            }
            for src, rows in sorted(by_source.items())
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
