"""Decompose correct reasoning traces into pre-commitment and post-commitment token counts."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np


def _bootstrap_ci(unit_pre: np.ndarray, unit_post: np.ndarray, unit_n: np.ndarray, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n_units = len(unit_n)
    weights = rng.multinomial(n_units, np.ones(n_units) / n_units, size=n_boot).astype(np.float64)
    denom = np.maximum(weights @ unit_n, 1.0)
    pre_bs = (weights @ unit_pre) / denom
    post_bs = (weights @ unit_post) / denom
    tot_bs = pre_bs + post_bs
    return {
        "pre_mean": float(unit_pre.sum() / max(unit_n.sum(), 1.0)),
        "pre_ci95": [float(np.percentile(pre_bs, 2.5)), float(np.percentile(pre_bs, 97.5))],
        "post_mean": float(unit_post.sum() / max(unit_n.sum(), 1.0)),
        "post_ci95": [float(np.percentile(post_bs, 2.5)), float(np.percentile(post_bs, 97.5))],
        "total_mean": float((unit_pre.sum() + unit_post.sum()) / max(unit_n.sum(), 1.0)),
        "total_ci95": [float(np.percentile(tot_bs, 2.5)), float(np.percentile(tot_bs, 97.5))],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Split correct responses into pre-t* and post-t* reasoning tokens.")
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--keys", type=Path, required=True, help="keys JSON produced by probe/collect_cuts.py extract")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rollouts = {(str(r["pid"]), int(r["sample"])): r for r in map(json.loads, args.rollouts.open())}
    by_ro: dict[tuple[str, int], list[dict]] = collections.defaultdict(list)
    for rec in json.loads(args.keys.read_text()):
        by_ro[(str(rec["pid"]), int(rec["sample"]))].append(rec)

    by_unit: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    for key, row in rollouts.items():
        if not row.get("correct") or row.get("finish_reason") != "stop":
            continue
        cuts = sorted(by_ro.get(key, []), key=lambda d: int(d["chunk"]))
        if not cuts:
            continue
        commit_cut = int(cuts[0].get("commit_cut", -1))
        total_toks = float(row["n_tokens"])
        if commit_cut < 0 or commit_cut >= len(cuts):
            pre_toks = total_toks
        else:
            pre_toks = min(float(cuts[commit_cut]["token_pos"]), total_toks)
        post_toks = max(0.0, total_toks - pre_toks)
        by_unit[str(row["pid"])].append((pre_toks, post_toks))

    unit_pre = np.array([sum(x for x, _ in v) for v in by_unit.values()], dtype=np.float64)
    unit_post = np.array([sum(y for _, y in v) for v in by_unit.values()], dtype=np.float64)
    unit_n = np.array([len(v) for v in by_unit.values()], dtype=np.float64)

    summary = {
        "n_units": len(by_unit),
        "n_correct_responses": int(unit_n.sum()),
        **_bootstrap_ci(unit_pre, unit_post, unit_n, args.n_boot, args.seed),
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
