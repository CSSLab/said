"""Symmetric cross-read test comparing frozen probe readings through a policy's own states versus the base model."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from said.cuts import DEFAULT_P0
from said.probe import ProbeSpec, auroc


def _load_probs(acts_npz: Path, probe: ProbeSpec) -> dict[tuple[str, int], list[tuple[int, int, int, float]]]:
    z = np.load(acts_npz, allow_pickle=True)
    layers = [int(x) for x in z["layers"]]
    X = z["acts"][:, layers.index(probe.layer), :].astype(np.float64)
    probs = probe.score(X)
    keys = json.loads(acts_npz.with_suffix(".keys.json").read_text())
    by_ro: dict[tuple[str, int], list[tuple[int, int, int, float]]] = collections.defaultdict(list)
    for k, p in zip(keys, probs):
        by_ro[(str(k["pid"]), int(k["sample"]))].append(
            (int(k["chunk"]), int(k["token_pos"]), int(k["commit_cut"]), float(p))
        )
    return by_ro


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare frozen probe readings through policy vs base hidden states.")
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--own-acts", type=Path, required=True, help="acts.npz extracted through the trained policy")
    ap.add_argument("--base-acts", type=Path, required=True, help="acts.npz extracted through the base model on the same text")
    ap.add_argument("--p0", type=float, default=DEFAULT_P0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    probe = ProbeSpec.load(args.probe)
    rollouts = {(str(r["pid"]), int(r["sample"])): r for r in map(json.loads, args.rollouts.open())}
    own_map = _load_probs(args.own_acts, probe)
    base_map = _load_probs(args.base_acts, probe)

    units = []
    for key, row in rollouts.items():
        if not row.get("correct") or row.get("finish_reason") != "stop":
            continue
        own_cuts = sorted(own_map.get(key, []))
        if not own_cuts or own_cuts[0][2] < 0:
            continue
        base_by_chunk = {c[0]: c[3] for c in base_map.get(key, [])}
        if any(c[0] not in base_by_chunk for c in own_cuts):
            continue
        tok_pos = np.array([c[1] for c in own_cuts], dtype=np.float64)
        p_own = np.array([c[3] for c in own_cuts], dtype=np.float64)
        p_base = np.array([base_by_chunk[c[0]] for c in own_cuts], dtype=np.float64)
        seg = np.diff(np.r_[tok_pos, float(row["n_tokens"])]).clip(min=0.0)
        post_mask = np.arange(len(own_cuts)) >= own_cuts[0][2]
        units.append((str(row["pid"]), p_own, p_base, seg, post_mask))

    ids = sorted({u for u, *_ in units})
    id2idx = {u: i for i, u in enumerate(ids)}
    n_units = len(ids)

    # Columns: n_replies, post_tok, missed_own, missed_base, post_hit_own, post_hit_base, post_cuts
    stats_mat = np.zeros((n_units, 7), dtype=np.float64)
    all_po, all_pb, all_y = [], [], []
    for u, po, pb, seg, pm in units:
        i = id2idx[u]
        stats_mat[i, 0] += 1.0
        stats_mat[i, 1] += float(seg[pm].sum())
        stats_mat[i, 2] += float((seg * pm * (po < args.p0)).sum())
        stats_mat[i, 3] += float((seg * pm * (pb < args.p0)).sum())
        stats_mat[i, 4] += float((pm & (po >= args.p0)).sum())
        stats_mat[i, 5] += float((pm & (pb >= args.p0)).sum())
        stats_mat[i, 6] += float(pm.sum())
        all_po.extend(po.tolist())
        all_pb.extend(pb.tolist())
        all_y.extend(pm.astype(int).tolist())

    def agg(w: np.ndarray) -> np.ndarray:
        n_rep = max(float(w @ stats_mat[:, 0]), 1.0)
        n_post = max(float(w @ stats_mat[:, 6]), 1.0)
        return np.array(
            [
                (w @ stats_mat[:, 2]) / n_rep,
                (w @ stats_mat[:, 3]) / n_rep,
                (w @ stats_mat[:, 4]) / n_post,
                (w @ stats_mat[:, 5]) / n_post,
                (w @ stats_mat[:, 1]) / n_rep,
            ]
        )

    pt = agg(np.ones(n_units, dtype=np.float64))
    rng = np.random.default_rng(args.seed)
    W = rng.multinomial(n_units, np.ones(n_units) / n_units, size=args.n_boot).astype(np.float64)
    bs = np.array([agg(w) for w in W])
    d_miss = bs[:, 0] - bs[:, 1]
    d_rec = bs[:, 2] - bs[:, 3]

    summary = {
        "n_units": n_units,
        "n_replies": int(stats_mat[:, 0].sum()),
        "post_tokens": float(pt[4]),
        "post_recall_own": float(pt[2]),
        "post_recall_base": float(pt[3]),
        "post_recall_diff": float(pt[2] - pt[3]),
        "post_recall_diff_ci95": [float(np.percentile(d_rec, 2.5)), float(np.percentile(d_rec, 97.5))],
        "missed_post_tokens_own": float(pt[0]),
        "missed_post_tokens_base": float(pt[1]),
        "missed_post_tokens_diff": float(pt[0] - pt[1]),
        "missed_post_tokens_diff_ci95": [float(np.percentile(d_miss, 2.5)), float(np.percentile(d_miss, 97.5))],
        "auroc_own": auroc(np.array(all_po), np.array(all_y)),
        "auroc_base": auroc(np.array(all_pb), np.array(all_y)),
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
