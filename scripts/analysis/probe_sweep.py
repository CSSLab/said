"""Layer depth sweep, cross-domain transfer matrix, subspace geometry, and probe pooling controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from said.probe import auroc, fit_pooled_probe, split_by_group, stratified_auroc


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _load_domain_all_layers(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    return {
        "acts": z["acts"],
        "layers": [int(x) for x in z["layers"]],
        "y": z["labels"].astype(np.int64),
        "pos": z["positions"].astype(np.float64),
        "group": z["groups"].astype(str),
    }


def _slice_layer(raw: dict, layer: int) -> dict[str, np.ndarray]:
    idx = raw["layers"].index(layer)
    return {
        "X": raw["acts"][:, idx, :].astype(np.float32),
        "y": raw["y"],
        "pos": raw["pos"],
        "group": raw["group"],
    }


def cmd_layers(args: argparse.Namespace) -> None:
    raw_doms = {spec.split("=", 1)[0]: _load_domain_all_layers(Path(spec.split("=", 1)[1])) for spec in args.domain}
    common_layers = sorted(set.intersection(*(set(d["layers"]) for d in raw_doms.values())))
    max_layer = max(common_layers)

    splits = {name: split_by_group(d["group"], train_frac=args.train_frac, seed=args.seed) for name, d in raw_doms.items()}
    pos_baseline = {
        name: auroc(d["pos"][~splits[name]], d["y"][~splits[name]]) for name, d in raw_doms.items()
    }

    rows = []
    for layer in common_layers:
        train_d, test_d = {}, {}
        for name, d in raw_doms.items():
            sl = _slice_layer(d, layer)
            mask = splits[name]
            train_d[name] = {k: v[mask] for k, v in sl.items()}
            test_d[name] = {k: v[~mask] for k, v in sl.items()}
        fit = fit_pooled_probe(train_d, seed=args.seed)
        per_dom = {}
        for name, td in test_d.items():
            scores = ((td["X"] - fit["means"][name]) / fit["sd"]) @ fit["w"]
            per_dom[name] = {
                "auroc": auroc(scores, td["y"]),
                "strat_auroc": stratified_auroc(scores, td["y"], td["pos"]),
            }
        rows.append(
            {
                "layer": layer,
                "relative_depth": layer / max_layer,
                "mean_auroc": float(np.mean([v["auroc"] for v in per_dom.values()])),
                "mean_strat_auroc": float(np.mean([v["strat_auroc"] for v in per_dom.values()])),
                "by_domain": per_dom,
            }
        )

    out = {"position_baseline": pos_baseline, "layers": rows}
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def cmd_transfer(args: argparse.Namespace) -> None:
    raw_doms = {spec.split("=", 1)[0]: _load_domain_all_layers(Path(spec.split("=", 1)[1])) for spec in args.domain}
    dom_names = list(raw_doms.keys())

    train_d, test_d = {}, {}
    for name, d in raw_doms.items():
        sl = _slice_layer(d, args.layer)
        mask = split_by_group(sl["group"], train_frac=args.train_frac, seed=args.seed)
        train_d[name] = {k: v[mask] for k, v in sl.items()}
        test_d[name] = {k: v[~mask] for k, v in sl.items()}

    centered_train = np.concatenate([train_d[n]["X"] - train_d[n]["X"].mean(axis=0) for n in dom_names], axis=0)
    shared_sd = centered_train.std(axis=0) + 1e-6

    test_centered = {
        n: (test_d[n]["X"] - train_d[n]["X"].mean(axis=0), test_d[n]["y"], test_d[n]["pos"]) for n in dom_names
    }

    def eval_dir(vec_raw: np.ndarray) -> dict:
        res = {}
        for n, (Xc, y, pos) in test_centered.items():
            s = Xc @ vec_raw
            res[n] = {"auroc": auroc(s, y), "strat_auroc": stratified_auroc(s, y, pos)}
        res["mean_auroc"] = float(np.mean([res[n]["auroc"] for n in dom_names]))
        res["mean_strat_auroc"] = float(np.mean([res[n]["strat_auroc"] for n in dom_names]))
        return res

    own_raw: dict[str, np.ndarray] = {}
    own_std: dict[str, np.ndarray] = {}
    transfer_matrix: dict[str, dict] = {}
    bag3_results: dict[str, dict] = {}
    bag3_cosines: dict[str, float] = {}

    for name in dom_names:
        fit = fit_pooled_probe({name: train_d[name]}, seed=args.seed)
        d_raw = fit["w"] / fit["sd"]
        own_raw[name] = d_raw
        own_std[name] = d_raw * shared_sd
        transfer_matrix[name] = eval_dir(d_raw)

        sub_vecs = []
        for s_seed in (10, 20, 30):
            sub_mask = split_by_group(train_d[name]["group"], train_frac=0.7, seed=s_seed)
            sub_fit = fit_pooled_probe({name: {k: v[sub_mask] for k, v in train_d[name].items()}}, seed=s_seed + 1)
            sub_vecs.append(sub_fit["w"] / sub_fit["sd"])
        d_bag3 = sum(_unit(v) for v in sub_vecs) / len(sub_vecs)
        bag3_results[name] = eval_dir(d_bag3)
        bag3_cosines[name] = _cos(d_bag3, d_raw)

    sum_domain_raw = sum(_unit(own_raw[n]) for n in dom_names)
    pooled_fit = fit_pooled_probe(train_d, seed=args.seed)
    pooled_raw = pooled_fit["w"] / pooled_fit["sd"]
    pooled_std = pooled_raw * shared_sd

    basis_std = np.column_stack([own_std[n] for n in dom_names])
    Q, _ = np.linalg.qr(basis_std)
    w_proj = Q @ (Q.T @ pooled_std)
    w_perp = pooled_std - w_proj
    span_frac = float(np.dot(w_proj, w_proj) / (np.dot(pooled_std, pooled_std) + 1e-12))

    result = {
        "layer": args.layer,
        "transfer": transfer_matrix,
        "controls": {
            "single_domain_mean": {
                "auroc": float(np.mean([transfer_matrix[n]["mean_auroc"] for n in dom_names])),
                "strat_auroc": float(np.mean([transfer_matrix[n]["mean_strat_auroc"] for n in dom_names])),
            },
            "three_split_in_domain_avg": {
                "by_domain": bag3_results,
                "cos_with_full": bag3_cosines,
                "mean_auroc": float(np.mean([bag3_results[n]["mean_auroc"] for n in dom_names])),
                "mean_strat_auroc": float(np.mean([bag3_results[n]["mean_strat_auroc"] for n in dom_names])),
            },
            "sum_of_domain_probes": eval_dir(sum_domain_raw),
            "pooled_probe": eval_dir(pooled_raw),
        },
        "geometry": {
            "pairwise_cos_std": {
                f"{dom_names[i]}|{dom_names[j]}": _cos(own_std[dom_names[i]], own_std[dom_names[j]])
                for i in range(len(dom_names))
                for j in range(i + 1, len(dom_names))
            },
            "cos_pooled_with_domain_std": {n: _cos(pooled_std, own_std[n]) for n in dom_names},
            "span_energy_frac": span_frac,
            "perp_energy_frac": 1.0 - span_frac,
        },
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Layer sweep, cross-domain transfer, and pooling controls.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_l = sub.add_parser("layers")
    p_l.add_argument("--domain", action="append", required=True, help="name=/path/to/acts.npz")
    p_l.add_argument("--train-frac", type=float, default=0.7)
    p_l.add_argument("--seed", type=int, default=0)
    p_l.add_argument("--out", type=Path, default=None)

    p_t = sub.add_parser("transfer")
    p_t.add_argument("--domain", action="append", required=True, help="name=/path/to/acts.npz")
    p_t.add_argument("--layer", type=int, required=True)
    p_t.add_argument("--train-frac", type=float, default=0.7)
    p_t.add_argument("--seed", type=int, default=0)
    p_t.add_argument("--out", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "layers":
        cmd_layers(args)
    else:
        cmd_transfer(args)


if __name__ == "__main__":
    main()
