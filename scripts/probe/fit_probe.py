"""Fit a single-domain or multi-domain pooled commitment probe, calibrate per domain, and optionally emit a chance random control."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from said.cuts import DEFAULT_P0, ramp
from said.probe import (
    ProbeSpec,
    auroc,
    calibrate_match_tail,
    calibrate_platt,
    fit_pooled_probe,
    sample_random_direction,
    sigmoid,
    split_by_group,
    stratified_auroc,
)


def _load_domain(npz_path: Path, layer: int) -> tuple[dict[str, np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    z = np.load(npz_path, allow_pickle=True)
    layers = [int(x) for x in z["layers"]]
    if layer not in layers:
        raise ValueError(f"Layer {layer} not found in {npz_path} (available: {layers})")
    X = z["acts"][:, layers.index(layer), :].astype(np.float32)
    y = z["labels"].astype(np.int64)
    pos = z["positions"].astype(np.float64)
    group = z["groups"].astype(str)

    rollout_groups: list[tuple[np.ndarray, np.ndarray]] = []
    keys_path = npz_path.with_suffix(".keys.json")
    if keys_path.exists():
        keys = json.loads(keys_path.read_text())
        by_ro: dict[tuple[str, int], list[tuple[int, int, int]]] = collections.defaultdict(list)
        for i, k in enumerate(keys):
            by_ro[(str(k["pid"]), int(k["sample"]))].append((int(k["token_pos"]), i, int(k["n_tokens"])))
        for rows in by_ro.values():
            rows.sort()
            idx = np.array([i for _, i, _ in rows], dtype=np.int64)
            seg = np.diff(np.r_[[t for t, _, _ in rows], rows[0][2]]).clip(0).astype(np.float64)
            rollout_groups.append((idx, seg))

    return {"X": X, "y": y, "pos": pos, "group": group}, rollout_groups


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit pooled or single-domain linear commitment probe.")
    ap.add_argument(
        "--domain",
        action="append",
        required=True,
        help="Domain specification as name=/path/to/acts.npz (repeat to pool across domains)",
    )
    ap.add_argument("--layer", type=int, required=True, help="hidden_states index (decoder layer + 1)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--p0", type=float, default=DEFAULT_P0)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--format", choices=["pt", "npz"], default="pt")
    ap.add_argument(
        "--match-probe",
        action="append",
        default=[],
        help="Optional name=/path/to/ref_probe.{pt,npz} to match firing rate and mean soft tail",
    )
    ap.add_argument("--save-random-control", action="store_true", help="Also emit chance-level random direction probes")
    args = ap.parse_args()

    domains: dict[str, dict[str, np.ndarray]] = {}
    groups_by_dom: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for spec in args.domain:
        name, path_str = spec.split("=", 1)
        dom_data, ro_groups = _load_domain(Path(path_str), args.layer)
        domains[name] = dom_data
        groups_by_dom[name] = ro_groups

    match_refs = dict(item.split("=", 1) for item in args.match_probe)

    train_doms = {}
    test_doms = {}
    for name, d in domains.items():
        mask = split_by_group(d["group"], train_frac=args.train_frac, seed=args.seed)
        train_doms[name] = {k: v[mask] for k, v in d.items()}
        test_doms[name] = {k: v[~mask] for k, v in d.items()}

    eval_fit = fit_pooled_probe(train_doms, seed=args.seed)
    metrics = {}
    for name, td in test_doms.items():
        logits = ((td["X"] - eval_fit["means"][name]) / eval_fit["sd"]) @ eval_fit["w"]
        metrics[name] = {
            "heldout_auroc": auroc(logits, td["y"]),
            "heldout_strat_auroc": stratified_auroc(logits, td["y"], td["pos"]),
        }

    full_fit = fit_pooled_probe(domains, seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"layer": args.layer, "lam": full_fit["lam"], "heldout": metrics, "domains": {}}

    for name, d in domains.items():
        mu = full_fit["means"][name]
        sd = full_fit["sd"]
        w = full_fit["w"]
        b = full_fit["b"]
        raw_logits = ((d["X"] - mu) / sd) @ w + b

        if name in match_refs and groups_by_dom[name]:
            ref_probe = ProbeSpec.load(match_refs[name])
            ref_probs = ref_probe.score(d["X"])
            target_fire = float((ref_probs >= args.p0).mean())
            target_tail = float(
                np.mean([(ramp(ref_probs[idx], args.p0) * seg).sum() for idx, seg in groups_by_dom[name]])
            )
            a_cal, b_cal = calibrate_match_tail(raw_logits, groups_by_dom[name], target_fire, target_tail, p0=args.p0)
        else:
            a_cal, b_cal = calibrate_platt(raw_logits, d["y"])

        probe = ProbeSpec(w=w, b=b, mu=mu, sd=sd, layer=args.layer, a_cal=a_cal, b_cal=b_cal)
        out_path = args.out_dir / f"probe_{name}_L{args.layer}.{args.format}"
        probe.save(out_path)

        probs = sigmoid(a_cal * raw_logits + b_cal)
        dom_info = {
            "probe_path": str(out_path),
            "calib_a": a_cal,
            "calib_b": b_cal,
            "fire_rate": float((probs >= args.p0).mean()),
        }
        if groups_by_dom[name]:
            tails = np.array([(ramp(probs[idx], args.p0) * seg).sum() for idx, seg in groups_by_dom[name]])
            dom_info["mean_tail"] = float(tails.mean())

        if args.save_random_control:
            Z = (d["X"] - mu) / sd
            u_rand = sample_random_direction(Z, d["y"], d["pos"], d["group"], w, seed=args.seed + 100)
            rand_probe = ProbeSpec(w=u_rand, b=0.0, mu=mu, sd=sd, layer=args.layer, a_cal=1.0, b_cal=0.0)
            rand_path = args.out_dir / f"probe_random_{name}_L{args.layer}.{args.format}"
            rand_probe.save(rand_path)
            dom_info["random_probe_path"] = str(rand_path)

        summary["domains"][name] = dom_info

    (args.out_dir / f"probe_summary_L{args.layer}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
