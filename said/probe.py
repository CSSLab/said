"""Linear commitment probe fitting, calibration, and random-direction control."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from .cuts import DEFAULT_P0, ramp


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact AUROC with average ranks for ties."""
    y = np.asarray(labels, dtype=bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def stratified_auroc(scores: np.ndarray, labels: np.ndarray, positions: np.ndarray, n_bins: int = 10) -> float:
    """Pair-weighted AUROC averaged across position quantile bins."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    pos = np.asarray(positions, dtype=np.float64)
    edges = np.unique(np.quantile(pos, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        return auroc(s, y)
    bins = np.clip(np.searchsorted(edges, pos, side="right") - 1, 0, len(edges) - 2)
    num = 0.0
    den = 0.0
    for b in np.unique(bins):
        mask = bins == b
        n1 = int(y[mask].sum())
        n0 = int(mask.sum()) - n1
        if n1 and n0:
            num += auroc(s[mask], y[mask]) * n1 * n0
            den += n1 * n0
    return float(num / den) if den else float("nan")


def balanced_weights(labels: np.ndarray) -> np.ndarray:
    """Class-balanced per-sample weights summing to 1."""
    y = np.asarray(labels, dtype=np.int64)
    pos_rate = max(float(y.mean()), 1e-9)
    neg_rate = max(1.0 - float(y.mean()), 1e-9)
    return np.where(y == 1, 0.5 / pos_rate, 0.5 / neg_rate) / max(len(y), 1)


def split_by_group(groups: Sequence, train_frac: float = 0.7, seed: int = 0) -> np.ndarray:
    """Boolean mask assigning entire prompt/episode groups to train or held-out splits."""
    arr = np.asarray(groups)
    uniq = np.unique(arr)
    np.random.default_rng(seed).shuffle(uniq)
    keep = set(uniq[: int(train_frac * len(uniq))])
    return np.array([g in keep for g in arr], dtype=bool)


def fit_l2_logistic(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    lam: float,
    max_iter: int = 300,
) -> tuple[np.ndarray, float]:
    """Fit weighted L2-regularized binary logistic regression with L-BFGS."""
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(y, dtype=np.float32))
    wt = torch.from_numpy((weights / weights.sum()).astype(np.float32))
    w = torch.zeros(Xt.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = Xt @ w + b
        ce = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt, reduction="none")
        loss = (wt * ce).sum() + lam * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy().copy(), float(b.detach())


def fit_pooled_probe(
    domains: Mapping[str, Mapping[str, np.ndarray]],
    lambdas: Sequence[float] = (1e-3, 1e-2, 3e-2, 1e-1, 3e-1),
    inner_val_frac: float = 0.2,
    seed: int = 0,
) -> dict:
    """Fit a single shared linear direction across one or more domains.

    Each domain dict must contain:
      X: [N, H] activations at the target layer
      y: [N] binary commitment labels
      group: [N] prompt or episode identifiers for leak-free splitting
    """
    names = list(domains.keys())
    sub_idx: dict[str, np.ndarray] = {}
    val_idx: dict[str, np.ndarray] = {}
    for name in names:
        groups = domains[name]["group"]
        train_mask = split_by_group(groups, train_frac=1.0 - inner_val_frac, seed=seed)
        sub_idx[name] = np.flatnonzero(train_mask)
        val_idx[name] = np.flatnonzero(~train_mask)

    def build_matrix(idx_map: Mapping[str, np.ndarray]):
        centered, ys, ws, means = [], [], [], {}
        for name in names:
            Xn = np.asarray(domains[name]["X"][idx_map[name]], dtype=np.float32)
            yn = np.asarray(domains[name]["y"][idx_map[name]], dtype=np.int64)
            means[name] = Xn.mean(axis=0)
            centered.append(Xn - means[name])
            ys.append(yn)
            ws.append(balanced_weights(yn) / len(names))
        X_cat = np.concatenate(centered, axis=0)
        sd = X_cat.std(axis=0) + 1e-6
        return X_cat / sd, np.concatenate(ys), np.concatenate(ws), sd, means

    X_sub, y_sub, w_sub, sd_sub, means_sub = build_matrix(sub_idx)
    best_lam = float(lambdas[0])
    best_score = -1.0
    for lam in lambdas:
        coef, _ = fit_l2_logistic(X_sub, y_sub, w_sub, float(lam))
        aucs = []
        for name in names:
            Xv = np.asarray(domains[name]["X"][val_idx[name]], dtype=np.float32)
            yv = np.asarray(domains[name]["y"][val_idx[name]], dtype=np.int64)
            logits = ((Xv - means_sub[name]) / sd_sub) @ coef
            aucs.append(auroc(logits, yv))
        score = float(np.nanmean(aucs))
        if score > best_score:
            best_score = score
            best_lam = float(lam)

    full_idx = {name: np.arange(len(domains[name]["y"])) for name in names}
    X_full, y_full, w_full, sd_full, means_full = build_matrix(full_idx)
    coef_full, bias_full = fit_l2_logistic(X_full, y_full, w_full, best_lam)
    return {
        "w": coef_full.astype(np.float32),
        "b": float(bias_full),
        "sd": sd_full.astype(np.float32),
        "means": {k: v.astype(np.float32) for k, v in means_full.items()},
        "lam": best_lam,
        "inner_auroc": best_score,
    }


def calibrate_platt(raw_logits: np.ndarray, labels: np.ndarray, max_iter: int = 150) -> tuple[float, float]:
    """Fit two-parameter Platt scaling P = sigmoid(a * s + c)."""
    st = torch.tensor(np.asarray(raw_logits, dtype=np.float32))
    yt = torch.tensor(np.asarray(labels, dtype=np.float32))
    a = torch.tensor(1.0, requires_grad=True)
    c = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.LBFGS([a, c], lr=1.0, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(a * st + c, yt).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return float(a.detach()), float(c.detach())


def calibrate_match_tail(
    raw_logits: np.ndarray,
    rollout_groups: Sequence[tuple[np.ndarray, np.ndarray]],
    target_fire_rate: float,
    target_mean_tail: float,
    p0: float = DEFAULT_P0,
) -> tuple[float, float]:
    """Choose (a, c) matching a reference probe's firing rate at p0 and mean soft tail."""
    s = np.asarray(raw_logits, dtype=np.float64)
    logit_p0 = math.log(p0 / (1.0 - p0))
    best: tuple[float, float, float] | None = None
    for a in np.exp(np.linspace(math.log(0.05), math.log(50.0), 400)):
        c = float(logit_p0 - np.quantile(a * s, 1.0 - target_fire_rate))
        probs = sigmoid(a * s + c)
        mean_tail = float(np.mean([(ramp(probs[idx], p0) * seg).sum() for idx, seg in rollout_groups]))
        err = abs(mean_tail - target_mean_tail)
        if best is None or err < best[2]:
            best = (float(a), c, err)
    assert best is not None
    return best[0], best[1]


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def sample_random_direction(
    Z: np.ndarray,
    labels: np.ndarray,
    positions: np.ndarray,
    groups: Sequence,
    w_ref: np.ndarray,
    seed: int = 0,
    max_tries: int = 200000,
) -> np.ndarray:
    """Sample a chance-level direction in standardized hidden space orthogonal to w_ref."""
    y = np.asarray(labels, dtype=np.int64)
    pos = np.asarray(positions, dtype=np.float64)
    half = split_by_group(groups, train_frac=0.5, seed=seed + 1)
    w_unit = w_ref / (np.linalg.norm(w_ref) + 1e-12)
    scale = 1.0 / math.sqrt(3.0)
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        u = rng.standard_normal(Z.shape[1]).astype(np.float32)
        u /= np.linalg.norm(u)
        if abs(float(np.dot(u, w_unit))) >= 0.05:
            continue
        scores = Z @ u
        if abs(auroc(scores[half], y[half]) - 0.5) > 0.01 or abs(_spearman(scores[half], pos[half])) >= 0.02:
            continue
        if abs(auroc(scores[~half], y[~half]) - 0.5) <= 0.01 and abs(_spearman(scores[~half], pos[~half])) < 0.02:
            return (u * scale).astype(np.float32)
    raise RuntimeError("Failed to find a chance-level random direction within max_tries")


@dataclass
class ProbeSpec:
    """Frozen linear commitment probe in standardized residual coordinates."""

    w: np.ndarray
    b: float
    mu: np.ndarray
    sd: np.ndarray
    layer: int
    a_cal: float = 1.0
    b_cal: float = 0.0

    def logits(self, feats: np.ndarray) -> np.ndarray:
        z = (np.asarray(feats, dtype=np.float64) - self.mu) / self.sd
        return z @ self.w + self.b

    def score(self, feats: np.ndarray) -> np.ndarray:
        return sigmoid(self.a_cal * self.logits(feats) + self.b_cal)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".npz":
            np.savez(
                path,
                w=self.w.astype(np.float32),
                b=np.array(self.b, dtype=np.float32),
                mu=self.mu.astype(np.float32),
                sd=self.sd.astype(np.float32),
                layer=np.array(self.layer, dtype=np.int64),
                a_cal=np.array(self.a_cal, dtype=np.float32),
                c_cal=np.array(self.b_cal, dtype=np.float32),
            )
        else:
            torch.save(
                {
                    "w": torch.tensor(self.w, dtype=torch.float32),
                    "b": float(self.b),
                    "mu": torch.tensor(self.mu, dtype=torch.float32),
                    "sd": torch.tensor(self.sd, dtype=torch.float32),
                    "layer": int(self.layer),
                    "a_cal": float(self.a_cal),
                    "b_cal": float(self.b_cal),
                },
                path,
            )

    @classmethod
    def load(cls, path: str | Path, calib: tuple[float, float] | None = None) -> "ProbeSpec":
        path = Path(path)
        if path.suffix == ".npz":
            z = np.load(path)
            a_cal = float(z["a_cal"]) if "a_cal" in z else 1.0
            b_cal = float(z["c_cal"]) if "c_cal" in z else float(z["b_cal"]) if "b_cal" in z else 0.0
            if calib is not None:
                a_cal, b_cal = calib
            return cls(
                w=np.asarray(z["w"], dtype=np.float64).ravel(),
                b=float(np.asarray(z["b"]).ravel()[0]),
                mu=np.asarray(z["mu"], dtype=np.float64).ravel(),
                sd=np.asarray(z["sd"], dtype=np.float64).ravel(),
                layer=int(np.asarray(z["layer"]).ravel()[0]),
                a_cal=float(a_cal),
                b_cal=float(b_cal),
            )

        data = torch.load(path, weights_only=False)
        a_cal = float(data.get("a_cal", 1.0))
        b_cal = float(data.get("b_cal", 0.0))
        if "calib" in data and "a_cal" not in data:
            a_cal, b_cal = float(data["calib"][0]), float(data["calib"][1])
        sidecar = path.with_suffix(".json")
        if sidecar.exists() and "a_cal" not in data:
            meta = json.loads(sidecar.read_text())
            if "calib_a" in meta:
                a_cal, b_cal = float(meta["calib_a"]), float(meta.get("calib_b", 0.0))
        if calib is not None:
            a_cal, b_cal = calib
        return cls(
            w=np.asarray(data["w"].float().numpy() if isinstance(data["w"], torch.Tensor) else data["w"], dtype=np.float64).ravel(),
            b=float(np.asarray(data["b"]).ravel()[0]),
            mu=np.asarray(data["mu"].float().numpy() if isinstance(data["mu"], torch.Tensor) else data["mu"], dtype=np.float64).ravel(),
            sd=np.asarray(data["sd"].float().numpy() if isinstance(data["sd"], torch.Tensor) else data["sd"], dtype=np.float64).ravel(),
            layer=int(data["layer"]),
            a_cal=float(a_cal),
            b_cal=float(b_cal),
        )
