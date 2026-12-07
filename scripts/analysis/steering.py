"""Finite-step forward activation steering along the commitment direction and Jacobian-lens token projection."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from said.probe import ProbeSpec

WORD_RE = re.compile(r"^\s?[A-Za-z][A-Za-z'\-]{1,}$")


def _load_hf_model(model_path: str, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    cfg_path = Path(model_path) / "config.json"
    is_vlm = cfg_path.exists() and "vision_config" in json.loads(cfg_path.read_text())
    cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    model = cls.from_pretrained(model_path, dtype=dtype, device_map="cuda", attn_implementation="sdpa").eval()
    layers = model.model.language_model.layers if is_vlm else model.model.layers
    return model, layers


def _unit_raw_direction(probe: ProbeSpec) -> np.ndarray:
    vec = (probe.w / probe.sd).astype(np.float32)
    return vec / max(float(np.linalg.norm(vec)), 1e-12)


def _position_direction(acts_npz: Path, layer: int) -> np.ndarray:
    z = np.load(acts_npz, allow_pickle=True)
    layers = [int(x) for x in z["layers"]]
    X = z["acts"][:, layers.index(layer), :].astype(np.float32)
    pos = z["positions"].astype(np.float32)
    Xc = X - X.mean(axis=0, keepdims=True)
    pc = pos - pos.mean()
    vec = (Xc.T @ pc) / max(float(np.dot(pc, pc)), 1e-12)
    return vec / max(float(np.linalg.norm(vec)), 1e-12)


def cmd_steer(args: argparse.Namespace) -> None:
    """Measure stopping-token probability shifts under residual-stream steering at uncommitted cuts."""
    from transformers import AutoTokenizer

    probe = ProbeSpec.load(args.probe)
    hook_layer = args.layer if args.layer >= 0 else probe.layer - 1
    u_commit = _unit_raw_direction(probe)
    dim = len(u_commit)

    z = np.load(args.acts, allow_pickle=True)
    layers_avail = [int(x) for x in z["layers"]]
    X_all = z["acts"][:, layers_avail.index(probe.layer), :].astype(np.float32)
    y_all = z["labels"].astype(np.int64)
    gap = float((X_all[y_all == 1] @ u_commit).mean() - (X_all[y_all == 0] @ u_commit).mean())
    alphas = [float(x) * gap for x in args.multipliers.split(",")]

    directions: list[tuple[str, np.ndarray]] = [("commit", u_commit)]
    directions.append(("position", _position_direction(args.acts, probe.layer)))
    rng = np.random.default_rng(args.seed)
    for r_idx in range(args.n_random):
        rv = rng.standard_normal(dim).astype(np.float32)
        rv /= max(float(np.linalg.norm(rv)), 1e-12)
        directions.append((f"rand_{r_idx}", rv))

    tok = AutoTokenizer.from_pretrained(args.model)
    model, layers = _load_hf_model(args.model, dtype=torch.bfloat16)
    nl_id = tok.encode("\n", add_special_tokens=False)[-1]
    stop_ids = tok.encode(args.stop_token, add_special_tokens=False)
    stop_id = stop_ids[0] if stop_ids else tok.convert_tokens_to_ids(args.stop_token)

    rollouts = {(str(r["pid"]), int(r["sample"])): r for r in map(json.loads, args.rollouts.open())}
    cuts = [json.loads(line) for line in args.labels.open() if int(json.loads(line)["committed"]) == 0]
    if args.limit > 0:
        cuts = cuts[: args.limit]

    settings: list[tuple[str, float, torch.Tensor]] = [
        ("none", 0.0, torch.zeros(dim, dtype=torch.float32, device="cuda"))
    ]
    for name, vec in directions:
        vt = torch.tensor(vec, dtype=torch.float32, device="cuda")
        for alpha in alphas:
            settings.append((name, float(alpha), float(alpha) * vt))

    delta_ref = [None]
    start_ref = [0]

    def hook_fn(_mod, _inp, out):
        if delta_ref[0] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        h[:, start_ref[0] :, :] += delta_ref[0][:, None, :].to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    handle = layers[hook_layer].register_forward_hook(hook_fn)
    records = []
    try:
        with torch.inference_mode():
            for cut in cuts:
                row = rollouts[(str(cut["pid"]), int(cut["sample"]))]
                resp = row["response"]
                idx = resp.find(args.stop_token)
                reasoning = resp[:idx] if idx >= 0 else resp
                p_ids = tok(row["prompt"], add_special_tokens=False).input_ids
                r_ids = tok(reasoning[: cut["prefix_end"]], add_special_tokens=False).input_ids
                inp_ids = p_ids + r_ids + [nl_id]
                start_ref[0] = len(p_ids)
                cut_out = []
                for i in range(0, len(settings), args.batch_size):
                    batch_sets = settings[i : i + args.batch_size]
                    delta_ref[0] = torch.stack([v for _, _, v in batch_sets], dim=0)
                    inp_t = torch.tensor([inp_ids] * len(batch_sets), device="cuda")
                    logp = model(input_ids=inp_t, use_cache=False, logits_to_keep=2).logits.float().log_softmax(-1)
                    for j, (name, alpha, _) in enumerate(batch_sets):
                        cut_out.append(
                            {
                                "dir": name,
                                "alpha": alpha,
                                "logp_nl": float(logp[j, 0, nl_id]),
                                "logp_stop": float(logp[j, 1, stop_id]),
                            }
                        )
                delta_ref[0] = None
                records.append({"pid": cut["pid"], "sample": cut["sample"], "chunk": cut["chunk"], "out": cut_out})
    finally:
        handle.remove()

    by_dir_mult: dict[str, list[float]] = {}
    for rec in records:
        base = next(x for x in rec["out"] if x["dir"] == "none")
        base_stop = base["logp_nl"] + base["logp_stop"]
        for x in rec["out"]:
            if x["dir"] == "none":
                continue
            key = f"{x['dir']}@{x['alpha']:+.3f}"
            by_dir_mult.setdefault(key, []).append(float(np.exp((x["logp_nl"] + x["logp_stop"]) - base_stop)))

    summary = {
        "n_cuts": len(records),
        "hook_layer": hook_layer,
        "commit_gap": gap,
        "mean_stop_prob_ratio": {k: float(np.mean(v)) for k, v in by_dir_mult.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def cmd_jlens(args: argparse.Namespace) -> None:
    """Project the commitment direction to output token logits using a fitted Jacobian lens."""
    import jlens
    from transformers import AutoModelForCausalLM, AutoTokenizer

    probe = ProbeSpec.load(args.probe)
    layer = args.layer if args.layer >= 0 else probe.layer - 1
    tok = AutoTokenizer.from_pretrained(args.model)
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.load(str(args.lens))

    vocab = [tok.decode([i]) for i in range(hf.get_output_embeddings().weight.shape[0])]
    vec = torch.tensor(_unit_raw_direction(probe), dtype=torch.float32)[None]
    with torch.inference_mode():
        logits = model.unembed(lens.transport(vec, layer))[0].float().numpy().astype(np.float64)
    mu, sd = float(logits.mean()), float(logits.std())

    def top_words(order: np.ndarray, sign: int) -> list[dict]:
        out, seen = [], set()
        for idx in order:
            s = vocab[int(idx)]
            if WORD_RE.match(s) and s.strip().lower() not in seen:
                seen.add(s.strip().lower())
                out.append({"token": s.strip(), "logit": float(logits[idx]), "z": float(sign * (logits[idx] - mu) / sd)})
            if len(out) == args.top_k:
                break
        return out

    res = {
        "layer": layer,
        "committed_side": top_words(np.argsort(-logits), 1),
        "uncommitted_side": top_words(np.argsort(logits), -1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v[:10] if isinstance(v, list) else v for k, v in res.items()}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Forward activation steering and Jacobian-lens readout.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("steer")
    p_st.add_argument("--model", required=True)
    p_st.add_argument("--probe", type=Path, required=True)
    p_st.add_argument("--acts", type=Path, required=True)
    p_st.add_argument("--rollouts", type=Path, required=True)
    p_st.add_argument("--labels", type=Path, required=True)
    p_st.add_argument("--out", type=Path, required=True)
    p_st.add_argument("--layer", type=int, default=-1, help="Decoder layer index (defaults to probe.layer - 1)")
    p_st.add_argument("--stop-token", default="</think>", help="Stopping delimiter token (e.g. </think> or \\boxed{)")
    p_st.add_argument("--multipliers", default="-2,-1,1,2")
    p_st.add_argument("--n-random", type=int, default=8)
    p_st.add_argument("--batch-size", type=int, default=4)
    p_st.add_argument("--limit", type=int, default=160)
    p_st.add_argument("--seed", type=int, default=0)

    p_jl = sub.add_parser("jlens")
    p_jl.add_argument("--model", required=True)
    p_jl.add_argument("--probe", type=Path, required=True)
    p_jl.add_argument("--lens", type=Path, required=True)
    p_jl.add_argument("--out", type=Path, required=True)
    p_jl.add_argument("--layer", type=int, default=-1)
    p_jl.add_argument("--top-k", type=int, default=100)

    args = ap.parse_args()
    if args.cmd == "steer":
        cmd_steer(args)
    else:
        cmd_jlens(args)


if __name__ == "__main__":
    main()
