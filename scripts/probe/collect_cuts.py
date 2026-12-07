"""Sample base-model responses, label commitment cuts via forced answers, and extract hidden states."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from said.rewards.math_reward import grade_boxed
from said.rewards.memory_reward import extract_answer, normalize_answer
from said.cuts import commitment_cut, text_cut_offsets


def _split_reasoning(response: str, domain: str, thinking: bool) -> tuple[str, str, bool]:
    if thinking:
        idx = response.find("</think>")
        if idx < 0:
            return response, "", False
        return response[:idx], response[idx + len("</think>") :], True
    if domain == "memory":
        idx = response.rfind("\\boxed{")
        if idx < 0:
            return response, "", False
        return response[:idx], response[idx:], True
    idx = response.rfind("\\boxed{")
    if idx < 0:
        return response, "", False
    return response[:idx], response[idx:], True


def _force_suffix(domain: str, thinking: bool) -> str:
    if domain == "math":
        return "\n</think>\n\nThe final answer is $\\boxed{" if thinking else "\n\nThe final answer is $\\boxed{"
    return "\n</think>\n" if thinking else "\n\nThe final answer is \\boxed{"


def _grade_final(response: str, gold, domain: str, thinking: bool) -> int:
    if domain == "math":
        _, ans, closed = _split_reasoning(response, domain, thinking)
        if not closed:
            return 0
        return int(grade_boxed(ans, str(gold))["acc"] > 0.0)
    ans, closed = extract_answer(response, thinking=thinking)
    if not closed:
        return 0
    na = normalize_answer(ans)
    golds = json.loads(gold) if isinstance(gold, str) else list(gold)
    return int(any(normalize_answer(g) and normalize_answer(g) in na for g in golds))


def _grade_forced(forced_text: str, gold, domain: str, thinking: bool) -> int:
    if domain == "math":
        return int(grade_boxed("\\boxed{" + forced_text, str(gold))["acc"] > 0.0)
    if thinking:
        ans = forced_text.strip().splitlines()[0].strip() if forced_text.strip() else ""
    else:
        ans = forced_text.split("}")[0].strip()
    na = normalize_answer(ans)
    golds = json.loads(gold) if isinstance(gold, str) else list(gold)
    return int(any(normalize_answer(g) and normalize_answer(g) in na for g in golds))


def _load_prompts(path: Path, limit: int) -> list[dict]:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        rows = []
        for idx, row in df.iterrows():
            prompt = row["prompt"]
            msgs = list(prompt) if not isinstance(prompt, str) else [{"role": "user", "content": prompt}]
            rm = row["reward_model"]
            gold = rm["ground_truth"] if isinstance(rm, dict) else rm
            extra = row["extra_info"] if "extra_info" in row and isinstance(row["extra_info"], dict) else {}
            pid = str(extra.get("id", extra.get("index", idx)))
            rows.append({"pid": pid, "msgs": msgs, "gold": gold})
    else:
        rows = []
        for idx, line in enumerate(path.open()):
            obj = json.loads(line)
            msgs = obj.get("msgs") or [{"role": "user", "content": obj["problem"]}]
            gold = obj.get("gold", obj.get("answer"))
            rows.append({"pid": str(obj.get("id", idx)), "msgs": msgs, "gold": gold})
    return rows[:limit] if limit > 0 else rows


def _format_prompt(tokenizer, msgs: list[dict], thinking: bool) -> str:
    return tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


def cmd_rollouts(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model)
    items = _load_prompts(args.data, args.limit)
    prompts = [_format_prompt(tok, it["msgs"], args.thinking) for it in items]
    max_prompt_len = max(len(tok(p, add_special_tokens=False).input_ids) for p in prompts)

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=max_prompt_len + args.max_tokens + 64,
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
    outputs = llm.generate(prompts, sp)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for it, prompt, out in zip(items, prompts, outputs):
            for s_idx, cand in enumerate(out.outputs):
                corr = _grade_final(cand.text, it["gold"], args.domain, args.thinking)
                rec = {
                    "pid": it["pid"],
                    "sample": s_idx,
                    "prompt": prompt,
                    "gold": it["gold"],
                    "response": cand.text,
                    "n_tokens": len(cand.token_ids),
                    "finish_reason": cand.finish_reason,
                    "correct": corr,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote rollouts -> {args.out}")


def cmd_forced(args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams

    rows = [json.loads(line) for line in args.rollouts.open()]
    suffix = _force_suffix(args.domain, args.thinking)

    cut_items = []
    prompts = []
    for row in rows:
        reasoning, _, closed = _split_reasoning(row["response"], args.domain, args.thinking)
        if not closed:
            continue
        for ci, offset in enumerate(text_cut_offsets(reasoning, max_cuts=args.max_cuts, min_chars=args.min_chars)):
            cut_items.append((row, ci, offset))
            prompts.append(row["prompt"] + reasoning[:offset] + suffix)

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enable_prefix_caching=True,
    )
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=args.force_max_tokens))

    by_rollout: dict[tuple[str, int], list[dict]] = collections.defaultdict(list)
    for (row, ci, offset), out in zip(cut_items, outs):
        forced_text = out.outputs[0].text
        label = _grade_forced(forced_text, row["gold"], args.domain, args.thinking)
        by_rollout[(row["pid"], row["sample"])].append(
            {"cut": ci, "prefix_end": offset, "label": label, "forced_text": forced_text[:120]}
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_cuts = 0
    with args.out.open("w") as f:
        for row in rows:
            cuts = sorted(by_rollout.get((row["pid"], row["sample"]), []), key=lambda d: d["cut"])
            if not cuts:
                continue
            t_star = commitment_cut([bool(d["label"]) for d in cuts]) if row["correct"] else None
            for d in cuts:
                n_cuts += 1
                rec = {
                    "pid": row["pid"],
                    "sample": row["sample"],
                    "chunk": d["cut"],
                    "prefix_end": d["prefix_end"],
                    "forced_correct": d["label"],
                    "commit_cut": -1 if t_star is None else t_star,
                    "committed": int(t_star is not None and d["cut"] >= t_star),
                    "final_correct": row["correct"],
                    "n_tokens": row["n_tokens"],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {n_cuts} labeled cuts -> {args.out}")


def _load_hf_model(model_path: str):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    cfg_path = Path(model_path) / "config.json"
    is_vlm = cfg_path.exists() and "vision_config" in json.loads(cfg_path.read_text())
    cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    model = cls.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    layers = model.model.language_model.layers if is_vlm else model.model.layers
    return model, layers


def cmd_extract(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    rows = {(r["pid"], r["sample"]): r for r in map(json.loads, args.rollouts.open())}
    by_rollout: dict[tuple[str, int], list[dict]] = collections.defaultdict(list)
    for line in args.labels.open():
        rec = json.loads(line)
        by_rollout[(rec["pid"], rec["sample"])].append(rec)

    tok = AutoTokenizer.from_pretrained(args.model)
    model, layers = _load_hf_model(args.model)
    n_layers = len(layers)
    if args.layers == "all":
        hs_indices = list(range(1, n_layers + 1))
    else:
        hs_indices = [int(x) for x in args.layers.split(",")]

    captured: dict[int, np.ndarray] = {}
    positions_ref: list[list[int]] = [[]]
    handles = []
    for hs in hs_indices:
        hook_layer = hs - 1

        def make_hook(idx: int):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[idx] = h[0, positions_ref[0], :].float().cpu().numpy().astype(np.float16)

            return _hook

        handles.append(layers[hook_layer].register_forward_hook(make_hook(hs)))

    feats_list = []
    labels_list = []
    pos_list = []
    groups_list = []
    keys = []
    try:
        for key, cuts in sorted(by_rollout.items()):
            row = rows[key]
            reasoning, _, _ = _split_reasoning(row["response"], args.domain, args.thinking)
            prompt_ids = tok(row["prompt"], add_special_tokens=False).input_ids
            enc = tok(reasoning, add_special_tokens=False, return_offsets_mapping=True)
            full_ids = prompt_ids + enc.input_ids

            cuts_sorted = sorted(cuts, key=lambda d: d["chunk"])
            cut_tok_pos = []
            for d in cuts_sorted:
                last_tok = 0
                for ti, (s_off, _e_off) in enumerate(enc.offset_mapping):
                    if s_off < d["prefix_end"]:
                        last_tok = ti
                    else:
                        break
                cut_tok_pos.append(len(prompt_ids) + last_tok)

            positions_ref[0] = cut_tok_pos
            with torch.inference_mode():
                model(input_ids=torch.tensor([full_ids], device="cuda"), use_cache=False, logits_to_keep=1)

            stacked = np.stack([captured[hs] for hs in hs_indices], axis=1)
            feats_list.append(stacked)
            for d, tok_idx in zip(cuts_sorted, cut_tok_pos):
                rel_pos = tok_idx - len(prompt_ids)
                labels_list.append(int(d["committed"]))
                pos_list.append(int(rel_pos))
                groups_list.append(str(d["pid"]))
                keys.append({**d, "token_pos": int(rel_pos)})
    finally:
        for h in handles:
            h.remove()

    acts = np.concatenate(feats_list, axis=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        acts=acts,
        layers=np.array(hs_indices, dtype=np.int64),
        labels=np.array(labels_list, dtype=np.int64),
        positions=np.array(pos_list, dtype=np.int64),
        groups=np.array(groups_list),
    )
    args.out.with_suffix(".keys.json").write_text(json.dumps(keys))
    print(f"wrote acts {acts.shape} -> {args.out}")


def _parse_tool_signature(text: str) -> tuple[str, str]:
    import re

    m_fn = re.search(r"<function=([^>\s]+)", text)
    if not m_fn:
        return ("text", "")
    fn = m_fn.group(1).strip()
    params = sorted(re.findall(r"<parameter=([^>\s]+)>(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)", text, re.DOTALL))
    norm_params = json.dumps([(k.strip(), v.strip()) for k, v in params])
    return ("tool", f"{fn}:{norm_params}")


def cmd_tau2(args: argparse.Namespace) -> None:
    """Label multi-turn tau2-bench tool-call turns via forced actions and extract hidden states."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from said.cuts import build_para_lut, extract_turns, is_tool_turn, special_token_ids, turn_cuts

    tok = AutoTokenizer.from_pretrained(args.model)
    sp = special_token_ids(tok)
    lut = build_para_lut(tok)
    is_para = lambda tid: bool(lut[tid]) if 0 <= tid < len(lut) else False
    close_ids = tok.encode("</think>\n\n", add_special_tokens=False)

    episodes = sorted(args.episodes_dir.glob("*.json"))
    if args.limit > 0:
        episodes = episodes[: args.limit]

    turn_records = []
    prompts = []
    for ep_path in episodes:
        ep = json.loads(ep_path.read_text())
        ids = list(ep["initial_prompt_ids"]) + [t for _, seg in ep["segments"] for t in seg]
        for t_idx, (c0, r0, r1) in enumerate(extract_turns(ids, sp)):
            if not is_tool_turn(ids, r1, sp):
                continue
            reads = turn_cuts(ids, c0, r0, r1, is_para)
            if len(reads) < 2:
                continue
            end_turn = next((j for j in range(r1, len(ids)) if ids[j] == sp["im_end"]), len(ids))
            actual_sig = _parse_tool_signature(tok.decode(ids[r1 + 1 : end_turn], skip_special_tokens=False))
            turn_records.append((ep_path.name, t_idx, ids, r0, reads, actual_sig))
            for cut_pos in reads[:-1]:
                prompts.append({"prompt_token_ids": ids[: cut_pos + 1] + close_ids})

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enable_prefix_caching=True,
    )
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=args.force_max_tokens))
    del llm
    torch.cuda.empty_cache()

    model, layers = _load_hf_model(args.model)
    hs_indices = list(range(1, len(layers) + 1)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    captured: dict[int, np.ndarray] = {}
    pos_ref: list[list[int]] = [[]]
    handles = []
    for hs in hs_indices:
        def make_hook(idx: int):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[idx] = h[0, pos_ref[0], :].float().cpu().numpy().astype(np.float16)

            return _hook

        handles.append(layers[hs - 1].register_forward_hook(make_hook(hs)))

    feats_list, labels_list, pos_list, groups_list, keys = [], [], [], [], []
    out_cursor = 0
    try:
        for ep_name, t_idx, ids, r0, reads, actual_sig in turn_records:
            n_cuts = len(reads) - 1
            cut_outs = outs[out_cursor : out_cursor + n_cuts]
            out_cursor += n_cuts
            agreements = [_parse_tool_signature(o.outputs[0].text) == actual_sig for o in cut_outs]
            t_star = commitment_cut(agreements)
            if t_star is None:
                continue
            cut_positions = reads[:-1]
            pos_ref[0] = cut_positions
            with torch.inference_mode():
                model(input_ids=torch.tensor([ids[: cut_positions[-1] + 1]], device="cuda"), use_cache=False, logits_to_keep=1)
            feats_list.append(np.stack([captured[hs] for hs in hs_indices], axis=1))
            for k_idx, cut_pos in enumerate(cut_positions):
                labels_list.append(int(k_idx >= t_star))
                pos_list.append(max(int(cut_pos - r0 + 1), 0))
                groups_list.append(ep_name)
                keys.append({"episode": ep_name, "turn": t_idx, "cut": k_idx, "token_pos": int(cut_pos), "commit_cut": t_star})
    finally:
        for h in handles:
            h.remove()

    acts = np.concatenate(feats_list, axis=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        acts=acts,
        layers=np.array(hs_indices, dtype=np.int64),
        labels=np.array(labels_list, dtype=np.int64),
        positions=np.array(pos_list, dtype=np.int64),
        groups=np.array(groups_list),
    )
    args.out.with_suffix(".keys.json").write_text(json.dumps(keys))
    print(f"wrote tau2 acts {acts.shape} -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect base rollouts, forced-answer labels, and layer activations.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ro = sub.add_parser("rollouts")
    p_ro.add_argument("--domain", choices=["math", "memory"], required=True)
    p_ro.add_argument("--model", required=True)
    p_ro.add_argument("--data", type=Path, required=True)
    p_ro.add_argument("--out", type=Path, required=True)
    p_ro.add_argument("--thinking", type=int, default=1)
    p_ro.add_argument("--n-samples", type=int, default=4)
    p_ro.add_argument("--max-tokens", type=int, default=8192)
    p_ro.add_argument("--temperature", type=float, default=0.6)
    p_ro.add_argument("--top-p", type=float, default=0.95)
    p_ro.add_argument("--top-k", type=int, default=20)
    p_ro.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p_ro.add_argument("--limit", type=int, default=0)
    p_ro.add_argument("--seed", type=int, default=0)

    p_fc = sub.add_parser("forced")
    p_fc.add_argument("--domain", choices=["math", "memory"], required=True)
    p_fc.add_argument("--model", required=True)
    p_fc.add_argument("--rollouts", type=Path, required=True)
    p_fc.add_argument("--out", type=Path, required=True)
    p_fc.add_argument("--thinking", type=int, default=1)
    p_fc.add_argument("--max-cuts", type=int, default=24)
    p_fc.add_argument("--min-chars", type=int, default=120)
    p_fc.add_argument("--force-max-tokens", type=int, default=40)
    p_fc.add_argument("--max-model-len", type=int, default=16384)
    p_fc.add_argument("--gpu-memory-utilization", type=float, default=0.88)

    p_ex = sub.add_parser("extract")
    p_ex.add_argument("--domain", choices=["math", "memory"], required=True)
    p_ex.add_argument("--model", required=True)
    p_ex.add_argument("--rollouts", type=Path, required=True)
    p_ex.add_argument("--labels", type=Path, required=True)
    p_ex.add_argument("--layers", default="20", help="Comma-separated hidden_states indices or 'all'")
    p_ex.add_argument("--out", type=Path, required=True)
    p_ex.add_argument("--thinking", type=int, default=1)

    p_t2 = sub.add_parser("tau2")
    p_t2.add_argument("--model", required=True)
    p_t2.add_argument("--episodes-dir", type=Path, required=True)
    p_t2.add_argument("--layers", default="20", help="Comma-separated hidden_states indices or 'all'")
    p_t2.add_argument("--out", type=Path, required=True)
    p_t2.add_argument("--force-max-tokens", type=int, default=128)
    p_t2.add_argument("--max-model-len", type=int, default=32768)
    p_t2.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p_t2.add_argument("--limit", type=int, default=0)

    args = ap.parse_args()
    if args.cmd == "tau2":
        cmd_tau2(args)
        return
    args.thinking = bool(args.thinking)
    if args.cmd == "rollouts":
        cmd_rollouts(args)
    elif args.cmd == "forced":
        cmd_forced(args)
    else:
        cmd_extract(args)


if __name__ == "__main__":
    main()
