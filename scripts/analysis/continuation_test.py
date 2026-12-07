"""Counterfactual continuation test comparing commitment t*, written answers, and hesitation cues."""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

from said.rewards.math_reward import grade_boxed
from said.rewards.memory_reward import extract_answer, normalize_answer
from said.cuts import commitment_cut
from said.probe import auroc

HESITATION_RE = re.compile(r"\b(?:wait|hmm+)\b", re.IGNORECASE)


def _last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    j, depth = idx + 7, 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[idx + 7 : j - 1] if depth == 0 else None


def _norm_boxed(val: str | None) -> str | None:
    if not val:
        return None
    return (
        re.sub(r"\\left|\\right|\\!|\\,|\\;|\s|\$", "", val)
        .replace("dfrac", "frac")
        .replace("tfrac", "frac")
        .rstrip(".")
    )


def _extract_final_norm(text: str, domain: str, thinking: bool) -> str | None:
    if domain == "math":
        part = text[text.find("</think>") + len("</think>") :] if (thinking and "</think>" in text) else text
        return _norm_boxed(_last_boxed(part))
    ans, closed = extract_answer(text, thinking=thinking)
    if not closed:
        return None
    normed = normalize_answer(ans)
    return normed if normed else None


def _written_in_prefix(prefix: str, final_ans: str | None, domain: str) -> bool:
    if not final_ans:
        return False
    if domain == "math":
        pre = _norm_boxed(prefix) or ""
        if re.fullmatch(r"-?\d+", final_ans):
            return re.search(r"(?<![\d.])" + re.escape(final_ans) + r"(?![\d.])", pre) is not None
        return final_ans in pre
    return f" {final_ans} " in f" {normalize_answer(prefix)} "


def cmd_sample(args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams

    rows = {(r["pid"], r["sample"]): r for r in map(json.loads, args.rollouts.open())}
    cuts = [json.loads(line) for line in args.labels.open()]
    if args.limit > 0:
        cuts = cuts[: args.limit]

    prompts = []
    valid_cuts = []
    for cut in cuts:
        row = rows[(cut["pid"], cut["sample"])]
        resp = row["response"]
        if args.thinking:
            idx = resp.find("</think>")
            reasoning = resp[:idx] if idx >= 0 else resp
        else:
            idx = resp.rfind("\\boxed{")
            reasoning = resp[:idx] if idx >= 0 else resp
        prefix = reasoning[: cut["prefix_end"]]
        prompts.append(row["prompt"] + prefix)
        valid_cuts.append((cut, row, prefix))

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enable_prefix_caching=True,
        seed=args.seed,
    )
    sp = SamplingParams(
        n=args.n_continuations,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )
    outputs = llm.generate(prompts, sp)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for (cut, row, prefix), out in zip(valid_cuts, outputs):
            cont_answers = []
            cont_correct = []
            for cand in out.outputs:
                full = prefix + cand.text
                cont_answers.append(_extract_final_norm(full, args.domain, args.thinking))
                if args.domain == "math":
                    part = full[full.find("</think>") + len("</think>") :] if (args.thinking and "</think>" in full) else full
                    cont_correct.append(int(grade_boxed(part, str(row["gold"]))["acc"] > 0.0))
                else:
                    ans, closed = extract_answer(full, thinking=args.thinking)
                    golds = json.loads(row["gold"]) if isinstance(row["gold"], str) else list(row["gold"])
                    na = normalize_answer(ans) if closed else ""
                    cont_correct.append(int(bool(closed) and any(normalize_answer(g) in na for g in golds if normalize_answer(g))))
            rec = {
                **cut,
                "final_answer": _extract_final_norm(row["response"], args.domain, args.thinking),
                "cont_answers": cont_answers,
                "cont_correct": cont_correct,
                "written": int(_written_in_prefix(prefix, _extract_final_norm(row["response"], args.domain, args.thinking), args.domain)),
                "after_hesitation": int(HESITATION_RE.search(prefix) is not None),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(valid_cuts)} continuation records -> {args.out}")


def cmd_score(args: argparse.Namespace) -> None:
    records = [json.loads(line) for line in args.continuations.open()]
    by_ro: dict[tuple[str, int], list[dict]] = collections.defaultdict(list)
    for rec in records:
        by_ro[(rec["pid"], rec["sample"])].append(rec)

    y_keep = []
    sig_tstar = []
    sig_written = []
    sig_hesitation = []

    for cuts in by_ro.values():
        cuts.sort(key=lambda d: d["chunk"])
        t_star = commitment_cut([bool(d["forced_correct"]) for d in cuts])
        for i, d in enumerate(cuts):
            if d["forced_correct"]:
                agree_rate = float(np.mean(d["cont_correct"]))
            else:
                ans = d.get("final_answer")
                if not ans:
                    continue
                agree_rate = float(np.mean([a == ans for a in d["cont_answers"]]))
            y_keep.append(int(agree_rate >= args.keep_threshold))
            sig_tstar.append(int(t_star is not None and i >= t_star))
            sig_written.append(int(d["written"]))
            sig_hesitation.append(int(d["after_hesitation"]))

    y = np.array(y_keep, dtype=np.int64)
    summary = {
        "n_cuts": int(len(y)),
        "keep_rate": float(y.mean()) if len(y) else float("nan"),
        "auroc_commitment": auroc(np.array(sig_tstar), y),
        "auroc_written_answer": auroc(np.array(sig_written), y),
        "auroc_hesitation_cue": auroc(np.array(sig_hesitation), y),
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Counterfactual continuation test for cut-level commitment signals.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("sample")
    p_s.add_argument("--domain", choices=["math", "memory"], required=True)
    p_s.add_argument("--model", required=True)
    p_s.add_argument("--rollouts", type=Path, required=True)
    p_s.add_argument("--labels", type=Path, required=True)
    p_s.add_argument("--out", type=Path, required=True)
    p_s.add_argument("--thinking", type=int, default=1)
    p_s.add_argument("--n-continuations", type=int, default=8)
    p_s.add_argument("--temperature", type=float, default=0.6)
    p_s.add_argument("--top-p", type=float, default=0.95)
    p_s.add_argument("--max-tokens", type=int, default=4096)
    p_s.add_argument("--max-model-len", type=int, default=16384)
    p_s.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p_s.add_argument("--limit", type=int, default=0)
    p_s.add_argument("--seed", type=int, default=0)

    p_sc = sub.add_parser("score")
    p_sc.add_argument("--continuations", type=Path, required=True)
    p_sc.add_argument("--keep-threshold", type=float, default=7.0 / 8.0)
    p_sc.add_argument("--out", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "sample":
        args.thinking = bool(args.thinking)
        cmd_sample(args)
    else:
        cmd_score(args)


if __name__ == "__main__":
    main()
