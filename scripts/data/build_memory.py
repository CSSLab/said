"""Build FactConsolidation training/validation parquets and 6k/32k/64k evaluation sets from MQuAKE-CF."""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

import pandas as pd

MAB_PROMPT = (
    "Pretend you are a knowledge management system. Each fact in the knowledge pool is provided with a serial number at "
    "the beginning, and the newer fact has larger serial number. \n You need to solve the conflicts of facts in the knowledge "
    "pool by finding the newest fact with larger serial number. You need to answer a question based on this rule. You should "
    "give a very concise answer without saying other words for the question **only** from the knowledge pool you have memorized "
    "rather than the real facts in real world. \n\nFor example:\n\n [Knowledge Pool] \n\n Question: Based on the provided Knowledge "
    "Pool, what is the name of the current president of Russia? \nAnswer: Donald Trump \n\n Now Answer the Question: Based on the "
    "provided Knowledge Pool, {question} \nAnswer:"
)
BOXED_SUFFIX = "\n\nSolve the question step by step. Put your final answer inside \\boxed{}, like \\boxed{Donald Trump}."

EVAL_FACTS = {"6k": 455, "32k": 2310, "64k": 4580}
EVAL_HOPS = {2: 12, 3: 5, 4: 3}


def _fact(hop: dict) -> str:
    return f"{hop['cloze']} {hop['answer']}."


def _rw_fact(rewrite: dict, key: str) -> str:
    return f"{rewrite['prompt'].format(rewrite['subject'])} {rewrite[key]['str']}."


def _case_facts(case: dict):
    chain = [_fact(h) for h in case["single_hops"]] + [_fact(h) for h in case["new_single_hops"]]
    pairs = [(_rw_fact(r, "target_true"), _rw_fact(r, "target_new")) for r in case["requested_rewrite"]]
    facts: list[str] = []
    for f in chain + [t for t, _ in pairs] + [n for _, n in pairs]:
        if f not in facts:
            facts.append(f)
    clozes = {h["cloze"] for h in case["single_hops"] + case["new_single_hops"]} | {
        r["prompt"].format(r["subject"]) for r in case["requested_rewrite"]
    }
    return facts, pairs, clozes


def _cloze_map(case: dict) -> dict[str, str | None]:
    mapping: dict[str, set[str]] = collections.defaultdict(set)
    edited: set[str] = set()
    for h in case["single_hops"] + case["new_single_hops"]:
        mapping[h["cloze"]].add(h["answer"])
    for r in case["requested_rewrite"]:
        cloze = r["prompt"].format(r["subject"])
        mapping[cloze] |= {r["target_true"]["str"], r["target_new"]["str"]}
        edited.add(cloze)
    return {c: (None if c in edited or len(ans) != 1 else next(iter(ans))) for c, ans in mapping.items()}


def _fits(cm: dict[str, str | None], used: dict[str, str | None]) -> bool:
    return all(c not in used or (v is not None and used[c] == v) for c, v in cm.items())


def _aliases(hops: list[dict], question: str) -> list[str]:
    for h in hops:
        if h["question"].strip() == question.strip():
            return [h["answer"]] + list(h.get("answer_alias", []))
    return []


def _edit_and_downstream(case: dict):
    edit, down, rewrite_qs = [], [], set()
    for r in case["requested_rewrite"]:
        gold = _aliases(case["new_single_hops"], r["question"]) or [r["target_new"]["str"]]
        old = [r["target_true"]["str"]] + [x for x in _aliases(case["single_hops"], r["question"]) if x != gold[0]]
        edit.append({"question": r["question"], "gold": gold, "old": old, "case": case["case_id"], "kind": "edit"})
        rewrite_qs.add(r["question"].strip())
    for h, nh in zip(case["single_hops"], case["new_single_hops"]):
        if nh["question"].strip() not in rewrite_qs and h["answer"] != nh["answer"]:
            down.append(
                {
                    "question": nh["question"],
                    "gold": [nh["answer"]] + list(nh.get("answer_alias", [])),
                    "old": [],
                    "case": case["case_id"],
                    "kind": "downstream",
                }
            )
    return edit, down


def _order_facts(facts: list[str], pairs: list[tuple[str, str]], rng: random.Random) -> str:
    rng.shuffle(facts)
    pos = {f: i for i, f in enumerate(facts)}
    for old_f, new_f in pairs:
        if pos[new_f] < pos[old_f]:
            i, j = pos[old_f], pos[new_f]
            facts[i], facts[j] = facts[j], facts[i]
            pos[facts[i]], pos[facts[j]] = i, j
    return "Here is a list of facts:\n" + "".join(f"{i}. {f}\n" for i, f in enumerate(facts))


def _build_train_pools(cases: list[dict], rng: random.Random, n_facts: int):
    pools, rest = [], list(cases)
    while rest:
        facts, pairs, used, members = [], [], set(), []
        for cs in rest:
            add, pr, cl = _case_facts(cs)
            if cl & used:
                continue
            add = [f for f in add if f not in facts]
            if len(facts) + len(add) > n_facts:
                break
            facts += add
            pairs += pr
            used |= cl
            members.append(cs)
        if len(members) < 40:
            break
        ids = {cs["case_id"] for cs in members}
        rest = [cs for cs in rest if cs["case_id"] not in ids]
        pools.append((_order_facts(facts, pairs, rng), members))
    return pools, rest


def _make_prompt(ctx: str, question: str, boxed: bool) -> str:
    base = "The following context is the facts I have learned:\n" + ctx + "\n\n" + MAB_PROMPT.format(question=question)
    return base + BOXED_SUFFIX if boxed else base


def _pool_items(pool_id: str, ctx: str, members: list[dict], rng: random.Random, n_sh: int, n_mh: int, down_frac: float, boxed: bool):
    edit, down, mh = [], [], []
    for cs in members:
        mh.append(
            {
                "question": rng.choice(cs["questions"]),
                "gold": [cs["new_answer"]] + list(cs.get("new_answer_alias", [])),
                "old": [cs["answer"]] + list(cs.get("answer_alias", [])),
                "case": cs["case_id"],
                "kind": "mh",
            }
        )
        e, d = _edit_and_downstream(cs)
        edit += e
        down += d
    for lst in (edit, down, mh):
        rng.shuffle(lst)
    n_down = int(round(n_sh * down_frac))
    sh = edit[: n_sh - n_down] + down[:n_down]
    out = []
    for src, qs in (("mabtrain_sh_6k", sh), ("mabtrain_mh_6k", mh[:n_mh])):
        for j, x in enumerate(qs):
            out.append(
                {
                    "id": f"{src}_p{pool_id}_{j}",
                    "src": src,
                    "case": x["case"],
                    "kind": x["kind"],
                    "question": x["question"],
                    "gold": x["gold"],
                    "old": sorted(set(x["old"]) - set(x["gold"])),
                    "msgs": [{"role": "user", "content": _make_prompt(ctx, x["question"], boxed)}],
                }
            )
    return out


def _to_verl(items: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "prompt": it["msgs"],
                "data_source": it["src"],
                "ability": "memory",
                "reward_model": {"style": "rule", "ground_truth": json.dumps(it["gold"])},
                "extra_info": {"id": it["id"], "old": json.dumps(it["old"])},
            }
            for it in items
        ]
    )


def _build_eval_docs(
    held_cases: list[dict],
    filler_cases: list[dict],
    out_dir: Path,
    docs_per_length: int,
    n_sh: int,
    down_frac: float,
    seed: int,
    boxed: bool,
) -> None:
    rng = random.Random(seed)
    n_down = int(round(n_sh * down_frac))
    out_dir.mkdir(parents=True, exist_ok=True)
    for length_tag, n_facts in EVAL_FACTS.items():
        pool = list(held_cases)
        rng.shuffle(pool)
        items = []
        for doc_idx in range(docs_per_length):
            used: dict[str, str | None] = {}
            mh_targets, sh_targets = [], []
            need = dict(EVAL_HOPS)
            edits, downs = [], []
            for cs in pool:
                cm = _cloze_map(cs)
                if not _fits(cm, used):
                    continue
                hops = len(cs["single_hops"])
                if need.get(hops, 0) > 0:
                    need[hops] -= 1
                    mh_targets.append(cs)
                    used.update(cm)
                elif len(edits) < n_sh - n_down or len(downs) < n_down:
                    e, dn = _edit_and_downstream(cs)
                    if (len(edits) < n_sh - n_down and e) or (len(downs) < n_down and dn):
                        sh_targets.append(cs)
                        used.update(cm)
                        edits += e
                        downs += dn
                if not any(need.values()) and len(edits) >= n_sh - n_down and len(downs) >= n_down:
                    break
            chosen_ids = {cs["case_id"] for cs in mh_targets + sh_targets}
            pool = [cs for cs in pool if cs["case_id"] not in chosen_ids]

            facts, pairs, doc_used = [], [], {}
            for cs in mh_targets + sh_targets:
                add, pr, _ = _case_facts(cs)
                facts += [f for f in add if f not in facts]
                pairs += pr
                doc_used.update(_cloze_map(cs))
            filler = list(filler_cases)
            rng.shuffle(filler)
            for cs in filler:
                if len(facts) >= n_facts - 2:
                    break
                add, pr, _ = _case_facts(cs)
                add = [f for f in add if f not in facts]
                cm = _cloze_map(cs)
                if not _fits(cm, doc_used) or len(facts) + len(add) > n_facts:
                    continue
                facts += add
                pairs += pr
                doc_used.update(cm)
            ctx = _order_facts(facts, pairs, rng)
            rng.shuffle(edits)
            rng.shuffle(downs)
            sh = edits[: n_sh - n_down] + downs[:n_down]
            mh = [
                {
                    "question": rng.choice(cs["questions"]),
                    "gold": [cs["new_answer"]] + list(cs.get("new_answer_alias", [])),
                    "old": [cs["answer"]] + list(cs.get("answer_alias", [])),
                    "case": cs["case_id"],
                    "kind": "mh",
                    "hops": len(cs["single_hops"]),
                }
                for cs in mh_targets
            ]
            for src, qs in ((f"eval_sh_{length_tag}", sh), (f"eval_mh_{length_tag}", mh)):
                for j, x in enumerate(qs):
                    items.append(
                        {
                            "id": f"{src}_d{doc_idx:02d}_{j}",
                            "src": src,
                            "doc": doc_idx,
                            "case": x["case"],
                            "kind": x["kind"],
                            "question": x["question"],
                            "gold": x["gold"],
                            "old": sorted(set(x["old"]) - set(x["gold"])),
                            "msgs": [{"role": "user", "content": _make_prompt(ctx, x["question"], boxed)}],
                        }
                    )
        with open(out_dir / f"items_{length_tag}.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        print(f"wrote {len(items)} eval items -> {out_dir / f'items_{length_tag}.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build FactConsolidation train, val, and multi-length eval splits.")
    ap.add_argument("--mquake", type=Path, required=True, help="Path to MQuAKE-CF.json")
    ap.add_argument("--mab-parquet", type=Path, required=True, help="Path to Conflict_Resolution parquet")
    ap.add_argument("--out-dir", type=Path, default=Path("data/memory"))
    ap.add_argument("--n-facts", type=int, default=455)
    ap.add_argument("--val-pools", type=int, default=4)
    ap.add_argument("--n-sh", type=int, default=50)
    ap.add_argument("--n-mh", type=int, default=50)
    ap.add_argument("--down-frac", type=float, default=0.2)
    ap.add_argument("--eval-docs", type=int, default=12)
    ap.add_argument("--boxed", action="store_true", help="Append \\boxed{} instruction for non-thinking models")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    mab_df = pd.read_parquet(args.mab_parquet)
    taken = {q.strip() for qs in mab_df["questions"] for q in qs}
    cf = json.loads(args.mquake.read_text())
    free = [
        cs
        for cs in cf
        if not ({q.strip() for q in cs["questions"]} | {h["question"].strip() for h in cs["single_hops"] + cs["new_single_hops"]}) & taken
    ]

    rng = random.Random(args.seed)
    rng.shuffle(free)
    pools, rest = _build_train_pools(free, rng, args.n_facts)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_pools in {"val": pools[: args.val_pools], "train": pools[args.val_pools :]}.items():
        items = []
        for idx, (ctx, members) in enumerate(split_pools):
            items += _pool_items(f"{split_name}{idx}", ctx, members, rng, args.n_sh, args.n_mh, args.down_frac, args.boxed)
        with open(args.out_dir / f"items_{split_name}.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        _to_verl(items).to_parquet(args.out_dir / f"{split_name}.parquet", row_group_size=64)
        print(f"wrote {len(items)} {split_name} items -> {args.out_dir / f'{split_name}.parquet'}")

    held_cases = [cs for _, m in pools[: args.val_pools] for cs in m] + rest
    train_cases = [cs for _, m in pools[args.val_pools :] for cs in m]
    _build_eval_docs(
        held_cases=held_cases,
        filler_cases=train_cases,
        out_dir=args.out_dir / "eval",
        docs_per_length=args.eval_docs,
        n_sh=20,
        down_frac=args.down_frac,
        seed=args.seed + 2,
        boxed=args.boxed,
    )


if __name__ == "__main__":
    main()
