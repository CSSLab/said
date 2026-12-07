"""Build verl parquet splits for tau2-bench telecom training and evaluation."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

FAMILY_RE = re.compile(r"^\[([a-z_]+)\]")


def _fault_set(task_id: str) -> frozenset[str]:
    body = re.sub(r"^\[[^\]]+\]", "", task_id)
    body = re.sub(r"\[PERSONA:[^\]]+\]$", "", body)
    return frozenset(body.split("|")) if body else frozenset()


def _action_signature(task: dict) -> frozenset[tuple[str, str, str]]:
    actions = (task.get("evaluation_criteria") or {}).get("actions") or []
    return frozenset(
        (str(a.get("requestor", "")), str(a.get("name", "")), json.dumps(a.get("arguments") or {}, sort_keys=True))
        for a in actions
    )


def _make_rows(
    task_ids: list[str],
    user_llm: str,
    user_api_base: str,
    env_service_url: str,
    max_env_steps: int,
    dup: int = 1,
) -> list[dict]:
    user_llm_args = {
        "api_base": user_api_base,
        "api_key": "dummy",
        "temperature": 0.7,
        "top_p": 0.8,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20},
    }
    rows = []
    for task_id in task_ids * dup:
        rows.append(
            {
                "prompt": [{"role": "user", "content": task_id}],
                "data_source": "tau2_telecom",
                "agent_name": "tau2",
                "reward_model": {"style": "rule", "ground_truth": ""},
                "extra_info": {
                    "task_id": task_id,
                    "domain": "telecom",
                    "user_llm": user_llm,
                    "user_llm_args": json.dumps(user_llm_args),
                    "max_env_steps": max_env_steps,
                    "env_service_url": env_service_url,
                },
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Build leak-free tau2-bench telecom RL parquet splits.")
    ap.add_argument("--telecom-dir", type=Path, required=True, help="Directory with tasks_full.json and split_tasks.json")
    ap.add_argument("--out-dir", type=Path, default=Path("data/tau2"))
    ap.add_argument("--user-llm", default="hosted_vllm/qwen3-4b-user")
    ap.add_argument("--user-api-base", default="http://127.0.0.1:8201/v1")
    ap.add_argument("--env-service-url", default="http://127.0.0.1:8300")
    ap.add_argument("--max-env-steps", type=int, default=100)
    ap.add_argument("--val-dup", type=int, default=2)
    args = ap.parse_args()

    tasks = json.loads((args.telecom_dir / "tasks_full.json").read_text())
    splits = json.loads((args.telecom_dir / "split_tasks.json").read_text())
    base_ids = set(splits["base"])
    base_faults = {_fault_set(tid) for tid in base_ids}
    base_actions = {_action_signature(t) for t in tasks if t["id"] in base_ids}

    train_ids = []
    for task in tasks:
        tid = task["id"]
        if tid in base_ids:
            continue
        if _fault_set(tid) in base_faults:
            continue
        sig = _action_signature(task)
        if sig and sig in base_actions:
            continue
        train_ids.append(tid)

    eval_ids = list(splits["base"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.DataFrame(
        _make_rows(train_ids, args.user_llm, args.user_api_base, args.env_service_url, args.max_env_steps, dup=1)
    )
    val_df = pd.DataFrame(
        _make_rows(eval_ids, args.user_llm, args.user_api_base, args.env_service_url, args.max_env_steps, dup=args.val_dup)
    )
    train_df.to_parquet(args.out_dir / "train.parquet", index=False)
    val_df.to_parquet(args.out_dir / "val_base.parquet", index=False)
    print(f"wrote {len(train_df)} train + {len(val_df)} val rows -> {args.out_dir}")


if __name__ == "__main__":
    main()
