"""Run or summarize tau2-bench telecom evaluations (pass@k, pass^k, and tokens per assistant turn)."""

from __future__ import annotations

import argparse
import collections
import json
import math
import subprocess
from pathlib import Path

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        return float("nan")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_pow_k(n: int, c: int, k: int) -> float:
    if n < k:
        return float("nan")
    return math.comb(c, k) / math.comb(n, k)


def summarize_results(result_files: list[Path]) -> dict:
    by_task: dict[str, list[int]] = collections.defaultdict(list)
    toks_per_turn: list[float] = []

    for path in result_files:
        data = json.loads(path.read_text())
        for sim in data.get("simulations", []):
            task_id = str(sim["task_id"])
            reward = float((sim.get("reward_info") or {}).get("reward", 0.0))
            by_task[task_id].append(int(reward >= 0.999))

            term = str(sim.get("termination_reason", ""))
            if "error" not in term.lower():
                for msg in sim.get("messages", []):
                    if msg.get("role") == "assistant":
                        usage = msg.get("usage") or {}
                        comp = usage.get("completion_tokens")
                        if comp is not None:
                            toks_per_turn.append(float(comp))

    n_trials = min(len(v) for v in by_task.values()) if by_task else 0
    ks = [k for k in (1, 2, 4, 8, 16) if k <= n_trials]
    return {
        "n_tasks": len(by_task),
        "min_trials_per_task": n_trials,
        "pass_at_k": {str(k): float(np.mean([pass_at_k(len(v), sum(v), k) for v in by_task.values()])) for k in ks},
        "pass_pow_k": {str(k): float(np.mean([pass_pow_k(len(v), sum(v), k) for v in by_task.values()])) for k in ks},
        "mean_tokens_per_turn": float(np.mean(toks_per_turn)) if toks_per_turn else float("nan"),
        "n_assistant_turns": len(toks_per_turn),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run or summarize tau2-bench telecom evaluations.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Invoke the official tau2 CLI against served agent and user vLLM endpoints")
    p_run.add_argument("--agent-llm", required=True, help="e.g. hosted_vllm/agent")
    p_run.add_argument("--agent-api-base", required=True, help="e.g. http://127.0.0.1:8200/v1")
    p_run.add_argument("--user-llm", default="hosted_vllm/qwen3-4b-user")
    p_run.add_argument("--user-api-base", default="http://127.0.0.1:8201/v1")
    p_run.add_argument("--num-trials", type=int, default=16)
    p_run.add_argument("--max-concurrency", type=int, default=16)
    p_run.add_argument("--seed", type=int, default=300)
    p_run.add_argument("--save-to", type=Path, required=True)

    p_sum = sub.add_parser("summarize", help="Compute pass@k, pass^k, and tokens per turn from tau2 result JSONs")
    p_sum.add_argument("--inputs", type=Path, nargs="+", required=True)
    p_sum.add_argument("--out", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "run":
        agent_args = json.dumps({"api_base": args.agent_api_base, "api_key": "dummy", "temperature": 1.0, "top_p": 0.95})
        user_args = json.dumps(
            {
                "api_base": args.user_api_base,
                "api_key": "dummy",
                "temperature": 0.7,
                "top_p": 0.8,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20},
            }
        )
        cmd = [
            "tau2",
            "run",
            "--domain",
            "telecom",
            "--task-split-name",
            "base",
            "--agent-llm",
            args.agent_llm,
            "--agent-llm-args",
            agent_args,
            "--user-llm",
            args.user_llm,
            "--user-llm-args",
            user_args,
            "--num-trials",
            str(args.num_trials),
            "--max-concurrency",
            str(args.max_concurrency),
            "--seed",
            str(args.seed),
            "--save-to",
            str(args.save_to),
        ]
        subprocess.run(cmd, check=True)
    else:
        summary = summarize_results(args.inputs)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
