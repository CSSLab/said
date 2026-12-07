"""Rule-based math reward supporting both thinking (</think>) and non-thinking (\\boxed{}) outputs."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hendrycks_math_grader import boxed_reward_fn


def grade_boxed(solution_str: str, ground_truth: str) -> dict[str, float]:
    """Grade a final answer string containing \\boxed{...} against ground_truth."""
    try:
        info, score = boxed_reward_fn(solution_str, str(ground_truth), fast=False)
        present = 1.0 if info.get("formatted", False) else 0.0
        correct = 1.0 if score > 0.0 else 0.0
    except Exception:
        present, correct = 0.0, 0.0
    return {"score": correct, "acc": correct, "answer_present": present}


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """verl custom reward entry point. Set MATH_THINKING=1 for models that emit </think>."""
    thinking = os.environ.get("MATH_THINKING", "1") == "1"
    if thinking:
        idx = solution_str.find("</think>")
        if idx < 0:
            return {"score": 0.0, "acc": 0.0, "answer_present": 0.0, "think_closed": 0.0}
        out = grade_boxed(solution_str[idx + len("</think>") :], str(ground_truth))
        out["think_closed"] = 1.0
        return out
    return grade_boxed(solution_str, str(ground_truth))
