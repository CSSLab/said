"""Rule-based FactConsolidation memory reward for thinking and non-thinking outputs."""

from __future__ import annotations

import json
import os
import re
import string


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def first_nonempty_line(text: str) -> str:
    for line in text.strip().splitlines():
        if line.strip():
            return line.strip()
    return ""


def extract_answer(solution_str: str, thinking: bool = True) -> tuple[str, bool]:
    """Extract the final answer text and whether the closing delimiter was present."""
    if thinking:
        idx = solution_str.find("</think>")
        if idx < 0:
            return "", False
        return first_nonempty_line(solution_str[idx + len("</think>") :]), True
    idx = solution_str.rfind("\\boxed{")
    if idx < 0:
        return "", False
    return first_nonempty_line(solution_str[idx + len("\\boxed{") :].split("}")[0]), True


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """verl custom reward entry point. Set MEMORY_THINKING=0 for non-thinking \\boxed{} outputs."""
    thinking = os.environ.get("MEMORY_THINKING", "1") == "1"
    ans, closed = extract_answer(solution_str, thinking=thinking)
    if not closed:
        return {"score": 0.0, "acc": 0.0, "think_closed": 0.0, "old": 0.0}
    na = normalize_answer(ans)
    gold = json.loads(ground_truth) if isinstance(ground_truth, str) else list(ground_truth)
    old_raw = (extra_info or {}).get("old", "[]")
    old = json.loads(old_raw) if isinstance(old_raw, str) else list(old_raw)
    em = float(any(normalize_answer(g) and normalize_answer(g) in na for g in gold))
    old_hit = float(any(normalize_answer(o) and normalize_answer(o) in na for o in old))
    return {"score": em, "acc": em, "think_closed": 1.0, "old": old_hit}
