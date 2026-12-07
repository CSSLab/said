"""Cut placement, commitment labeling, and soft-tail reduction."""

from __future__ import annotations

import re
from typing import Callable, Sequence

import numpy as np

DEFAULT_P0 = 0.75
SINGLE_TURN_GAP = 96
SINGLE_TURN_STRIDE = 64
STRIDE_MEAN_K = 16
MULTITURN_STRIDE = 32
MULTITURN_MAX_CUTS = 16


def ramp(probs: np.ndarray, p0: float = DEFAULT_P0) -> np.ndarray:
    """Linear ramp from 0 at p0 to 1 at 1."""
    return np.clip((np.asarray(probs, dtype=np.float64) - p0) / (1.0 - p0), 0.0, 1.0)


def commitment_cut(agreements: Sequence[bool]) -> int | None:
    """Return the earliest cut index from which every forced answer agrees with the final answer."""
    if not agreements or not agreements[-1]:
        return None
    t_star = len(agreements) - 1
    while t_star > 0 and agreements[t_star - 1]:
        t_star -= 1
    return t_star


def build_para_lut(tokenizer) -> np.ndarray:
    """Boolean vocabulary lookup table marking tokens whose text contains a blank line."""
    vocab_size = max(len(tokenizer), max(tokenizer.get_vocab().values()) + 1)
    lut = np.zeros(vocab_size, dtype=bool)
    for tid in range(vocab_size):
        text = tokenizer.decode([tid])
        if "\n\n" in text:
            lut[tid] = True
    return lut


def text_cut_offsets(text: str, max_cuts: int = 24, min_chars: int = 120) -> list[int]:
    """Return character end offsets of paragraph breaks inside reasoning text."""
    ends: list[int] = []
    pos = 0
    for para in (p for p in re.split(r"\n\s*\n", text) if p.strip()):
        pos = text.index(para, pos) + len(para)
        if pos >= min_chars:
            ends.append(pos)
    if max_cuts and len(ends) > max_cuts:
        indices = [round(i * (len(ends) - 1) / (max_cuts - 1)) for i in range(max_cuts)]
        ends = [ends[i] for i in sorted(set(indices))]
    return ends


def union_reads(
    resp_ids: Sequence[int],
    resp_len: int,
    para_lut: np.ndarray,
    gap: int = SINGLE_TURN_GAP,
    stride: int = SINGLE_TURN_STRIDE,
) -> tuple[list[int], list[str]]:
    """Return single-turn read positions and kinds ('p' paragraph end, 's' stride fallback)."""
    n_lut = len(para_lut)
    ends = [t for t, tid in enumerate(resp_ids[:resp_len]) if 0 <= int(tid) < n_lut and para_lut[int(tid)]]
    reads = [(p, "p") for p in ends]
    bounds = [-1] + ends + [resp_len - 1]
    for left, right in zip(bounds[:-1], bounds[1:]):
        if right - left > gap:
            pos = left + stride
            while pos < right:
                reads.append((pos, "s"))
                pos += stride
    reads.sort()
    return [p for p, _ in reads], [k for _, k in reads]


def gather_read_features(
    residuals: np.ndarray,
    positions: Sequence[int],
    kinds: Sequence[str],
    last_k: int = STRIDE_MEAN_K,
) -> np.ndarray:
    """Gather residual vectors at read positions (single token for 'p', trailing mean for 's')."""
    out = np.empty((len(positions),) + residuals.shape[1:], dtype=np.float64)
    for idx, (pos, kind) in enumerate(zip(positions, kinds)):
        if kind == "p":
            out[idx] = residuals[pos]
        else:
            out[idx] = residuals[max(0, pos - last_k + 1) : pos + 1].mean(axis=0)
    return out


def soft_tail(
    residuals: np.ndarray,
    resp_ids: Sequence[int],
    probe,
    para_lut: np.ndarray,
    p0: float = DEFAULT_P0,
) -> dict:
    """Compute single-turn soft tail in reasoning tokens from residual states."""
    resp_len = residuals.shape[0]
    positions, kinds = union_reads(resp_ids, resp_len, para_lut)
    if not positions:
        return {"tail": 0.0, "positions": [], "scores": np.zeros(0, dtype=np.float64)}
    feats = gather_read_features(residuals, positions, kinds)
    scores = probe.score(feats)
    segments = np.diff(np.array(positions + [resp_len], dtype=np.float64))
    tail = float((ramp(scores, p0) * segments).sum())
    return {"tail": tail, "positions": positions, "scores": scores}


def special_token_ids(tokenizer) -> dict[str, object]:
    """Lookup special token IDs used to segment multi-turn thinking and tool calls."""
    return {
        "think": tokenizer.convert_tokens_to_ids("<think>"),
        "end_think": tokenizer.convert_tokens_to_ids("</think>"),
        "nl": tokenizer.encode("\n", add_special_tokens=False),
        "tool_call": tokenizer.convert_tokens_to_ids("<tool_call>"),
        "im_end": tokenizer.convert_tokens_to_ids("<|im_end|>"),
    }


def is_tool_turn(token_ids: Sequence[int], end_think_pos: int, special_ids: dict[str, object]) -> bool:
    """Return True if the turn following end_think_pos emits a tool call before <|im_end|>."""
    im_end = special_ids["im_end"]
    tool_call = special_ids["tool_call"]
    pos, total = end_think_pos, len(token_ids)
    while pos < total and token_ids[pos] != im_end:
        if token_ids[pos] == tool_call:
            return True
        pos += 1
    return False


def extract_turns(
    token_ids: Sequence[int],
    special_ids: dict[str, object],
    start: int = 0,
) -> list[tuple[int, int, int]]:
    """Return closed assistant thinking spans (cut0, r0, r1) inside token_ids[start:]."""
    think_id = special_ids["think"]
    end_think_id = special_ids["end_think"]
    nl_ids = special_ids["nl"]
    nl_id = nl_ids[0] if len(nl_ids) == 1 else None
    spans: list[tuple[int, int, int]] = []
    pos, total = start, len(token_ids)
    while pos < total:
        if token_ids[pos] != think_id:
            pos += 1
            continue
        cut0 = pos + 1 if (pos + 1 < total and token_ids[pos + 1] == nl_id) else pos
        end = cut0 + 1
        while end < total and token_ids[end] != end_think_id and token_ids[end] != think_id:
            end += 1
        if end < total and token_ids[end] == end_think_id:
            spans.append((cut0, cut0 + 1, end))
        pos = end
    return spans


def turn_cuts(
    token_ids: Sequence[int],
    cut0: int,
    r0: int,
    r1: int,
    is_para: Callable[[int], bool],
    stride: int = MULTITURN_STRIDE,
    max_cuts: int = MULTITURN_MAX_CUTS,
) -> list[int]:
    """Return sorted cut indices for one multi-turn thinking block."""
    if r1 <= r0:
        return [cut0]
    reads, last = [cut0], cut0
    for pos in range(r0, r1):
        if is_para(int(token_ids[pos])) or pos - last >= stride:
            reads.append(pos)
            last = pos
    if reads[-1] != r1 - 1:
        reads.append(r1 - 1)
    reads = sorted(set(reads))
    if len(reads) > max_cuts:
        interior = reads[1:-1]
        keep = [interior[round(k * (len(interior) - 1) / (max_cuts - 3))] for k in range(max_cuts - 2)]
        reads = sorted({reads[0], *keep, reads[-1]})
    return reads


def turn_soft_tail(reads: Sequence[int], probs: np.ndarray, p0: float = DEFAULT_P0) -> float:
    """Compute soft tail for one turn given cut positions and probabilities at reads[:-1]."""
    if len(reads) < 2:
        return 0.0
    segments = np.diff(np.asarray(reads, dtype=np.float64))
    return float((ramp(probs[: len(segments)], p0) * segments).sum())
