"""SAID group-relative advantage computation."""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

import numpy as np
import torch


def compute_said_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    said_tail: Optional[torch.Tensor] = None,
    beta: float = 0.25,
    t_ref: float = 100.0,
    norm_adv_by_std_in_grpo: bool = True,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GRPO advantage with a post-commitment soft-tail term on correct rollouts."""
    scores = token_level_rewards.sum(dim=-1)
    tail = (
        said_tail.to(scores.device).float().view(-1)
        if (said_tail is not None and beta > 0.0)
        else torch.zeros_like(scores)
    )

    id2rows: dict[object, list[int]] = defaultdict(list)
    with torch.no_grad():
        for i in range(scores.shape[0]):
            id2rows[index[i]].append(i)
        adv = torch.zeros_like(scores)
        for rows in id2rows.values():
            vs = torch.stack([scores[i] for i in rows])
            v_mean = vs.mean() if len(rows) > 1 else torch.tensor(0.0, device=scores.device)
            v_std = torch.std(vs) if len(rows) > 1 else torch.tensor(1.0, device=scores.device)
            correct = [i for i in rows if float(scores[i]) >= 1.0 and bool(torch.isfinite(tail[i]))]
            t_bar = torch.stack([tail[i] for i in correct]).mean() if len(correct) >= 2 else None
            for i in rows:
                a = scores[i] - v_mean
                if norm_adv_by_std_in_grpo:
                    a = a / (v_std + epsilon)
                if beta > 0.0 and t_bar is not None and float(scores[i]) >= 1.0 and bool(torch.isfinite(tail[i])):
                    a = a + beta * torch.clamp((t_bar - tail[i]) / t_ref, -1.0, 1.0)
                adv[i] = a
        adv = adv.unsqueeze(-1) * response_mask
    return adv, adv
