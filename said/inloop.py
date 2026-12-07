"""In-loop probe hook for reading soft tails during FSDP log-prob forward passes.

Configured through environment variables:
  SAID_ENABLE=1            enable the in-loop tail carrier
  SAID_PROBE=/path/p.pt    frozen probe file (.pt or .npz); required when SAID_MODE=tail
  SAID_TOKENIZER=/path     tokenizer path for vocabulary lookup
  SAID_LAYER               optional hidden_states index check (hook = layer - 1)
  SAID_CALIB_A / B         optional Platt calibration overrides
  SAID_P0=0.75             ramp threshold p_0
  SAID_MODE=tail|length    probe soft tail or length-penalty control
  SAID_THINK_ONLY=0|1      restrict single-turn reads to tokens before </think>
  SAID_MULTITURN=0|1       multi-turn tool-call episode aggregation
  SAID_TOOL_ONLY=1         multi-turn: charge tool-call turns only
  SAID_TURN_NORM=1.0       multi-turn: denominator dividing summed turn tails
"""

from __future__ import annotations

import os
import re

import numpy as np
import torch

from .cuts import (
    DEFAULT_P0,
    build_para_lut,
    extract_turns,
    is_tool_turn,
    soft_tail,
    special_token_ids,
    turn_cuts,
    turn_soft_tail,
)
from .probe import ProbeSpec


class InLoopProbe:
    """Captures one decoder layer's residual stream and reduces each packed sequence to T_i."""

    def __init__(
        self,
        probe: ProbeSpec | None,
        tokenizer,
        p0: float = DEFAULT_P0,
        mode: str = "tail",
        think_only: bool = False,
        multiturn: bool = False,
        tool_only: bool = True,
        turn_norm: float = 1.0,
    ):
        if mode not in ("tail", "length"):
            raise ValueError(f"Unsupported SAID_MODE: {mode}")
        if mode == "tail" and probe is None:
            raise ValueError("SAID_PROBE is required when SAID_MODE=tail")
        self.probe = probe
        self.layer = probe.layer if probe is not None else -1
        self.hook_layer = probe.layer - 1 if probe is not None else -1
        self.p0 = float(p0)
        self.mode = mode
        self.think_only = bool(think_only)
        self.multiturn = bool(multiturn)
        self.tool_only = bool(tool_only)
        self.turn_norm = float(turn_norm)
        self.lut = build_para_lut(tokenizer)
        self.special_ids = special_token_ids(tokenizer)
        self.end_think_id = self.special_ids["end_think"]
        self._captured = None
        self._hooked = False
        self._hook_name = None

    def register(self, module) -> None:
        """Attach a forward hook on decoder layer (layer - 1) when reading hidden states."""
        if self._hooked or self.mode == "length" or self.probe is None:
            return
        pat = re.compile(rf"(^|\.)layers\.{self.hook_layer}($|\.)")
        target, target_name = None, None
        for name, mod in module.named_modules():
            if pat.search(name) and "DecoderLayer" in type(mod).__name__:
                target, target_name = mod, name
                break
        if target is None:
            cands = [(name, mod) for name, mod in module.named_modules() if pat.search(name)]
            if not cands:
                raise RuntimeError(f"Could not locate decoder layer {self.hook_layer}")
            target_name, target = min(cands, key=lambda x: x[0].count("."))

        def hook(_mod, _inp, out):
            tensor = out[0] if isinstance(out, tuple) else out
            self._captured = tensor.detach()

        self._handle = target.register_forward_hook(hook)
        self._hooked = True
        self._hook_name = target_name

    def take(self):
        cap, self._captured = self._captured, None
        return cap

    def _multiturn_tail(self, seq_ids: list[int], seq_resid: np.ndarray | None) -> float:
        spans = extract_turns(seq_ids, self.special_ids)
        if self.tool_only:
            spans = [t for t in spans if is_tool_turn(seq_ids, t[2], self.special_ids)]
        if not spans:
            return float("nan") if self.tool_only else 0.0
        n_lut = len(self.lut)
        is_para = lambda tid: bool(self.lut[tid]) if 0 <= tid < n_lut else False
        per_turn = [turn_cuts(seq_ids, c0, r0, r1, is_para) for c0, r0, r1 in spans]
        flat = [pos for reads in per_turn for pos in reads]
        if self.mode == "length":
            probs = np.ones(len(flat), dtype=np.float64)
        else:
            assert seq_resid is not None and self.probe is not None
            probs = self.probe.score(seq_resid[flat])
        tails = []
        offset = 0
        for reads in per_turn:
            tails.append(turn_soft_tail(reads, probs[offset : offset + len(reads)], self.p0))
            offset += len(reads)
        return float(np.sum(tails)) / self.turn_norm

    def tail_tokens_packed(
        self,
        resid_packed: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        resp_lens: torch.Tensor,
        ids_packed: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce packed residuals [total_nnz, H] to [total_nnz] with T_i placed on each sequence's last token."""
        if resid_packed is not None and resid_packed.dim() == 3:
            resid_packed = resid_packed[0]
        total_nnz = int(cu_seqlens[-1])
        device = resid_packed.device if resid_packed is not None else ids_packed.device
        out = torch.zeros(total_nnz, dtype=torch.float32, device=device)
        resid_np = resid_packed.detach().float().cpu().numpy() if resid_packed is not None else None
        ids = ids_packed.detach().cpu().tolist()
        cu = [int(x) for x in cu_seqlens.tolist()]
        rl = [int(x) for x in resp_lens.tolist()]

        for i in range(len(rl)):
            start, end, rlen = cu[i], cu[i + 1], rl[i]
            if rlen <= 0:
                continue
            if self.multiturn:
                seq_resid = resid_np[start:end] if resid_np is not None else None
                val = self._multiturn_tail(ids[start:end], seq_resid)
                out[end - 1] = float(val)
                continue

            resp0 = end - rlen
            span_end = end
            if self.think_only:
                close_pos = next((t for t in range(resp0, end) if ids[t] == self.end_think_id), None)
                if close_pos is None:
                    continue
                span_end = close_pos
            if self.mode == "length":
                val = float(span_end - resp0)
            else:
                assert resid_np is not None and self.probe is not None
                val = soft_tail(
                    resid_np[resp0:span_end],
                    ids[resp0:span_end],
                    self.probe,
                    self.lut,
                    p0=self.p0,
                )["tail"]
            out[end - 1] = float(val)
        return out


def build_from_env() -> InLoopProbe | None:
    """Instantiate an InLoopProbe from environment variables, or return None when disabled."""
    if os.environ.get("SAID_ENABLE", "0") != "1":
        return None
    from transformers import AutoTokenizer

    mode = os.environ.get("SAID_MODE", "tail")
    tokenizer = AutoTokenizer.from_pretrained(os.environ["SAID_TOKENIZER"])
    probe = None
    if mode == "tail":
        calib = None
        if "SAID_CALIB_A" in os.environ or "SAID_CALIB_B" in os.environ:
            calib = (
                float(os.environ.get("SAID_CALIB_A", "1.0")),
                float(os.environ.get("SAID_CALIB_B", "0.0")),
            )
        probe = ProbeSpec.load(os.environ["SAID_PROBE"], calib=calib)
        if "SAID_LAYER" in os.environ:
            expected_layer = int(os.environ["SAID_LAYER"])
            if probe.layer != expected_layer:
                raise ValueError(f"Probe layer {probe.layer} does not match SAID_LAYER={expected_layer}")
    return InLoopProbe(
        probe=probe,
        tokenizer=tokenizer,
        p0=float(os.environ.get("SAID_P0", str(DEFAULT_P0))),
        mode=mode,
        think_only=os.environ.get("SAID_THINK_ONLY", "0") == "1",
        multiturn=os.environ.get("SAID_MULTITURN", "0") == "1",
        tool_only=os.environ.get("SAID_TOOL_ONLY", "1") == "1",
        turn_norm=float(os.environ.get("SAID_TURN_NORM", "1.0")),
    )
