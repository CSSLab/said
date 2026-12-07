"""Inference-time probe early-exit baseline for single-turn rollouts and multi-turn OpenAI proxy serving."""

from __future__ import annotations

import argparse
import ast
import asyncio
import collections
import json
import re
import uuid
from pathlib import Path

import numpy as np
import torch

from said.cuts import MULTITURN_STRIDE, build_para_lut, special_token_ids
from said.probe import ProbeSpec

DEFAULT_TAUS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
FORCE_ANSWER_TOKENS = 12


def _load_hf_model(model_path: str):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    cfg_path = Path(model_path) / "config.json"
    is_vlm = cfg_path.exists() and "vision_config" in json.loads(cfg_path.read_text())
    cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    model = cls.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    layers = model.model.language_model.layers if is_vlm else model.model.layers
    return model, layers


def cmd_offline(args: argparse.Namespace) -> None:
    """Evaluate single-turn probe early exit over cut thresholds using rollouts and forced-answer labels."""
    from transformers import AutoTokenizer

    probe = ProbeSpec.load(args.probe)
    hook_layer = probe.layer - 1
    rows = [json.loads(line) for line in args.rollouts.open()]
    rmap = {(r["pid"], r["sample"]): r for r in rows}
    labs: dict[tuple[str, int], list[dict]] = collections.defaultdict(list)
    for line in args.labels.open():
        d = json.loads(line)
        labs[(d["pid"], d["sample"])].append(d)

    tok = AutoTokenizer.from_pretrained(args.model)
    model, layers = _load_hf_model(args.model)
    grab, pos_ref = [None], [None]

    def hook_fn(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        grab[0] = h[0, pos_ref[0], :].float().cpu().numpy()

    handle = layers[hook_layer].register_forward_hook(hook_fn)
    scored = []
    try:
        for key, cuts in sorted(labs.items()):
            row = rmap[key]
            resp = row["response"]
            if args.thinking:
                idx = resp.find("</think>")
                reasoning = resp[:idx] if idx >= 0 else resp
            else:
                idx = resp.rfind("\\boxed{")
                reasoning = resp[:idx] if idx >= 0 else resp
            p_ids = tok(row["prompt"], add_special_tokens=False).input_ids
            enc = tok(reasoning, add_special_tokens=False, return_offsets_mapping=True)
            full_ids = p_ids + enc.input_ids
            cuts_sorted = sorted(cuts, key=lambda d: d["chunk"])
            tok_positions = []
            for d in cuts_sorted:
                lo = 0
                for ti, (s_off, _e_off) in enumerate(enc.offset_mapping):
                    if s_off < d["prefix_end"]:
                        lo = ti
                    else:
                        break
                tok_positions.append(len(p_ids) + lo)
            pos_ref[0] = tok_positions
            with torch.inference_mode():
                model(input_ids=torch.tensor([full_ids], device="cuda"), use_cache=False, logits_to_keep=1)
            probs = probe.score(grab[0])
            for d, p_idx, pv in zip(cuts_sorted, tok_positions, probs):
                scored.append(
                    {
                        "pid": d["pid"],
                        "sample": d["sample"],
                        "chunk": d["chunk"],
                        "token_pos": int(p_idx - len(p_ids)),
                        "forced_correct": int(d["forced_correct"]),
                        "p": float(pv),
                    }
                )
    finally:
        handle.remove()

    by_ro: dict[tuple[str, int], list[tuple[int, int, int, float]]] = collections.defaultdict(list)
    for d in scored:
        by_ro[(d["pid"], d["sample"])].append((d["chunk"], d["token_pos"], d["forced_correct"], d["p"]))

    taus = [float(x) for x in args.taus.split(",")] if args.taus else DEFAULT_TAUS

    def eval_tau(tau: float | None) -> dict[str, float]:
        accs, toks, fired = [], [], 0
        for row in rows:
            corr, n_tok = int(row["correct"]), int(row["n_tokens"])
            if tau is not None:
                for _, tp, lab, pv in sorted(by_ro.get((row["pid"], row["sample"]), [])):
                    if pv >= tau:
                        corr, n_tok = lab, min(tp + FORCE_ANSWER_TOKENS, n_tok)
                        fired += 1
                        break
            accs.append(corr)
            toks.append(n_tok)
        return {
            "acc": float(np.mean(accs)),
            "tokens": float(np.mean(toks)),
            "fired": fired / max(len(rows), 1),
        }

    results = {"no_exit": eval_tau(None)}
    for tau in taus:
        results[f"tau_{tau:.2f}"] = eval_tau(tau)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


TC_RE = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*?)$", re.DOTALL)
FN_RE = re.compile(r"<function=(.*?)</function>|<function=(.*)$", re.DOTALL)
PAR_RE = re.compile(r"<parameter=(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)", re.DOTALL)


def _convert_param(val: str, pname: str, fname: str, tools: list[dict] | None):
    props = {}
    for t in tools or []:
        f = t.get("function") or {}
        if f.get("name") == fname:
            props = (f.get("parameters") or {}).get("properties") or {}
    if val.lower() == "null":
        return None
    if pname not in props or not isinstance(props[pname], dict):
        return val
    typ = props[pname].get("type", "string")
    if isinstance(typ, list):
        typ = next((x for x in typ if x != "null"), "string")
    typ = str(typ).strip().lower()
    if typ in ("string", "str", "text", "enum"):
        return val
    if typ.startswith(("int", "uint", "long", "short")):
        try:
            return int(val)
        except ValueError:
            return val
    if typ.startswith(("num", "float")):
        try:
            f = float(val)
            return int(f) if f == int(f) else f
        except (ValueError, OverflowError):
            return val
    if typ in ("boolean", "bool"):
        return val.lower() == "true"
    if typ in ("object", "array") or typ.startswith(("dict", "list")):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            pass
    try:
        return ast.literal_eval(val)
    except (ValueError, SyntaxError, TypeError):
        return val


def _parse_action(text: str, tools: list[dict] | None):
    for suffix in ("<|im_end|>", "<|endoftext|>"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    idx = text.find("<tool_call>")
    if idx < 0:
        idx = text.find("<function=")
    if idx < 0:
        return (text if text else None), []
    content = text[:idx]
    calls = []
    block = text[idx:] if text[idx:].startswith("<tool_call>") else "<tool_call>" + text[idx:]
    for m in TC_RE.finditer(block):
        body = m.group(1) if m.group(1) is not None else m.group(2)
        for fm in FN_RE.finditer(body):
            fb = fm.group(1) if fm.group(1) is not None else fm.group(2)
            j = fb.find(">")
            if j < 0:
                continue
            fname, rest = fb[:j].strip(), fb[j + 1 :]
            args_dict = {}
            for pm in PAR_RE.findall(rest):
                k = pm.find(">")
                if k < 0:
                    continue
                pname, val = pm[:k].strip(), pm[k + 1 :]
                if val.startswith("\n"):
                    val = val[1:]
                if val.endswith("\n"):
                    val = val[:-1]
                args_dict[pname] = _convert_param(val, pname, fname, tools)
            calls.append(
                {
                    "id": f"chatcmpl-tool-{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {"name": fname, "arguments": json.dumps(args_dict, ensure_ascii=False)},
                }
            )
    return (content if content else None), calls


def cmd_proxy(args: argparse.Namespace) -> None:
    """OpenAI-compatible proxy that applies probe early exit inside <think> turns for tau2-bench."""
    import aiohttp
    from aiohttp import web
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    sp = special_token_ids(tok)
    lut = build_para_lut(tok)
    close_ids = tok.encode("</think>\n\n", add_special_tokens=False)
    probe = ProbeSpec.load(args.probe)
    hook_layer = probe.layer - 1

    model, layers = _load_hf_model(args.model)
    gpu_lock = asyncio.Lock()
    upstream = args.upstream.rstrip("/")

    def turn_read_positions(ids: list[int], r0: int, r1: int) -> list[int]:
        out, last = [r0 - 1], r0 - 1
        for pos in range(r0, r1 - 1):
            tid = ids[pos]
            if (0 <= tid < len(lut) and lut[tid]) or pos - last >= MULTITURN_STRIDE:
                out.append(pos)
                last = pos
        return out

    @torch.inference_mode()
    def score_reads(ids: list[int], reads: list[int]) -> np.ndarray:
        grab = [None]

        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            grab[0] = h[0, reads].float().cpu().numpy()

        handle = layers[hook_layer].register_forward_hook(_hook)
        try:
            x = torch.tensor([ids[: reads[-1] + 1]], device="cuda")
            model(input_ids=x, use_cache=False, logits_to_keep=1)
        finally:
            handle.remove()
        return probe.score(grab[0])

    async def handle_chat(request: web.Request) -> web.Response:
        body = await request.json()
        req = dict(body, return_token_ids=True)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as http:
            async with http.post(f"{upstream}/chat/completions", json=req) as resp:
                data = await resp.json()
                if resp.status != 200:
                    return web.json_response(data, status=resp.status)

            choice = data["choices"][0]
            p_ids = data.get("prompt_token_ids") or []
            c_ids = choice.get("token_ids") or []
            end_think_id = sp["end_think"]
            if end_think_id not in c_ids or not p_ids:
                return web.json_response(data)

            r0 = len(p_ids)
            r1 = r0 + c_ids.index(end_think_id)
            if r1 <= r0 + 1:
                return web.json_response(data)

            full_ids = list(p_ids) + list(c_ids)
            reads = turn_read_positions(full_ids, r0, r1)
            async with gpu_lock:
                probs = await asyncio.get_event_loop().run_in_executor(None, score_reads, full_ids, reads)

            fire_idx = next((i for i, pv in enumerate(probs) if pv >= args.tau), None)
            if fire_idx is None:
                return web.json_response(data)

            cut_pos = reads[fire_idx]
            prefix_ids = full_ids[: cut_pos + 1] + close_ids
            comp_req = {
                "model": body["model"],
                "prompt": prefix_ids,
                "max_tokens": args.max_action_tokens,
                "temperature": body.get("temperature", 1.0),
                "top_p": body.get("top_p", 0.95),
            }
            async with http.post(f"{upstream}/completions", json=comp_req) as c_resp:
                c_data = await c_resp.json()
            action_text = c_data["choices"][0]["text"]
            action_toks = (c_data.get("usage") or {}).get("completion_tokens", 0)
            content, tool_calls = _parse_action(action_text, body.get("tools"))

            msg = {"role": "assistant", "content": content}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            choice["message"] = msg
            choice["finish_reason"] = "tool_calls" if tool_calls else "stop"
            if "usage" in data:
                data["usage"]["completion_tokens"] = (cut_pos - r0 + 1) + len(close_ids) + int(action_toks)
            return web.json_response(data)

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle_chat)
    web.run_app(app, host=args.host, port=args.port)


def main() -> None:
    ap = argparse.ArgumentParser(description="Inference-time probe early-exit baseline.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_off = sub.add_parser("offline")
    p_off.add_argument("--model", required=True)
    p_off.add_argument("--probe", type=Path, required=True)
    p_off.add_argument("--rollouts", type=Path, required=True)
    p_off.add_argument("--labels", type=Path, required=True)
    p_off.add_argument("--out", type=Path, required=True)
    p_off.add_argument("--thinking", type=int, default=1)
    p_off.add_argument("--taus", default="", help="Comma-separated threshold sweep")

    p_px = sub.add_parser("proxy")
    p_px.add_argument("--model", required=True)
    p_px.add_argument("--probe", type=Path, required=True)
    p_px.add_argument("--upstream", required=True, help="Upstream vLLM base URL, e.g. http://127.0.0.1:8200/v1")
    p_px.add_argument("--tau", type=float, required=True)
    p_px.add_argument("--host", default="127.0.0.1")
    p_px.add_argument("--port", type=int, default=8210)
    p_px.add_argument("--max-action-tokens", type=int, default=512)

    args = ap.parse_args()
    if args.cmd == "offline":
        args.thinking = bool(args.thinking)
        cmd_offline(args)
    else:
        cmd_proxy(args)


if __name__ == "__main__":
    main()
