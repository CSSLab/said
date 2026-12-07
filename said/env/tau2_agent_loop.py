"""verl AgentLoop driving multi-turn tau2-bench telecom episodes over HTTP."""

from __future__ import annotations

import copy
import json
import logging
import os
import uuid
from types import SimpleNamespace
from typing import Any, Optional

import aiohttp

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.tools.schemas import OpenAIFunctionToolSchema
from verl.utils.profiler import simple_timer
from verl.utils.tokenizer.chat_template import apply_chat_template as _verl_apply_chat_template
from verl.utils.tokenizer.tokenizer import normalize_token_ids

logger = logging.getLogger(__file__)
HTTP_TIMEOUT = aiohttp.ClientTimeout(total=1800, sock_connect=30)


@register("tau2")
class Tau2AgentLoop(AgentLoopBase):
    """Multi-turn tau2-bench agent loop communicating with said/env/tau2_env_service.py."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.response_length: int = self.rollout_config.response_length
        self.tool_parser = ToolParser.get_tool_parser(
            os.environ.get("TAU2_TOOL_PARSER", "qwen3_coder"), self.tokenizer
        )
        self.turn_think_tokens = int(os.environ.get("TAU2_TURN_THINK_TOKENS", "1536"))
        self.turn_content_tokens = int(os.environ.get("TAU2_TURN_CONTENT_TOKENS", "512"))
        self.think_close_ids = self.tokenizer.encode("</think>\n\n", add_special_tokens=False)
        self.think_close_id = self.tokenizer.convert_tokens_to_ids("</think>")
        self.im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.im_start_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.eot_id = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        self.nl_ids = self.tokenizer.encode("\n", add_special_tokens=False)
        self._delta_base_msg = [{"role": "user", "content": ""}]
        self._delta_base_ids = self._render(self._delta_base_msg, False)

    async def apply_chat_template(self, messages: list[dict], tools: Optional[list[dict]] = None) -> list[int]:
        ids = await self.loop.run_in_executor(
            None,
            lambda: normalize_token_ids(
                _verl_apply_chat_template(
                    self.tokenizer,
                    messages,
                    tools=tools,
                    add_generation_prompt=True,
                    tokenize=True,
                    **getattr(self, "apply_chat_template_kwargs", {}),
                )
            ),
        )
        cap = self.rollout_config.prompt_length
        if len(ids) > cap:
            ids = ids[-cap:]
        return ids

    def _render(self, messages: list[dict], add_generation_prompt: bool) -> list[int]:
        return normalize_token_ids(
            self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=add_generation_prompt,
                tokenize=True,
                **getattr(self, "apply_chat_template_kwargs", {}),
            )
        )

    @staticmethod
    def _tool_schemas(tools: Optional[list[dict]]) -> list[OpenAIFunctionToolSchema]:
        out: list[OpenAIFunctionToolSchema] = []
        for tool in tools or []:
            tool = copy.deepcopy(tool)
            params = (tool.get("function") or {}).get("parameters") or {}
            params.setdefault("type", "object")
            for prop in (params.get("properties") or {}).values():
                if isinstance(prop, dict) and "type" not in prop:
                    alts = prop.get("anyOf") or prop.get("oneOf") or []
                    concrete = next(
                        (a["type"] for a in alts if isinstance(a, dict) and a.get("type") not in (None, "null")),
                        None,
                    )
                    prop["type"] = concrete or "string"
            try:
                out.append(OpenAIFunctionToolSchema.model_validate(tool))
            except Exception:
                continue
        return out

    @staticmethod
    def _renderable(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            if m.get("role") == "assistant":
                continue
            m = dict(m)
            if m.get("content") is None:
                m["content"] = ""
            if m.get("tool_calls"):
                calls = []
                for tc in m["tool_calls"]:
                    tc = dict(tc)
                    fn = dict(tc.get("function") or {})
                    for holder in (tc, fn):
                        args = holder.get("arguments")
                        if isinstance(args, str):
                            try:
                                holder["arguments"] = json.loads(args) if args.strip() else {}
                            except json.JSONDecodeError:
                                holder["arguments"] = {}
                    if fn:
                        tc["function"] = fn
                    calls.append(tc)
                m["tool_calls"] = calls
            out.append(m)
        return out

    def _bare_generation_prompt(self) -> list[int]:
        full = self._render(self._delta_base_msg, True)
        base = self._render(self._delta_base_msg, False)
        return list(full[len(base) :])

    def render_delta(self, delta_messages: list[dict]) -> list[int]:
        delta_messages = self._renderable(delta_messages)
        if not delta_messages:
            return []
        full = self._render(self._delta_base_msg + list(delta_messages), True)
        base = self._delta_base_ids
        assert list(full[: len(base)]) == list(base), "delta base mismatch"
        return list(full[len(base) :])

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        server_meta: dict[str, Any] = {}
        try:
            return await self._run(sampling_params, _server_meta=server_meta, **kwargs)
        except Exception as exc:
            logger.exception("episode failed, scoring 0: %s", exc)
            step = kwargs.get("global_steps") if isinstance(kwargs.get("global_steps"), int) else 0
            server_meta.setdefault("min_global_steps", step)
            server_meta.setdefault("max_global_steps", step)
            prompt_ids = await self.apply_chat_template(
                [{"role": "user", "content": str((kwargs.get("extra_info") or {}).get("task_id", ""))}]
            )
            return AgentLoopOutput(
                prompt_ids=prompt_ids,
                response_ids=[self.im_end_id],
                response_mask=[0],
                response_logprobs=[0.0],
                num_turns=1,
                metrics={},
                reward_score=0.0,
                extra_fields={**server_meta, "episode_error": 1},
            )

    async def _run(
        self, sampling_params: dict[str, Any], _server_meta: Optional[dict] = None, **kwargs
    ) -> AgentLoopOutput:
        extra_info = kwargs.get("extra_info", {}) or {}
        service_url = extra_info.get(
            "env_service_url", os.environ.get("TAU2_ENV_SERVICE_URL", "http://127.0.0.1:8300")
        )
        task_id = extra_info["task_id"]

        metrics = {}
        reward: Optional[float] = None
        num_assistant_turns = 0
        num_env_messages = 0
        n_empty_deltas = 0

        async with aiohttp.ClientSession(timeout=HTTP_TIMEOUT, connector=aiohttp.TCPConnector(force_close=True)) as http:
            reset_payload = {
                "task_id": task_id,
                "domain": extra_info.get("domain", "telecom"),
                "user_llm": extra_info.get("user_llm"),
                "user_llm_args": self._parse_maybe_json(extra_info.get("user_llm_args")),
                "max_steps": int(extra_info.get("max_env_steps", 100)),
            }
            async with http.post(f"{service_url}/reset", json=reset_payload) as resp:
                resp.raise_for_status()
                reset_data = await resp.json()
            session_id = reset_data["session_id"]
            messages = list(reset_data["messages"])
            tools = reset_data["tools"]

            prompt_ids = await self.apply_chat_template(messages, tools=tools)
            initial_prompt_len = len(prompt_ids)
            tools_schema = self._tool_schemas(tools)
            response_mask: list[int] = []
            response_logprobs: list[float] = []

            stop_ids = list(
                set(
                    (sampling_params.get("stop_token_ids") or [])
                    + (self.tool_parser.stop_token_ids or [])
                    + [self.im_start_id]
                )
            )
            sampling_params = {**sampling_params, "stop_token_ids": stop_ids}
            gen_extra_fields: dict[str, Any] = {}

            while True:
                turn_ids: list[int] = []
                turn_masks: list[int] = []
                turn_lps: list[float] = []
                has_lps = False
                phase_budget = self.turn_think_tokens
                forced_this_turn = False
                while True:
                    phase_params = dict(sampling_params)
                    if phase_budget > 0:
                        phase_params["max_tokens"] = phase_budget
                    with simple_timer("generate_sequences", metrics):
                        output = await self.server_manager.generate(
                            request_id=uuid.uuid4().hex,
                            prompt_ids=prompt_ids + turn_ids,
                            sampling_params=phase_params,
                        )
                    if not gen_extra_fields:
                        gen_extra_fields.update(output.extra_fields or {})
                        if _server_meta is not None:
                            _server_meta.update(gen_extra_fields)
                    elif output.extra_fields and output.extra_fields.get("max_global_steps"):
                        gen_extra_fields["max_global_steps"] = output.extra_fields["max_global_steps"]
                    chunk_ids = list(output.token_ids)
                    chunk_lps = list(output.log_probs) if output.log_probs else None
                    turn_ids += chunk_ids
                    turn_masks += [1] * len(chunk_ids)
                    if chunk_lps:
                        has_lps = True
                        turn_lps += chunk_lps
                    else:
                        turn_lps += [0.0] * len(chunk_ids)
                    ended = bool(chunk_ids) and chunk_ids[-1] in (self.im_end_id, self.eot_id, self.im_start_id)
                    if phase_budget <= 0 or len(chunk_ids) < phase_budget or ended or forced_this_turn:
                        break
                    forced_this_turn = True
                    if self.think_close_id not in chunk_ids:
                        turn_ids += list(self.think_close_ids)
                        turn_masks += [0] * len(self.think_close_ids)
                        turn_lps += [0.0] * len(self.think_close_ids)
                    phase_budget = self.turn_content_tokens

                num_assistant_turns += 1
                gen_ids, gen_masks, gen_lps = turn_ids, turn_masks, turn_lps

                def _pop() -> None:
                    gen_ids.pop()
                    gen_masks.pop()
                    gen_lps.pop()

                while gen_ids and gen_ids[-1] == self.eot_id:
                    _pop()
                while gen_ids and gen_ids[-1] == self.im_start_id:
                    _pop()
                    while gen_ids and gen_ids[-1] in self.nl_ids:
                        _pop()
                while len(gen_ids) >= 2 and gen_ids[-1] in self.nl_ids and gen_ids[-2] == self.im_end_id:
                    _pop()
                closed = bool(gen_ids) and gen_ids[-1] == self.im_end_id

                prompt_ids = prompt_ids + gen_ids
                response_mask += gen_masks
                if has_lps:
                    response_logprobs += gen_lps
                if len(response_mask) >= self.response_length:
                    break

                parse_ids = gen_ids[:-1] if closed else list(gen_ids)
                close_at = max((i for i, t in enumerate(parse_ids) if t == self.think_close_id), default=None)
                if close_at is None:
                    content, tool_calls = "", []
                else:
                    content, tool_calls = await self.tool_parser.extract_tool_calls(
                        parse_ids[close_at + 1 :], tools_schema
                    )
                if content:
                    for stop_text in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "</think>"):
                        content = content.replace(stop_text, "")
                    content = content.strip("\n")
                if not tool_calls and content:
                    salvage = content.strip()
                    if salvage.endswith("</tool_call>"):
                        salvage = salvage[: -len("</tool_call>")].strip()
                    if salvage.startswith("{") and salvage.endswith("}"):
                        try:
                            obj = json.loads(salvage)
                        except json.JSONDecodeError:
                            obj = None
                        tool_names = {(t.get("function") or {}).get("name") or t.get("name") for t in tools}
                        if isinstance(obj, dict) and obj.get("name") in tool_names:
                            tool_calls = [
                                SimpleNamespace(name=obj["name"], arguments=json.dumps(obj.get("arguments") or {}))
                            ]
                            content = ""

                step_payload = {
                    "session_id": session_id,
                    "content": content or "",
                    "tool_calls": [{"name": tc.name, "arguments": tc.arguments} for tc in (tool_calls or [])],
                }
                with simple_timer("tool_calls", metrics):
                    async with http.post(f"{service_url}/step", json=step_payload) as resp:
                        resp.raise_for_status()
                        step_data = await resp.json()

                if step_data["terminated"]:
                    reward = float(step_data["reward"])
                    break

                delta_messages = step_data["delta_messages"]
                num_env_messages += len(delta_messages)
                delta_ids = self.render_delta(delta_messages) if delta_messages else []
                if not delta_ids:
                    delta_ids = self._bare_generation_prompt()
                    n_empty_deltas += 1
                    if n_empty_deltas > 8:
                        break
                if delta_ids:
                    glue = list(self.nl_ids) if closed else [self.im_end_id] + list(self.nl_ids)
                    delta_ids = glue + list(delta_ids)
                if len(response_mask) + len(delta_ids) >= self.response_length:
                    break
                if delta_ids:
                    prompt_ids = prompt_ids + delta_ids
                    response_mask += [0] * len(delta_ids)
                    if response_logprobs:
                        response_logprobs += [0.0] * len(delta_ids)

            if reward is None:
                try:
                    async with http.post(f"{service_url}/close", json={"session_id": session_id}) as resp:
                        resp.raise_for_status()
                        close_data = await resp.json()
                    reward = float(close_data.get("reward", 0.0))
                except Exception:
                    reward = 0.0

        response_ids = prompt_ids[initial_prompt_len:]
        out_prompt_ids = prompt_ids[:initial_prompt_len]
        return AgentLoopOutput(
            prompt_ids=out_prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=response_mask[: self.response_length],
            response_logprobs=response_logprobs[: self.response_length] if response_logprobs else None,
            reward_score=reward,
            num_turns=num_assistant_turns + num_env_messages + 1,
            metrics=metrics,
            extra_fields={**gen_extra_fields, "task_id": task_id, "num_assistant_turns": num_assistant_turns},
        )

    @staticmethod
    def _parse_maybe_json(value: Any) -> Optional[dict]:
        if value is None or isinstance(value, dict):
            return value
        try:
            return json.loads(value)
        except (TypeError, json.JSONDecodeError):
            return None
