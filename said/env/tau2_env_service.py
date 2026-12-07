"""HTTP environment service exposing tau2-bench telecom episodes to verl rollouts."""

from __future__ import annotations

import argparse
import collections
import json
import threading
import time
import uuid
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
from tau2.data_model.message import AssistantMessage, Message, ToolCall
from tau2.domains.telecom.environment import get_tasks_full as telecom_get_tasks_full
from tau2.gym.gym_agent import AgentGymEnv, GymAgent
from tau2.utils.llm_utils import to_litellm_messages

_TELECOM_TASKS: Optional[dict[str, Any]] = None
_TELECOM_TASKS_LOCK = threading.Lock()


def telecom_task_by_id(task_id: str) -> Optional[Any]:
    global _TELECOM_TASKS
    with _TELECOM_TASKS_LOCK:
        if _TELECOM_TASKS is None:
            _TELECOM_TASKS = {t.id: t for t in telecom_get_tasks_full()}
    return _TELECOM_TASKS.get(task_id)


class NoStopGymAgent(GymAgent):
    """GymAgent matching the native evaluation tool schema without an extra stop tool."""

    def add_stop_tool(self) -> None:
        pass

    def validate_tools(self) -> None:
        pass


class StructuredAgentGymEnv(AgentGymEnv):
    """AgentGymEnv variant accepting structured AssistantMessage actions and returning raw Messages."""

    def _get_task(self):
        if self.domain == "telecom":
            task = telecom_task_by_id(self.task_id)
            if task is not None:
                return task
        return super()._get_task()

    def _get_agent(self) -> GymAgent:
        environment = self._get_environment()
        return NoStopGymAgent(tools=environment.get_tools(), domain_policy=environment.get_policy())

    def reset_structured(self, seed: Optional[int] = None) -> tuple[list[Message], dict]:
        _obs_str, info = self.reset(seed=seed)
        if self._simulation_done.is_set():
            return [], info
        return list(self._agent.observation), info

    def step_structured(self, action_msg: AssistantMessage) -> tuple[list[Message], float, bool, dict]:
        if self._orchestrator is None:
            raise RuntimeError("Orchestrator not initialized. Call reset() first.")
        with self._lock:
            if self._simulation_done.is_set():
                return [], 0.0, True, self._get_min_info()
            self._agent.set_action(action_msg)
            while not self._simulation_done.is_set() and not self._agent.is_agent_turn:
                self._simulation_done.wait(timeout=0.01)
            terminated = self._simulation_done.is_set()
            observation = list(self._agent.observation)
            reward, reward_info = self._get_reward() if terminated else (0.0, "{}")
            info = self._get_min_info()
            info["reward_info"] = reward_info
            return observation, float(reward), terminated, info

    def _get_min_info(self) -> dict:
        term = None
        if self._simulation_run is not None:
            term = getattr(self._simulation_run, "termination_reason", None)
            term = str(term) if term is not None else None
        elif self._simulation_done.is_set():
            term = "orchestrator_error"
        return {"termination_reason": term}

    def force_stop(self) -> tuple[float, str]:
        if self._simulation_done.is_set():
            reward, reward_info = self._get_reward()
            return float(reward), reward_info
        try:
            stop_msg = AssistantMessage(role="assistant", content=GymAgent.STOP_TOKEN)
            _, reward, _, info = self.step_structured(stop_msg)
            return float(reward), info.get("reward_info", "{}")
        except Exception:
            return 0.0, "{}"


class Session:
    def __init__(self, env: StructuredAgentGymEnv):
        self.env = env
        self.lock = threading.Lock()
        self.n_seen = 0
        self.last_used = time.time()
        self.n_empty = 0


COUNTERS: dict[str, int] = collections.Counter()
SESSIONS: dict[str, Session] = {}
SESSIONS_LOCK = threading.Lock()
SESSION_TTL_SECONDS = 3600.0


def _sweeper() -> None:
    while True:
        time.sleep(300)
        now = time.time()
        stale = []
        with SESSIONS_LOCK:
            for sid, session in list(SESSIONS.items()):
                if now - session.last_used > SESSION_TTL_SECONDS:
                    stale.append((sid, session))
                    del SESSIONS[sid]
        for _sid, session in stale:
            try:
                session.env.force_stop()
            except Exception:
                pass


def build_assistant_message(content: Optional[str], tool_calls: list[dict]) -> AssistantMessage:
    tcs = None
    if tool_calls:
        tcs = []
        for tc in tool_calls:
            args = tc.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    args = {}
            tcs.append(
                ToolCall(
                    id=tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    name=tc["name"],
                    arguments=args,
                    requestor="assistant",
                )
            )
    return AssistantMessage(role="assistant", content=content, tool_calls=tcs)


app = FastAPI()


class ResetRequest(BaseModel):
    task_id: str
    domain: str = "telecom"
    user_llm: Optional[str] = None
    user_llm_args: Optional[dict] = None
    max_steps: int = 100
    seed: Optional[int] = None


class StepRequest(BaseModel):
    session_id: str
    content: Optional[str] = None
    tool_calls: list[dict] = []


class CloseRequest(BaseModel):
    session_id: str


@app.on_event("startup")
def _startup() -> None:
    import anyio.to_thread

    anyio.to_thread.current_default_thread_limiter().total_tokens = 1024
    threading.Thread(target=_sweeper, daemon=True).start()


@app.get("/health")
def health() -> dict:
    with SESSIONS_LOCK:
        n_active = len(SESSIONS)
    return {"ok": True, "active_sessions": n_active, "counters": dict(COUNTERS)}


@app.post("/reset")
def reset(req: ResetRequest) -> dict:
    env = StructuredAgentGymEnv(
        domain=req.domain,
        task_id=req.task_id,
        max_steps=req.max_steps,
        solo_mode=False,
        user_llm=req.user_llm,
        user_llm_args=req.user_llm_args,
    )
    obs, _info = env.reset_structured(seed=req.seed)
    if not obs and env._simulation_done.is_set():
        raise HTTPException(500, f"Simulation for {req.task_id} ended at reset")

    session = Session(env)
    session.n_seen = len(obs)
    sid = uuid.uuid4().hex
    with SESSIONS_LOCK:
        SESSIONS[sid] = session

    system_prompt = SYSTEM_PROMPT.format(domain_policy=env._get_policy(), agent_instruction=AGENT_INSTRUCTION)
    tools = [t.openai_schema for t in env._get_tools()]
    messages = [{"role": "system", "content": system_prompt}] + to_litellm_messages(obs)
    return {"session_id": sid, "messages": messages, "tools": tools}


@app.post("/step")
def step(req: StepRequest) -> dict:
    with SESSIONS_LOCK:
        session = SESSIONS.get(req.session_id)
    if session is None:
        raise HTTPException(404, "Unknown session")
    with session.lock:
        session.last_used = time.time()
        if not (req.content or "").strip() and not req.tool_calls:
            session.n_empty += 1
            if session.n_empty <= 8:
                return {
                    "delta_messages": [
                        {
                            "role": "user",
                            "content": "(system) Your last message was empty. Either reply to the customer or make a tool call.",
                        }
                    ],
                    "terminated": False,
                    "reward": 0.0,
                    "termination_reason": None,
                }

        action = build_assistant_message(req.content, req.tool_calls)
        obs, reward, terminated, info = session.env.step_structured(action)
        delta = [m for m in obs[session.n_seen :] if getattr(m, "role", None) != "assistant"]
        session.n_seen = len(obs)
        if terminated:
            with SESSIONS_LOCK:
                SESSIONS.pop(req.session_id, None)
            COUNTERS["episodes_scored"] += 1
            if reward >= 0.999:
                COUNTERS["episodes_solved"] += 1
        return {
            "delta_messages": to_litellm_messages(delta),
            "terminated": terminated,
            "reward": reward,
            "termination_reason": info.get("termination_reason"),
        }


@app.post("/close")
def close(req: CloseRequest) -> dict:
    with SESSIONS_LOCK:
        session = SESSIONS.pop(req.session_id, None)
    if session is None:
        return {"reward": 0.0, "forced": False}
    with session.lock:
        reward, _ = session.env.force_stop()
    return {"reward": reward, "forced": True}


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the tau2-bench HTTP environment service.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8300)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, timeout_keep_alive=3600)
