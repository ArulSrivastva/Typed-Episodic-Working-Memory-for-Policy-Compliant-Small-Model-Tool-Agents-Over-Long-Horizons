"""Instrumented wrapper around tau-bench ToolCallingAgent.

Wraps the unmodified ``ToolCallingAgent`` to route agent and user-simulator
calls to distinct OpenAI-compatible vLLM endpoints, track exact per-episode
token accounting, and expose clean lifecycle hooks for baselines (Milestone 4)
and typed episodic memory (Milestone 5).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml
from litellm import completion as litellm_completion
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tau_bench.agents.tool_calling_agent import ToolCallingAgent, message_to_action
from tau_bench.envs.base import Env
from tau_bench.types import RESPOND_ACTION_NAME, SolveResult


class EndpointUnreachableError(RuntimeError):
    """Raised loudly when a configured vLLM OpenAI-compatible endpoint cannot be reached."""


class ToolCallRecord(BaseModel):
    """Structured log entry for a single tool invocation."""

    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=0)
    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    result: str


class EpisodeMetrics(BaseModel):
    """Exact token and interaction metrics collected during one episode."""

    model_config = ConfigDict(extra="forbid")

    agent_prompt_tokens: int = Field(ge=0)
    agent_completion_tokens: int = Field(ge=0)
    updater_prompt_tokens: int = Field(default=0, ge=0)
    updater_completion_tokens: int = Field(default=0, ge=0)
    agent_tokens: int = Field(ge=0)
    updater_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(ge=0)
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    tool_call_count: int = Field(ge=0)
    turn_count: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_token_sums(self) -> "EpisodeMetrics":
        """Enforce exact arithmetic consistency across all token counters."""
        expected_agent = self.agent_prompt_tokens + self.agent_completion_tokens
        expected_updater = self.updater_prompt_tokens + self.updater_completion_tokens
        expected_total = expected_agent + expected_updater
        if self.agent_tokens != expected_agent:
            raise ValueError(
                f"agent_tokens ({self.agent_tokens}) != "
                f"agent_prompt_tokens + agent_completion_tokens ({expected_agent})"
            )
        if self.updater_tokens != expected_updater:
            raise ValueError(
                f"updater_tokens ({self.updater_tokens}) != "
                f"updater_prompt_tokens + updater_completion_tokens ({expected_updater})"
            )
        if self.total_tokens != expected_total:
            raise ValueError(
                f"total_tokens ({self.total_tokens}) != "
                f"agent_tokens + updater_tokens ({expected_total})"
            )
        if self.tool_call_count != len(self.tool_calls):
            raise ValueError(
                f"tool_call_count ({self.tool_call_count}) != len(tool_calls) ({len(self.tool_calls)})"
            )
        return self


class TrajectoryRecord(BaseModel):
    """Strict Pydantic v2 schema for every line in trajectories.jsonl."""

    model_config = ConfigDict(extra="forbid")

    task_id: int = Field(ge=0)
    trial: int = Field(ge=0)
    seed: int
    method: str
    domain: str
    success: bool
    reward: float
    total_tokens: int = Field(ge=0)
    agent_tokens: int = Field(ge=0)
    updater_tokens: int = Field(ge=0)
    agent_prompt_tokens: int = Field(ge=0)
    agent_completion_tokens: int = Field(ge=0)
    updater_prompt_tokens: int = Field(ge=0)
    updater_completion_tokens: int = Field(ge=0)
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    tool_call_count: int = Field(ge=0)
    turn_count: int = Field(ge=0)
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    cli_command: str
    target_horizon: Optional[int] = None
    injected_distractor_turns: int = Field(default=0, ge=0)
    realized_turns: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_accounting(self) -> "TrajectoryRecord":
        """Guarantee total_tokens == agent_tokens + updater_tokens."""
        if self.agent_tokens != self.agent_prompt_tokens + self.agent_completion_tokens:
            raise ValueError("agent_tokens does not match prompt + completion tokens")
        if self.updater_tokens != self.updater_prompt_tokens + self.updater_completion_tokens:
            raise ValueError("updater_tokens does not match prompt + completion tokens")
        if self.total_tokens != self.agent_tokens + self.updater_tokens:
            raise ValueError("total_tokens must equal agent_tokens + updater_tokens")
        if self.tool_call_count != len(self.tool_calls):
            raise ValueError("tool_call_count must match len(tool_calls)")
        return self


def load_protocol_profile(
    config_path: str | Path = "configs/protocol.yaml",
    profile_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Load a hardware/evaluation profile from protocol.yaml with env overrides."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Protocol config not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict) or "profiles" not in raw:
        raise ValueError(f"Invalid protocol YAML format in {path}")

    selected_name = profile_name or raw.get("default_profile")
    profiles = raw["profiles"]
    if selected_name not in profiles:
        valid = ", ".join(sorted(profiles.keys()))
        raise ValueError(f"Unknown profile '{selected_name}'. Valid options: {valid}")

    profile = dict(profiles[selected_name])
    profile["profile_name"] = selected_name

    # Resolve environment variable overrides without mutating the source file.
    agent_cfg = dict(profile["agent"])
    if "base_url_env" in agent_cfg:
        agent_cfg["base_url"] = os.getenv(agent_cfg["base_url_env"], agent_cfg["base_url"])
    agent_cfg["api_key"] = os.getenv(
        agent_cfg.get("api_key_env", "AGENT_OPENAI_API_KEY"),
        agent_cfg.get("api_key_default", "EMPTY"),
    )
    profile["agent"] = agent_cfg

    updater_cfg = dict(profile["updater"])
    if "base_url_env" in updater_cfg:
        updater_cfg["base_url"] = os.getenv(updater_cfg["base_url_env"], updater_cfg["base_url"])
    updater_cfg["api_key"] = os.getenv(
        updater_cfg.get("api_key_env", "AGENT_OPENAI_API_KEY"),
        updater_cfg.get("api_key_default", "EMPTY"),
    )
    profile["updater"] = updater_cfg

    user_cfg = dict(profile["user_simulator"])
    if "model_env" in user_cfg:
        user_cfg["model"] = os.getenv(user_cfg["model_env"], user_cfg["model"])
    if "base_url_env" in user_cfg:
        user_cfg["base_url"] = os.getenv(user_cfg["base_url_env"], user_cfg["base_url"])
    user_cfg["api_key"] = os.getenv(
        user_cfg.get("api_key_env", "USER_SIM_OPENAI_API_KEY"),
        user_cfg.get("api_key_default", "EMPTY"),
    )
    profile["user_simulator"] = user_cfg

    return profile


def enforce_strict_json_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively enforce OpenAI/xgrammar strict JSON schema constraints.

    Sets ``additionalProperties: false`` and lists every property in
    ``required`` on every object node, including nested ``$defs`` entries.
    """
    node = dict(schema)
    if "$defs" in node and isinstance(node["$defs"], dict):
        node["$defs"] = {
            name: enforce_strict_json_schema(sub)
            for name, sub in node["$defs"].items()
        }
    if node.get("type") == "object" or "properties" in node:
        props = node.get("properties")
        if isinstance(props, dict):
            node["properties"] = {
                k: enforce_strict_json_schema(v) if isinstance(v, dict) else v
                for k, v in props.items()
            }
            node["required"] = list(props.keys())
        node["additionalProperties"] = False
    if "items" in node and isinstance(node["items"], dict):
        node["items"] = enforce_strict_json_schema(node["items"])
    for combinator in ("anyOf", "oneOf", "allOf"):
        if combinator in node and isinstance(node[combinator], list):
            node[combinator] = [
                enforce_strict_json_schema(sub) if isinstance(sub, dict) else sub
                for sub in node[combinator]
            ]
    return node


def check_endpoint_health(
    base_url: str,
    api_key: str = "EMPTY",
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """Verify an OpenAI-compatible or local vLLM endpoint is reachable.

    Tries Bearer-authenticated ``{base_url}/models`` first (works for both vLLM
    and remote serverless APIs), then falls back to local vLLM ``/health``.
    Raises ``EndpointUnreachableError`` loudly if both fail.
    """
    if not base_url or not isinstance(base_url, str):
        raise EndpointUnreachableError(f"Invalid endpoint URL: {base_url!r}")

    clean_base = base_url.rstrip("/")
    models_url = f"{clean_base}/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    errors: List[str] = []
    # 1. Try OpenAI-compatible /models endpoint.
    try:
        req = urllib.request.Request(models_url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            body = response.read().decode("utf-8")
            if status == 200:
                return json.loads(body)
            errors.append(f"{models_url} returned HTTP {status}")
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        errors.append(f"{models_url}: {exc}")

    # 2. Fallback to local vLLM root /health endpoint (strip trailing /v1 if present).
    health_root = clean_base[:-3] if clean_base.endswith("/v1") else clean_base
    health_url = f"{health_root}/health"
    try:
        req = urllib.request.Request(health_url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            if status == 200:
                return {"status": "ok", "endpoint": health_url}
            errors.append(f"{health_url} returned HTTP {status}")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        errors.append(f"{health_url}: {exc}")

    raise EndpointUnreachableError(
        f"vLLM/API endpoint unreachable at {clean_base}. "
        f"Start the server with scripts/start_vllm.sh or verify API env vars. "
        f"Details: {' | '.join(errors)}"
    )


def extract_usage_tokens(response: Any) -> Tuple[int, int]:
    """Extract ``(prompt_tokens, completion_tokens)`` from a LiteLLM/OpenAI response."""
    usage = None
    if isinstance(response, dict):
        usage = response.get("usage")
    else:
        usage = getattr(response, "usage", None)

    if usage is None:
        return (0, 0)

    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens") or 0
        completion_tokens = usage.get("completion_tokens") or 0
    else:
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0

    return (int(prompt_tokens), int(completion_tokens))


class InstrumentedToolCallingWrapper(ToolCallingAgent):
    """Instrumented wrapper around ``ToolCallingAgent`` with dual-endpoint routing.

    Subclasses in Milestones 4 (baselines) and 5 (TEWM) should override:
    - ``reset_episode_state``
    - ``on_user_message``
    - ``on_tool_result``
    - ``build_context_messages``
    """

    def __init__(
        self,
        tools_info: List[Dict[str, Any]],
        wiki: str,
        model: str,
        provider: str,
        temperature: float = 0.0,
        agent_base_url: Optional[str] = None,
        agent_api_key: str = "EMPTY",
        updater_base_url: Optional[str] = None,
        updater_api_key: str = "EMPTY",
        user_sim_base_url: Optional[str] = None,
        user_sim_api_key: str = "EMPTY",
        user_sim_model: Optional[str] = None,
        completion_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        super().__init__(
            tools_info=tools_info,
            wiki=wiki,
            model=model,
            provider=provider,
            temperature=temperature,
        )
        self.agent_base_url = agent_base_url
        self.agent_api_key = agent_api_key
        self.updater_base_url = updater_base_url or agent_base_url
        self.updater_api_key = updater_api_key or agent_api_key
        self.user_sim_base_url = user_sim_base_url
        self.user_sim_api_key = user_sim_api_key
        self.user_sim_model = user_sim_model
        self.completion_fn = completion_fn or litellm_completion

        # Per-episode counters reset at the start of every solve() call.
        self._agent_prompt_tokens = 0
        self._agent_completion_tokens = 0
        self._updater_prompt_tokens = 0
        self._updater_completion_tokens = 0
        self._tool_calls: List[ToolCallRecord] = []
        self._turn_count = 0
        self.last_metrics: Optional[EpisodeMetrics] = None

    @classmethod
    def from_profile(
        cls,
        tools_info: List[Dict[str, Any]],
        wiki: str,
        profile: Dict[str, Any],
        completion_fn: Optional[Callable[..., Any]] = None,
    ) -> "InstrumentedToolCallingWrapper":
        """Construct a wrapper directly from a loaded ``protocol.yaml`` profile."""
        agent_cfg = profile["agent"]
        updater_cfg = profile["updater"]
        user_cfg = profile["user_simulator"]
        return cls(
            tools_info=tools_info,
            wiki=wiki,
            model=agent_cfg["model"],
            provider=agent_cfg.get("provider", "openai"),
            temperature=float(agent_cfg.get("temperature", 0.0)),
            agent_base_url=agent_cfg.get("base_url"),
            agent_api_key=agent_cfg.get("api_key", "EMPTY"),
            updater_base_url=updater_cfg.get("base_url"),
            updater_api_key=updater_cfg.get("api_key", "EMPTY"),
            user_sim_base_url=user_cfg.get("base_url"),
            user_sim_api_key=user_cfg.get("api_key", "EMPTY"),
            user_sim_model=user_cfg.get("model"),
            completion_fn=completion_fn,
        )

    def _reset_counters(self) -> None:
        self._agent_prompt_tokens = 0
        self._agent_completion_tokens = 0
        self._updater_prompt_tokens = 0
        self._updater_completion_tokens = 0
        self._tool_calls = []
        self._turn_count = 0
        self.last_metrics = None

    def record_updater_tokens(self, prompt_tokens: int, completion_tokens: int) -> None:
        """Add memory-updater token usage to the current episode totals."""
        if prompt_tokens < 0 or completion_tokens < 0:
            raise ValueError("Updater token counts must be non-negative")
        self._updater_prompt_tokens += int(prompt_tokens)
        self._updater_completion_tokens += int(completion_tokens)

    # ------------------------------------------------------------------
    # Hooks for Milestone 4 (baselines) and Milestone 5 (TEWM memory)
    # ------------------------------------------------------------------

    def reset_episode_state(self, initial_user_message: str) -> None:
        """Initialize per-episode state when a new task begins."""
        _ = initial_user_message

    def on_user_message(self, content: str, messages: List[Dict[str, Any]]) -> None:
        """Called whenever a new user utterance arrives."""
        _ = (content, messages)

    def on_tool_result(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        observation: str,
        messages: List[Dict[str, Any]],
    ) -> None:
        """Called whenever a tool call returns an observation from the environment."""
        _ = (tool_name, tool_args, observation, messages)

    def build_context_messages(
        self,
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Return the message list sent to the agent model.

        Base ``full_history`` behavior returns the complete unmodified history.
        """
        return messages

    # ------------------------------------------------------------------
    # Core execution loop
    # ------------------------------------------------------------------

    def _call_agent_model(self, context_messages: List[Dict[str, Any]]) -> Any:
        """Invoke the configured agent endpoint and fail loudly on connection errors."""
        kwargs: Dict[str, Any] = {
            "messages": context_messages,
            "model": self.model,
            "custom_llm_provider": self.provider,
            "tools": self.tools_info,
            "temperature": self.temperature,
        }
        if self.agent_base_url:
            kwargs["api_base"] = self.agent_base_url
            kwargs["api_key"] = self.agent_api_key

        try:
            return self.completion_fn(**kwargs)
        except EndpointUnreachableError:
            raise
        except (ConnectionError, TimeoutError, OSError) as exc:
            raise EndpointUnreachableError(
                f"Agent endpoint unreachable at {self.agent_base_url}: {exc}"
            ) from exc

    def _build_episode_metrics(self) -> EpisodeMetrics:
        agent_tokens = self._agent_prompt_tokens + self._agent_completion_tokens
        updater_tokens = self._updater_prompt_tokens + self._updater_completion_tokens
        return EpisodeMetrics(
            agent_prompt_tokens=self._agent_prompt_tokens,
            agent_completion_tokens=self._agent_completion_tokens,
            updater_prompt_tokens=self._updater_prompt_tokens,
            updater_completion_tokens=self._updater_completion_tokens,
            agent_tokens=agent_tokens,
            updater_tokens=updater_tokens,
            total_tokens=agent_tokens + updater_tokens,
            tool_calls=list(self._tool_calls),
            tool_call_count=len(self._tool_calls),
            turn_count=self._turn_count,
        )

    def solve(
        self,
        env: Env,
        task_index: Optional[int] = None,
        max_num_steps: int = 30,
    ) -> SolveResult:
        """Run one episode while recording exact token usage and tool logs."""
        self._reset_counters()
        total_cost = 0.0

        env_reset_res = env.reset(task_index=task_index)
        obs = env_reset_res.observation
        info = env_reset_res.info.model_dump()
        reward = 0.0

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.wiki},
            {"role": "user", "content": obs},
        ]
        self.reset_episode_state(obs)
        self.on_user_message(obs, messages)

        for step in range(max_num_steps):
            context_messages = self.build_context_messages(messages)
            res = self._call_agent_model(context_messages)

            prompt_toks, completion_toks = extract_usage_tokens(res)
            self._agent_prompt_tokens += prompt_toks
            self._agent_completion_tokens += completion_toks
            self._turn_count += 1

            raw_message = res.choices[0].message
            next_message = (
                raw_message.model_dump()
                if hasattr(raw_message, "model_dump")
                else dict(raw_message)
            )
            hidden_params = getattr(res, "_hidden_params", None) or {}
            total_cost += hidden_params.get("response_cost") or 0.0

            action = message_to_action(next_message)
            env_response = env.step(action)
            reward = env_response.reward
            info = {**info, **env_response.info.model_dump()}

            if action.name != RESPOND_ACTION_NAME:
                next_message["tool_calls"] = next_message["tool_calls"][:1]
                tool_call = next_message["tool_calls"][0]
                messages.extend(
                    [
                        next_message,
                        {
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "name": tool_call["function"]["name"],
                            "content": env_response.observation,
                        },
                    ]
                )
                self._tool_calls.append(
                    ToolCallRecord(
                        step=step,
                        name=action.name,
                        arguments=action.kwargs,
                        result=env_response.observation,
                    )
                )
                self.on_tool_result(
                    action.name,
                    action.kwargs,
                    env_response.observation,
                    messages,
                )
            else:
                messages.extend(
                    [
                        next_message,
                        {"role": "user", "content": env_response.observation},
                    ]
                )
                if not env_response.done:
                    self.on_user_message(env_response.observation, messages)

            if env_response.done:
                break

        metrics = self._build_episode_metrics()
        self.last_metrics = metrics
        info["metrics"] = metrics.model_dump()

        return SolveResult(
            reward=reward,
            info=info,
            messages=messages,
            total_cost=total_cost,
        )
