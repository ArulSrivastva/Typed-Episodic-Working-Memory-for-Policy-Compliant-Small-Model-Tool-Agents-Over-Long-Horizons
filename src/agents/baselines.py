"""Four fair baseline wrappers inheriting from InstrumentedToolCallingWrapper.

Implements:
- ``FullHistoryAgent``: unmodified full-history baseline.
- ``SlidingWindowAgent``: pinned system prompt + atomic turn-group windowing.
- ``SummaryEveryKAgent``: pinned system prompt + periodic running summary
  (logging summary tokens into ``updater_tokens``).
- ``MemGPTPagingAgent``: pinned system prompt + mutable ``core_memory`` +
  local ``archival_memory`` paging tools intercepted before ``env.step()``.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from tau_bench.agents.tool_calling_agent import message_to_action
from tau_bench.envs.base import Env
from tau_bench.types import RESPOND_ACTION_NAME, SolveResult

from src.agents.wrapper import (
    EndpointUnreachableError,
    InstrumentedToolCallingWrapper,
    ToolCallRecord,
    extract_usage_tokens,
)

VIRTUAL_MEMORY_TOOL_NAMES: Set[str] = {
    "core_memory_replace",
    "archival_memory_insert",
    "archival_memory_search",
}


def group_atomic_turns(messages: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group non-system messages so tool calls never separate from tool results."""
    groups: List[List[Dict[str, Any]]] = []
    idx = 0
    n = len(messages)
    while idx < n:
        msg = messages[idx]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            group = [msg]
            idx += 1
            while idx < n and messages[idx].get("role") == "tool":
                group.append(messages[idx])
                idx += 1
            groups.append(group)
        else:
            groups.append([msg])
            idx += 1
    return groups


def _slice_recent_atomic(
    dialogue_messages: List[Dict[str, Any]],
    max_messages: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split dialogue messages into ``(evicted, kept)`` on atomic turn boundaries."""
    groups = group_atomic_turns(dialogue_messages)
    if not groups:
        return ([], [])

    kept_groups: List[List[Dict[str, Any]]] = []
    kept_count = 0
    for group in reversed(groups):
        if kept_groups and kept_count + len(group) > max_messages:
            break
        kept_groups.append(group)
        kept_count += len(group)

    kept_groups.reverse()
    split_idx = len(groups) - len(kept_groups)
    evicted = [m for grp in groups[:split_idx] for m in grp]
    kept = [m for grp in kept_groups for m in grp]
    return (evicted, kept)


def _format_messages_for_summary(messages: List[Dict[str, Any]]) -> str:
    """Render evicted messages cleanly for the summarization prompt."""
    lines: List[str] = []
    for msg in messages:
        role = msg.get("role", "unknown").upper()
        content = msg.get("content") or ""
        if msg.get("tool_calls"):
            names = [
                (tc.get("function") or {}).get("name", "?")
                for tc in msg["tool_calls"]
            ]
            lines.append(f"{role} [TOOL_CALL {','.join(names)}]: {content}")
        elif role == "TOOL":
            lines.append(f"TOOL ({msg.get('name', '')}): {content}")
        else:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _tokenize_keywords(text: str) -> Set[str]:
    """Lightweight lowercase alphanumeric tokenizer for archival search."""
    return set(re.findall(r"[a-z0-9_#]+", text.lower()))


def _build_memgpt_tools() -> List[Dict[str, Any]]:
    """Return OpenAI tool schemas for the three virtual memory tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": "core_memory_replace",
                "description": "Store or replace a concise key-value fact in core working memory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string", "description": "Short memory slot name."},
                        "value": {"type": "string", "description": "Updated fact value."},
                    },
                    "required": ["key", "value"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "archival_memory_insert",
                "description": "Insert a note into searchable archival memory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Note text to archive."},
                    },
                    "required": ["text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "archival_memory_search",
                "description": "Search archival memory using keyword overlap.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Keywords to search for."},
                        "top_k": {"type": "integer", "description": "Maximum results to return.", "default": 3},
                    },
                    "required": ["query"],
                },
            },
        },
    ]


class FullHistoryAgent(InstrumentedToolCallingWrapper):
    """Unmodified official baseline passing the complete conversation history."""


class SlidingWindowAgent(InstrumentedToolCallingWrapper):
    """Pins the system policy prompt and keeps the last W dialogue messages."""

    def __init__(
        self,
        *args: Any,
        window_size: int = 8,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.window_size = int(window_size)

    def build_context_messages(
        self,
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not messages:
            return []
        system_msg = messages[0]
        dialogue = messages[1:]
        _, kept = _slice_recent_atomic(dialogue, self.window_size)
        return [system_msg, *kept]


class SummaryEveryKAgent(InstrumentedToolCallingWrapper):
    """Pins policy prompt and updates a running summary every k dialogue turns."""

    def __init__(
        self,
        *args: Any,
        summary_interval: int = 4,
        keep_recent_groups: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if summary_interval < 1:
            raise ValueError(f"summary_interval must be >= 1, got {summary_interval}")
        if keep_recent_groups < 1:
            raise ValueError(f"keep_recent_groups must be >= 1, got {keep_recent_groups}")
        self.summary_interval = int(summary_interval)
        self.keep_recent_groups = int(keep_recent_groups)
        self._running_summary = ""
        self._summarized_group_count = 0
        self._turn_events = 0

    def reset_episode_state(self, initial_user_message: str) -> None:
        _ = initial_user_message
        self._running_summary = ""
        self._summarized_group_count = 0
        self._turn_events = 0

    def on_user_message(self, content: str, messages: List[Dict[str, Any]]) -> None:
        _ = content
        self._turn_events += 1
        self._maybe_summarize(messages)

    def on_tool_result(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        observation: str,
        messages: List[Dict[str, Any]],
    ) -> None:
        _ = (tool_name, tool_args, observation)
        self._turn_events += 1
        self._maybe_summarize(messages)

    def _maybe_summarize(self, messages: List[Dict[str, Any]]) -> None:
        if self._turn_events < self.summary_interval or (
            self._turn_events % self.summary_interval != 0
        ):
            return
        groups = group_atomic_turns(messages[1:])
        cutoff = len(groups) - self.keep_recent_groups
        if cutoff <= self._summarized_group_count:
            return

        to_summarize_groups = groups[self._summarized_group_count : cutoff]
        new_msgs = [m for grp in to_summarize_groups for m in grp]
        summary_text = self._call_summary_model(self._running_summary, new_msgs)
        self._running_summary = summary_text
        self._summarized_group_count = cutoff

    def _call_summary_model(
        self,
        previous_summary: str,
        new_messages: List[Dict[str, Any]],
    ) -> str:
        """Invoke the agent model to update the running summary and log tokens."""
        formatted = _format_messages_for_summary(new_messages)
        prompt_messages = [
            {
                "role": "system",
                "content": (
                    "Summarize key user facts, entity IDs, tool outcomes, and open "
                    "requests concisely in plain text. Preserve exact IDs and numbers."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Previous summary:\n{previous_summary or '(none)'}\n\n"
                    f"New dialogue turns to fold in:\n{formatted}"
                ),
            },
        ]
        kwargs: Dict[str, Any] = {
            "messages": prompt_messages,
            "model": self.model,
            "custom_llm_provider": self.provider,
            "temperature": 0.0,
        }
        if self.agent_base_url:
            kwargs["api_base"] = self.agent_base_url
            kwargs["api_key"] = self.agent_api_key

        try:
            res = self.completion_fn(**kwargs)
        except EndpointUnreachableError:
            raise
        except (ConnectionError, TimeoutError, OSError) as exc:
            raise EndpointUnreachableError(
                f"Summary endpoint unreachable at {self.agent_base_url}: {exc}"
            ) from exc

        prompt_toks, completion_toks = extract_usage_tokens(res)
        self.record_updater_tokens(prompt_toks, completion_toks)
        content = res.choices[0].message.content
        return (content or "").strip()

    def build_context_messages(
        self,
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not messages:
            return []
        system_msg = messages[0]
        groups = group_atomic_turns(messages[1:])
        recent_groups = groups[self._summarized_group_count :]
        recent_msgs = [m for grp in recent_groups for m in grp]
        if self._running_summary:
            summary_msg = {
                "role": "system",
                "content": f"Running conversation summary:\n{self._running_summary}",
            }
            return [system_msg, summary_msg, *recent_msgs]
        return [system_msg, *recent_msgs]


class MemGPTPagingAgent(InstrumentedToolCallingWrapper):
    """Provides mutable core memory and searchable archival memory tools locally."""

    def __init__(
        self,
        *args: Any,
        working_window: int = 6,
        max_paging_steps_per_turn: int = 3,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if working_window < 1:
            raise ValueError(f"working_window must be >= 1, got {working_window}")
        if max_paging_steps_per_turn < 1:
            raise ValueError(
                f"max_paging_steps_per_turn must be >= 1, got {max_paging_steps_per_turn}"
            )
        self.working_window = int(working_window)
        self.max_paging_steps_per_turn = int(max_paging_steps_per_turn)
        self.tools_info = list(self.tools_info) + _build_memgpt_tools()
        self.core_memory: Dict[str, str] = {}
        self.archival_memory: List[str] = []
        self._archived_group_count = 0
        self.virtual_tool_calls: List[Dict[str, Any]] = []

    def reset_episode_state(self, initial_user_message: str) -> None:
        _ = initial_user_message
        self.core_memory = {}
        self.archival_memory = []
        self._archived_group_count = 0
        self.virtual_tool_calls = []

    def _archive_evicted(self, dialogue: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Auto-archive newly evicted atomic turn groups and return kept messages."""
        groups = group_atomic_turns(dialogue)
        kept_groups: List[List[Dict[str, Any]]] = []
        kept_count = 0
        for group in reversed(groups):
            if kept_groups and kept_count + len(group) > self.working_window:
                break
            kept_groups.append(group)
            kept_count += len(group)
        kept_groups.reverse()
        cutoff = len(groups) - len(kept_groups)
        if cutoff > self._archived_group_count:
            for grp in groups[self._archived_group_count : cutoff]:
                entry = _format_messages_for_summary(grp)
                if entry.strip():
                    self.archival_memory.append(entry)
            self._archived_group_count = cutoff
        return [m for grp in kept_groups for m in grp]

    def _render_core_memory(self) -> str:
        if not self.core_memory:
            return "(empty)"
        return "\n".join(f"- {k}: {v}" for k, v in sorted(self.core_memory.items()))

    def build_context_messages(
        self,
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not messages:
            return []
        system_msg = messages[0]
        kept = self._archive_evicted(messages[1:])
        core_msg = {
            "role": "system",
            "content": (
                f"Core memory:\n{self._render_core_memory()}\n"
                f"Archival memory entries: {len(self.archival_memory)}"
            ),
        }
        return [system_msg, core_msg, *kept]

    def _execute_virtual_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        """Execute a virtual memory tool locally without touching tau-bench Env."""
        if name == "core_memory_replace":
            key = str(arguments.get("key", "")).strip()
            value = str(arguments.get("value", ""))
            if not key:
                return json.dumps({"status": "error", "message": "key must be non-empty"})
            self.core_memory[key] = value
            return json.dumps({"status": "ok", "key": key, "value": value})

        if name == "archival_memory_insert":
            text = str(arguments.get("text", "")).strip()
            if not text:
                return json.dumps({"status": "error", "message": "text must be non-empty"})
            self.archival_memory.append(text)
            return json.dumps({"status": "ok", "index": len(self.archival_memory) - 1})

        if name == "archival_memory_search":
            query = str(arguments.get("query", ""))
            top_k = max(1, int(arguments.get("top_k", 3)))
            q_tokens = _tokenize_keywords(query)
            scored: List[Tuple[int, int, str]] = []
            for idx, entry in enumerate(self.archival_memory):
                overlap = len(q_tokens & _tokenize_keywords(entry))
                if overlap > 0:
                    scored.append((overlap, idx, entry))
            scored.sort(key=lambda item: (-item[0], -item[1]))
            hits = [
                {"index": idx, "score": score, "text": text}
                for score, idx, text in scored[:top_k]
            ]
            return json.dumps({"status": "ok", "results": hits})

        return json.dumps({"status": "error", "message": f"Unknown virtual tool: {name}"})

    def solve(
        self,
        env: Env,
        task_index: Optional[int] = None,
        max_num_steps: int = 30,
    ) -> SolveResult:
        """Run episode while intercepting virtual memory tools locally."""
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

        consecutive_paging = 0
        domain_step = 0

        for _ in range(max_num_steps * (self.max_paging_steps_per_turn + 1)):
            if domain_step >= max_num_steps:
                break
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

            if action.name in VIRTUAL_MEMORY_TOOL_NAMES:
                next_message["tool_calls"] = next_message["tool_calls"][:1]
                tool_call = next_message["tool_calls"][0]
                if consecutive_paging >= self.max_paging_steps_per_turn:
                    obs_text = json.dumps(
                        {
                            "status": "limit_reached",
                            "message": (
                                f"Reached max_paging_steps_per_turn={self.max_paging_steps_per_turn}. "
                                "Respond to the user or call a domain tool now."
                            ),
                        }
                    )
                else:
                    obs_text = self._execute_virtual_tool(action.name, action.kwargs)
                consecutive_paging += 1
                self.virtual_tool_calls.append(
                    {
                        "name": action.name,
                        "arguments": action.kwargs,
                        "result": obs_text,
                    }
                )
                messages.extend(
                    [
                        next_message,
                        {
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "name": tool_call["function"]["name"],
                            "content": obs_text,
                        },
                    ]
                )
                continue

            consecutive_paging = 0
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
                        step=domain_step,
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

            domain_step += 1
            if env_response.done:
                break

        metrics = self._build_episode_metrics()
        self.last_metrics = metrics
        info["metrics"] = metrics.model_dump()
        info["virtual_tool_calls"] = list(self.virtual_tool_calls)

        return SolveResult(
            reward=reward,
            info=info,
            messages=messages,
            total_cost=total_cost,
        )
