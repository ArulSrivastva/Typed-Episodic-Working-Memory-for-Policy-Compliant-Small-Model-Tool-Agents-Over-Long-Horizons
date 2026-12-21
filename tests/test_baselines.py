"""Offline unit tests for the four fair baseline agents in src/agents/baselines.py.

Uses mocked completions and fake tau-bench environments ONLY inside tests/.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from scripts.run_experiment import build_agent, parse_args
from src.agents.baselines import (
    FullHistoryAgent,
    MemGPTPagingAgent,
    SlidingWindowAgent,
    SummaryEveryKAgent,
    group_atomic_turns,
)
from src.agents.wrapper import load_protocol_profile


class _DummyInfo:
    def __init__(self, data: Dict[str, Any]) -> None:
        self._data = data

    def model_dump(self) -> Dict[str, Any]:
        return dict(self._data)


class _DummyEnv:
    def __init__(self, initial_obs: str = "Hi, check order #W100.") -> None:
        self.initial_obs = initial_obs
        self.tools_info: List[Dict[str, Any]] = [
            {
                "type": "function",
                "function": {"name": "get_order_details", "parameters": {"type": "object"}},
            }
        ]
        self.wiki = "PINNED RETAIL POLICY"
        self.env_actions: List[str] = []
        self._step = 0

    def reset(self, task_index: int | None = None) -> SimpleNamespace:
        self.env_actions = []
        self._step = 0
        return SimpleNamespace(
            observation=self.initial_obs,
            info=_DummyInfo({"task_index": task_index}),
        )

    def step(self, action: Any) -> SimpleNamespace:
        self.env_actions.append(action.name)
        self._step += 1
        if action.name == "get_order_details":
            return SimpleNamespace(
                observation=json.dumps({"order_id": "#W100", "status": "pending"}),
                reward=0.0,
                done=False,
                info=_DummyInfo({"step": self._step}),
            )
        if self._step < 6:
            return SimpleNamespace(
                observation=f"Follow-up turn {self._step}",
                reward=0.0,
                done=False,
                info=_DummyInfo({"step": self._step}),
            )
        return SimpleNamespace(
            observation="Done, thanks!",
            reward=1.0,
            done=True,
            info=_DummyInfo({"step": self._step}),
        )


def _resp(
    content: str | None = None,
    tool_calls: List[Dict[str, Any]] | None = None,
    prompt_tokens: int = 20,
    completion_tokens: int = 10,
) -> SimpleNamespace:
    msg_dict: Dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "tool_calls": tool_calls,
    }

    class _Msg:
        content = msg_dict["content"]

        def model_dump(self) -> Dict[str, Any]:
            return dict(msg_dict)

    return SimpleNamespace(
        choices=[SimpleNamespace(message=_Msg())],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
        _hidden_params={"response_cost": 0.0},
    )


def _tool_call_msg(call_id: str, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


def _assert_no_orphaned_tools(messages: List[Dict[str, Any]]) -> None:
    """Assert every tool message is immediately preceded by its assistant tool_calls."""
    for idx, msg in enumerate(messages):
        if msg.get("role") == "tool":
            assert idx > 0
            prev = messages[idx - 1]
            assert prev.get("role") == "assistant"
            assert prev.get("tool_calls")


def test_group_atomic_turns_keeps_tool_pairs_together() -> None:
    dialogue = [
        {"role": "user", "content": "u1"},
        _tool_call_msg("c1", "get_order_details", {"order_id": "#W1"}),
        {"role": "tool", "tool_call_id": "c1", "name": "get_order_details", "content": "{}"},
        {"role": "assistant", "content": "ok"},
    ]
    groups = group_atomic_turns(dialogue)
    assert [len(g) for g in groups] == [1, 2, 1]


def test_sliding_window_pins_policy_and_never_orphans_tools() -> None:
    agent = SlidingWindowAgent(
        tools_info=[],
        wiki="PINNED RETAIL POLICY",
        model="Qwen/Qwen2.5-7B-Instruct",
        provider="openai",
        window_size=3,
    )
    history = [
        {"role": "system", "content": "PINNED RETAIL POLICY"},
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "reply 1"},
        {"role": "user", "content": "turn 2"},
        _tool_call_msg("c1", "get_order_details", {"order_id": "#W100"}),
        {"role": "tool", "tool_call_id": "c1", "name": "get_order_details", "content": "{}"},
        {"role": "user", "content": "turn 3"},
    ]
    for w in (1, 2, 3, 4, 8):
        agent.window_size = w
        ctx = agent.build_context_messages(history)
        assert ctx[0] == {"role": "system", "content": "PINNED RETAIL POLICY"}
        _assert_no_orphaned_tools(ctx)


def test_summary_every_k_triggers_and_logs_updater_tokens() -> None:
    summary_calls = 0

    def _completion(**kwargs: Any) -> SimpleNamespace:
        nonlocal summary_calls
        msgs = kwargs["messages"]
        # Summary calls omit tools and ask to summarize dialogue turns.
        if "tools" not in kwargs:
            summary_calls += 1
            return _resp(
                content="Summary: user asked about order #W100 (pending).",
                prompt_tokens=60,
                completion_tokens=15,
            )
        assert msgs[0]["content"] == "PINNED RETAIL POLICY"
        _assert_no_orphaned_tools(msgs)
        return _resp(
            content=f"Reply step {len(msgs)}",
            prompt_tokens=100,
            completion_tokens=20,
        )

    agent = SummaryEveryKAgent(
        tools_info=_DummyEnv().tools_info,
        wiki="PINNED RETAIL POLICY",
        model="Qwen/Qwen2.5-7B-Instruct",
        provider="openai",
        summary_interval=4,
        keep_recent_groups=2,
        completion_fn=_completion,
    )
    agent.solve(env=_DummyEnv(), task_index=0, max_num_steps=10)
    metrics = agent.last_metrics

    assert summary_calls >= 1
    assert metrics is not None
    assert metrics.updater_prompt_tokens == summary_calls * 60
    assert metrics.updater_completion_tokens == summary_calls * 15
    assert metrics.updater_tokens > 0
    assert metrics.total_tokens == metrics.agent_tokens + metrics.updater_tokens


def test_memgpt_executes_virtual_tools_locally_and_searches_archive() -> None:
    scripted = [
        _resp(tool_calls=[{"id": "v1", "type": "function", "function": {"name": "core_memory_replace", "arguments": json.dumps({"key": "order_id", "value": "#W100"})}}]),
        _resp(tool_calls=[{"id": "v2", "type": "function", "function": {"name": "archival_memory_insert", "arguments": json.dumps({"text": "User prefers gift card refunds for blue jackets"})}}]),
        _resp(tool_calls=[{"id": "v3", "type": "function", "function": {"name": "archival_memory_search", "arguments": json.dumps({"query": "gift card blue", "top_k": 2})}}]),
        _resp(tool_calls=[{"id": "d1", "type": "function", "function": {"name": "get_order_details", "arguments": json.dumps({"order_id": "#W100"})}}]),
        _resp(content="Your order #W100 is pending."),
    ]
    idx = 0
    seen_search_results: List[str] = []

    def _completion(**kwargs: Any) -> SimpleNamespace:
        nonlocal idx
        for m in kwargs["messages"]:
            if m.get("role") == "tool" and m.get("name") == "archival_memory_search":
                seen_search_results.append(m["content"])
        r = scripted[min(idx, len(scripted) - 1)]
        idx += 1
        return r

    env = _DummyEnv()
    agent = MemGPTPagingAgent(
        tools_info=env.tools_info,
        wiki="PINNED RETAIL POLICY",
        model="Qwen/Qwen2.5-7B-Instruct",
        provider="openai",
        working_window=6,
        max_paging_steps_per_turn=3,
        completion_fn=_completion,
    )
    res = agent.solve(env=env, task_index=0, max_num_steps=10)
    metrics = agent.last_metrics

    assert agent.core_memory == {"order_id": "#W100"}
    assert "core_memory_replace" not in env.env_actions
    assert "archival_memory_insert" not in env.env_actions
    assert "archival_memory_search" not in env.env_actions
    assert env.env_actions[0] == "get_order_details"

    # Search retrieved the archived preference note.
    assert seen_search_results
    parsed = json.loads(seen_search_results[0])
    assert parsed["results"]
    assert "blue jackets" in parsed["results"][0]["text"]

    # Domain tool_calls exclude virtual memory tools.
    assert metrics is not None
    assert [tc.name for tc in metrics.tool_calls] == ["get_order_details"]
    assert len(res.info["virtual_tool_calls"]) == 3
    assert metrics.total_tokens == metrics.agent_tokens + metrics.updater_tokens


def test_memgpt_enforces_max_paging_steps_per_turn() -> None:
    calls = 0
    tool_feedbacks: List[str] = []

    def _looping_completion(**kwargs: Any) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        for m in kwargs["messages"]:
            if m.get("role") == "tool":
                tool_feedbacks.append(m["content"])
        if calls <= 4:
            return _resp(
                tool_calls=[
                    {
                        "id": f"v{calls}",
                        "type": "function",
                        "function": {
                            "name": "core_memory_replace",
                            "arguments": json.dumps({"key": "k", "value": f"v{calls}"}),
                        },
                    }
                ]
            )
        return _resp(content="Stopping paging loop now.")

    env = _DummyEnv()
    agent = MemGPTPagingAgent(
        tools_info=env.tools_info,
        wiki="PINNED RETAIL POLICY",
        model="Qwen/Qwen2.5-7B-Instruct",
        provider="openai",
        max_paging_steps_per_turn=3,
        completion_fn=_looping_completion,
    )
    agent.solve(env=env, task_index=0, max_num_steps=10)
    assert any("limit_reached" in fb for fb in tool_feedbacks)


def test_run_experiment_factory_instantiates_all_four_methods() -> None:
    profile = load_protocol_profile(profile_name="local_dev_8gb")
    expected = {
        "full_history": FullHistoryAgent,
        "sliding_window": SlidingWindowAgent,
        "summary_every_k": SummaryEveryKAgent,
        "memgpt_paging": MemGPTPagingAgent,
    }
    for method, cls in expected.items():
        args = parse_args(
            [
                "--domain",
                "retail",
                "--method",
                method,
                "--window-size",
                "6",
                "--summary-interval",
                "3",
                "--output-dir",
                "results/test_tmp",
            ]
        )
        agent = build_agent(
            method=args.method,
            tools_info=[],
            wiki="policy",
            profile=profile,
            window_size=args.window_size,
            summary_interval=args.summary_interval,
        )
        assert isinstance(agent, cls)
    with pytest.raises(ValueError):
        build_agent("unknown_method", [], "policy", profile)
