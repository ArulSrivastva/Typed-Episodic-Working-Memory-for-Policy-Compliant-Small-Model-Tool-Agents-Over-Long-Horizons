"""Unit tests for InstrumentedToolCallingWrapper and scripts/run_experiment.py.

Uses mocked completion functions and fake tau-bench environments ONLY inside
tests/ to verify accounting invariants, strict schema validation, hook order,
and loud failure on unreachable endpoints.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from pydantic import ValidationError

from scripts.run_experiment import parse_args, run_experiment
from src.agents.wrapper import (
    EndpointUnreachableError,
    InstrumentedToolCallingWrapper,
    TrajectoryRecord,
    check_endpoint_health,
    load_protocol_profile,
)


class _DummyInfo:
    def __init__(self, data: Dict[str, Any]) -> None:
        self._data = data

    def model_dump(self) -> Dict[str, Any]:
        return dict(self._data)


class _DummyEnv:
    """Minimal fake tau-bench Env for isolated unit tests."""

    def __init__(self, initial_obs: str = "Hi, please cancel my order.") -> None:
        self.initial_obs = initial_obs
        self.tools_info: List[Dict[str, Any]] = [
            {
                "type": "function",
                "function": {"name": "get_order", "parameters": {"type": "object"}},
            }
        ]
        self.wiki = "Test retail policy."
        self.tasks = [0, 1, 2]
        self.step_count = 0

    def reset(self, task_index: int | None = None) -> SimpleNamespace:
        self.step_count = 0
        return SimpleNamespace(
            observation=self.initial_obs,
            info=_DummyInfo({"task_index": task_index}),
        )

    def step(self, action: Any) -> SimpleNamespace:
        self.step_count += 1
        if action.name == "get_order":
            return SimpleNamespace(
                observation='{"order_id": "#W123", "status": "pending"}',
                reward=0.0,
                done=False,
                info=_DummyInfo({"last_action": action.name}),
            )
        return SimpleNamespace(
            observation="Thanks, goodbye!",
            reward=1.0,
            done=True,
            info=_DummyInfo({"last_action": action.name}),
        )


def _fake_message_response(
    content: str | None = None,
    tool_calls: List[Dict[str, Any]] | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    cost: float = 0.0,
) -> SimpleNamespace:
    msg_dict: Dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "tool_calls": tool_calls,
    }

    class _Msg:
        def model_dump(self) -> Dict[str, Any]:
            return dict(msg_dict)

    return SimpleNamespace(
        choices=[SimpleNamespace(message=_Msg())],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
        _hidden_params={"response_cost": cost},
    )


def _make_scripted_completion(captured_calls: List[Dict[str, Any]]):
    responses = [
        _fake_message_response(
            content=None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_order",
                        "arguments": json.dumps({"order_id": "#W123"}),
                    },
                }
            ],
            prompt_tokens=100,
            completion_tokens=20,
        ),
        _fake_message_response(
            content="Your order #W123 is pending.",
            tool_calls=None,
            prompt_tokens=150,
            completion_tokens=15,
        ),
    ]

    def _completion(**kwargs: Any) -> SimpleNamespace:
        captured_calls.append(kwargs)
        return responses[len(captured_calls) - 1]

    return _completion


def test_wrapper_token_accounting_and_routing() -> None:
    """total_tokens must equal agent_tokens + updater_tokens and route api_base."""
    captured_calls: List[Dict[str, Any]] = []
    wrapper = InstrumentedToolCallingWrapper(
        tools_info=_DummyEnv().tools_info,
        wiki="Test policy",
        model="Qwen/Qwen2.5-7B-Instruct",
        provider="openai",
        temperature=0.0,
        agent_base_url="http://localhost:8000/v1",
        agent_api_key="EMPTY",
        user_sim_base_url="http://localhost:8001/v1",
        completion_fn=_make_scripted_completion(captured_calls),
    )

    result = wrapper.solve(env=_DummyEnv(), task_index=0, max_num_steps=10)
    metrics = wrapper.last_metrics

    assert result.reward == 1.0
    assert metrics is not None
    assert metrics.agent_prompt_tokens == 250
    assert metrics.agent_completion_tokens == 35
    assert metrics.agent_tokens == 285
    assert metrics.updater_tokens == 0
    assert metrics.total_tokens == metrics.agent_tokens + metrics.updater_tokens
    assert metrics.tool_call_count == 1
    assert metrics.tool_calls[0].name == "get_order"
    assert metrics.turn_count == 2
    assert all(call["api_base"] == "http://localhost:8000/v1" for call in captured_calls)


def test_wrapper_hooks_and_updater_token_sum() -> None:
    """Subclass hooks should fire in order and updater tokens add cleanly."""
    events: List[str] = []

    class _HookedWrapper(InstrumentedToolCallingWrapper):
        def reset_episode_state(self, initial_user_message: str) -> None:
            events.append(f"reset:{initial_user_message}")

        def on_user_message(self, content: str, messages: List[Dict[str, Any]]) -> None:
            events.append(f"user:{len(messages)}")

        def on_tool_result(
            self,
            tool_name: str,
            tool_args: Dict[str, Any],
            observation: str,
            messages: List[Dict[str, Any]],
        ) -> None:
            events.append(f"tool:{tool_name}")
            self.record_updater_tokens(prompt_tokens=40, completion_tokens=12)

        def build_context_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            events.append(f"build:{len(messages)}")
            return messages

    captured_calls: List[Dict[str, Any]] = []
    wrapper = _HookedWrapper(
        tools_info=_DummyEnv().tools_info,
        wiki="Test policy",
        model="Qwen/Qwen2.5-7B-Instruct",
        provider="openai",
        completion_fn=_make_scripted_completion(captured_calls),
    )
    wrapper.solve(env=_DummyEnv(), task_index=1, max_num_steps=10)
    metrics = wrapper.last_metrics

    assert metrics is not None
    assert metrics.updater_prompt_tokens == 40
    assert metrics.updater_completion_tokens == 12
    assert metrics.updater_tokens == 52
    assert metrics.total_tokens == 285 + 52
    assert events[0].startswith("reset:")
    assert "user:2" in events
    assert "tool:get_order" in events
    assert any(event.startswith("build:") for event in events)


def test_trajectory_record_rejects_bad_token_sum_and_extra_fields() -> None:
    """Strict Pydantic schema must reject corrupted sums and unknown keys."""
    valid_payload = {
        "task_id": 0,
        "trial": 0,
        "seed": 42,
        "method": "full_history",
        "domain": "retail",
        "success": True,
        "reward": 1.0,
        "total_tokens": 30,
        "agent_tokens": 20,
        "updater_tokens": 10,
        "agent_prompt_tokens": 15,
        "agent_completion_tokens": 5,
        "updater_prompt_tokens": 7,
        "updater_completion_tokens": 3,
        "tool_calls": [],
        "tool_call_count": 0,
        "turn_count": 1,
        "messages": [],
        "cli_command": "python scripts/run_experiment.py",
    }
    record = TrajectoryRecord.model_validate(valid_payload)
    assert record.total_tokens == record.agent_tokens + record.updater_tokens

    bad_sum = dict(valid_payload, total_tokens=999)
    with pytest.raises(ValidationError):
        TrajectoryRecord.model_validate(bad_sum)

    extra_field = dict(valid_payload, unexpected_key="nope")
    with pytest.raises(ValidationError):
        TrajectoryRecord.model_validate(extra_field)


def test_unreachable_endpoint_raises_runtime_error() -> None:
    """Unreachable endpoints must fail loudly instead of returning mock outputs."""
    with pytest.raises(EndpointUnreachableError):
        check_endpoint_health("http://127.0.0.1:59999/v1", timeout=0.5)

    def _failing_completion(**kwargs: Any) -> Any:
        raise ConnectionError("connection refused")

    wrapper = InstrumentedToolCallingWrapper(
        tools_info=_DummyEnv().tools_info,
        wiki="Test policy",
        model="Qwen/Qwen2.5-7B-Instruct",
        provider="openai",
        agent_base_url="http://127.0.0.1:59999/v1",
        completion_fn=_failing_completion,
    )
    with pytest.raises(EndpointUnreachableError):
        wrapper.solve(env=_DummyEnv(), task_index=0)


def test_run_experiment_writes_valid_jsonl_and_metadata(tmp_path: Path) -> None:
    """Runner should persist validated trajectories.jsonl and run_metadata.json."""
    out_dir = tmp_path / "run_out"
    args = parse_args(
        [
            "--profile",
            "local_dev_8gb",
            "--domain",
            "retail",
            "--method",
            "full_history",
            "--task-ids",
            "0",
            "--trials",
            "1",
            "--seed",
            "42",
            "--output-dir",
            str(out_dir),
        ]
    )

    captured_calls: List[Dict[str, Any]] = []
    traj_path = run_experiment(
        args=args,
        cli_command="python scripts/run_experiment.py --domain retail --task-ids 0",
        env_factory=lambda *a, **kw: _DummyEnv(),
        completion_fn=_make_scripted_completion(captured_calls),
        health_check_fn=lambda base_url, api_key="EMPTY": {"data": []},
    )

    assert traj_path == out_dir / "trajectories.jsonl"
    lines = traj_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1

    record = TrajectoryRecord.model_validate_json(lines[0])
    assert record.task_id == 0
    assert record.success is True
    assert record.total_tokens == record.agent_tokens + record.updater_tokens
    assert record.cli_command == "python scripts/run_experiment.py --domain retail --task-ids 0"

    metadata = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["profile"] == "local_dev_8gb"
    assert metadata["domain"] == "retail"
    assert metadata["method"] == "full_history"
    assert "git_commit" in metadata
    assert "timestamp" in metadata


def test_run_experiment_fails_loudly_when_health_check_fails(tmp_path: Path) -> None:
    """Runner must abort immediately when a configured vLLM server is unreachable."""
    args = parse_args(
        [
            "--profile",
            "prod_ag2_fixed",
            "--domain",
            "airline",
            "--task-ids",
            "0",
            "--output-dir",
            str(tmp_path / "fail_out"),
        ]
    )

    def _unreachable(base_url: str, api_key: str = "EMPTY") -> Dict[str, Any]:
        raise EndpointUnreachableError(f"down: {base_url}")

    with pytest.raises(EndpointUnreachableError):
        run_experiment(
            args=args,
            cli_command="python scripts/run_experiment.py --domain airline",
            health_check_fn=_unreachable,
        )


def test_load_protocol_profile_reads_both_profiles() -> None:
    """Both prod_ag2_fixed and local_dev_8gb profiles should load cleanly."""
    prod = load_protocol_profile(profile_name="prod_ag2_fixed")
    local = load_protocol_profile(profile_name="local_dev_8gb")
    assert prod["agent"]["base_url"] == "http://localhost:8000/v1"
    assert prod["user_simulator"]["base_url"] == "http://localhost:8001/v1"
    assert prod["official_results_allowed"] is True
    assert local["official_results_allowed"] is False
