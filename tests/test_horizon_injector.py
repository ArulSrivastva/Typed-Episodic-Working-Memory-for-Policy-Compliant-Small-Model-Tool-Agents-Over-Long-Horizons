"""Offline unit tests for horizon_injector.py, api_smoke_test profile, and analyze_results.py."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import pytest

from scripts.analyze_results import analyze_results
from src.agents.wrapper import load_protocol_profile
from src.stress_test.horizon_injector import (
    HorizonStressEnvWrapper,
    bucket_by_oracle_complexity,
    generate_distractor_sequence,
)


class _RespondAction:
    def __init__(self, content: str = "ok") -> None:
        self.name = "respond"
        self.kwargs = {"content": content}


class _FakeUserEnv:
    def __init__(self, real_replies: List[str]) -> None:
        self.real_replies = real_replies
        self.idx = 0
        self.tools_info: List[Any] = []
        self.wiki = "wiki"

    def reset(self, task_index: int | None = None) -> SimpleNamespace:
        self.idx = 0
        return SimpleNamespace(
            observation=self.real_replies[0],
            info=SimpleNamespace(task_index=task_index),
        )

    def step(self, action: Any) -> SimpleNamespace:
        self.idx += 1
        if self.idx >= len(self.real_replies):
            return SimpleNamespace(
                observation="Done!",
                reward=1.0,
                done=True,
                info=SimpleNamespace(step=self.idx),
            )
        return SimpleNamespace(
            observation=self.real_replies[self.idx],
            reward=0.0,
            done=False,
            info=SimpleNamespace(step=self.idx),
        )


def test_bucket_by_oracle_complexity() -> None:
    trajs = [
        {"task_id": 0},
        {"task_id": 1},
        {"task_id": 2},
        {"task_id": 3},
        {"task_id": 4},
        {"task_id": 5},
    ]
    oracle_counts = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 8}
    buckets = bucket_by_oracle_complexity(trajs, oracle_counts)
    assert [t["task_id"] for t in buckets["short_1_2"]] == [0, 1]
    assert [t["task_id"] for t in buckets["medium_3_4"]] == [2, 3]
    assert [t["task_id"] for t in buckets["long_5_plus"]] == [4, 5]


def test_horizon_wrapper_injects_exact_distractors_then_resumes() -> None:
    real_replies = ["REAL_TURN_1", "REAL_TURN_2", "REAL_TURN_3"]
    env = _FakeUserEnv(real_replies)
    wrapper = HorizonStressEnvWrapper(
        env=env,
        domain="retail",
        target_horizon_L=10,
        seed=42,
        task_id=7,
        inject_after_turn=2,
        num_distractor_turns=3,
    )

    observations = [wrapper.reset(task_index=7).observation]
    done = False
    while not done:
        res = wrapper.step(_RespondAction("agent reply"))
        observations.append(res.observation)
        done = res.done

    # Turn 1 and Turn 2 are real user turns.
    assert observations[0] == "REAL_TURN_1"
    assert observations[1] == "REAL_TURN_2"
    # Next 3 turns are exact injected read-only distractor prompts.
    assert observations[2:5] == wrapper.distractor_prompts
    # Then control resumes seamlessly to the real user simulator.
    assert observations[5] == "REAL_TURN_3"
    assert observations[6] == "Done!"

    meta = wrapper.get_horizon_metadata()
    assert meta["target_horizon_L"] == 10
    assert meta["injected_distractor_turns"] == 3
    assert meta["realized_turns"] == 7


def test_identical_seed_produces_identical_distractors() -> None:
    seq_a = generate_distractor_sequence("airline", num_turns=12, seed=42, task_id=5)
    seq_b = generate_distractor_sequence("airline", num_turns=12, seed=42, task_id=5)
    seq_diff = generate_distractor_sequence("airline", num_turns=12, seed=43, task_id=5)
    assert seq_a == seq_b
    assert seq_a != seq_diff
    assert len(seq_a) == 12


def test_api_smoke_test_profile_loads_with_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEWM_AGENT_BASE_URL", "https://agent.example.org/v1")
    monkeypatch.setenv("TEWM_AGENT_API_KEY", "sk-agent-test")
    monkeypatch.setenv("TEWM_USER_BASE_URL", "https://user.example.org/v1")
    monkeypatch.setenv("TEWM_USER_API_KEY", "sk-user-test")

    profile = load_protocol_profile(profile_name="api_smoke_test")
    assert profile["official_results_allowed"] is False
    assert profile["agent"]["base_url"] == "https://agent.example.org/v1"
    assert profile["agent"]["api_key"] == "sk-agent-test"
    assert profile["updater"]["base_url"] == "https://agent.example.org/v1"
    assert profile["user_simulator"]["base_url"] == "https://user.example.org/v1"
    assert profile["user_simulator"]["api_key"] == "sk-user-test"


def test_analyze_results_writes_json_and_latex(tmp_path: Path) -> None:
    for method, successes, toks in [
        ("full_history", [True, False, False, False, False, False], 1200),
        ("tewm", [True, True, True, True, True, False], 700),
    ]:
        run_dir = tmp_path / method
        run_dir.mkdir(parents=True)
        lines = []
        for tid, ok in enumerate(successes):
            rec = {
                "task_id": tid,
                "trial": 0,
                "seed": 42,
                "method": method,
                "domain": "retail",
                "success": ok,
                "reward": 1.0 if ok else 0.0,
                "total_tokens": toks,
                "agent_tokens": toks - 100 if method == "tewm" else toks,
                "updater_tokens": 100 if method == "tewm" else 0,
                "agent_prompt_tokens": toks - 120 if method == "tewm" else toks - 20,
                "agent_completion_tokens": 20,
                "updater_prompt_tokens": 80 if method == "tewm" else 0,
                "updater_completion_tokens": 20 if method == "tewm" else 0,
                "tool_calls": [
                    {
                        "step": 0,
                        "name": "get_order_details",
                        "arguments": {"order_id": "#W1"},
                        "result": "{}",
                    }
                ]
                if method == "full_history"
                else [
                    {
                        "step": 0,
                        "name": "find_user_id_by_email",
                        "arguments": {"email": "a@b.com"},
                        "result": "u1",
                    }
                ],
                "tool_call_count": 1,
                "turn_count": 2,
                "messages": [],
                "cli_command": "python scripts/run_experiment.py",
            }
            lines.append(json.dumps(rec))
        (run_dir / "trajectories.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = analyze_results(
        results_dir=tmp_path,
        baseline_method="full_history",
        oracle_counts_override={0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6},
    )
    assert (tmp_path / "summary_report.json").is_file()
    latex_text = (tmp_path / "summary_table.tex").read_text(encoding="utf-8")
    assert r"\begin{table}" in latex_text
    assert "tewm" in latex_text
    assert "tewm_vs_full_history" in report["paired_comparisons"]
    assert report["complexity_buckets"]["tewm"] == {
        "short_1_2": 2,
        "medium_3_4": 2,
        "long_5_plus": 2,
    }
    assert "| Method |" in report["markdown_table"]
