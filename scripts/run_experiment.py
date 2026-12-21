"""Run tau-bench experiments using instrumented AG2/TEWM wrappers.

Usage example:
    python scripts/run_experiment.py \
        --profile local_dev_8gb \
        --domain retail \
        --method full_history \
        --task-ids 0 1 2 \
        --trials 1 \
        --seed 42 \
        --output-dir results/smoke_retail
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from litellm import completion as litellm_completion

# Ensure repository root is importable when invoked as a script.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agents.baselines import (  # noqa: E402
    FullHistoryAgent,
    MemGPTPagingAgent,
    SlidingWindowAgent,
    SummaryEveryKAgent,
)
from src.agents.typed_memory_agent import TEWMAgent, VALID_ABLATIONS  # noqa: E402
from src.agents.wrapper import (  # noqa: E402
    EndpointUnreachableError,
    InstrumentedToolCallingWrapper,
    TrajectoryRecord,
    check_endpoint_health,
    load_protocol_profile,
)
from src.stress_test.horizon_injector import (  # noqa: E402
    VALID_TARGET_HORIZONS,
    HorizonStressEnvWrapper,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the experiment runner."""
    parser = argparse.ArgumentParser(
        description="Run tau-bench episodes and log strict trajectories.jsonl records."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Profile name in configs/protocol.yaml (default: file default_profile).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "protocol.yaml"),
        help="Path to protocol YAML configuration.",
    )
    parser.add_argument(
        "--domain",
        type=str,
        required=True,
        choices=["retail", "airline"],
        help="tau-bench evaluation domain.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="full_history",
        choices=["full_history", "sliding_window", "summary_every_k", "memgpt_paging", "tewm"],
        help="Agent memory method.",
    )
    parser.add_argument(
        "--ablation",
        type=str,
        default="none",
        choices=sorted(VALID_ABLATIONS),
        help="Ablation mode for TEWM (default: none).",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=8,
        help="Dialogue message window size for sliding_window (default: 8).",
    )
    parser.add_argument(
        "--summary-interval",
        type=int,
        default=4,
        help="Turn interval for summary_every_k (default: 4).",
    )
    parser.add_argument(
        "--task-ids",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit list of task IDs (e.g., --task-ids 0 1 2).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Number of trials per task (defaults to profile benchmark.num_trials).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (defaults to first seed in profile benchmark.seeds).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory where trajectories.jsonl and run_metadata.json are written.",
    )
    parser.add_argument(
        "--max-num-steps",
        type=int,
        default=30,
        help="Maximum interaction steps per episode.",
    )
    parser.add_argument(
        "--target-horizon",
        type=int,
        default=None,
        choices=list(VALID_TARGET_HORIZONS),
        help="Optional synthetic horizon length L in {10, 20, 30, 40}.",
    )
    return parser.parse_args(argv)


def get_git_commit_hash() -> str:
    """Return the current HEAD commit hash, or 'unknown' if unavailable."""
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return output.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def verify_profile_endpoints(
    profile: Dict[str, Any],
    health_check_fn: Callable[..., Dict[str, Any]] = check_endpoint_health,
) -> None:
    """Fail loudly if any unique vLLM endpoint in the profile is unreachable."""
    checked: set[str] = set()
    for role in ("agent", "updater", "user_simulator"):
        cfg = profile[role]
        base_url = cfg.get("base_url")
        if not base_url or base_url in checked:
            continue
        health_check_fn(base_url=base_url, api_key=cfg.get("api_key", "EMPTY"))
        checked.add(base_url)


def bind_user_sim_endpoint(
    env: Any,
    user_sim_base_url: Optional[str],
    user_sim_api_key: str = "EMPTY",
    completion_fn: Callable[..., Any] = litellm_completion,
) -> None:
    """Route tau-bench LLMUserSimulationEnv calls to the configured vLLM endpoint.

    Modifies only the runtime ``env.user`` instance so ``external/tau-bench``
    stays completely unmodified.
    """
    user = getattr(env, "user", None)
    if user is None or not user_sim_base_url or not hasattr(user, "generate_next_message"):
        return

    def _routed_generate_next_message(messages: List[Dict[str, Any]]) -> str:
        try:
            res = completion_fn(
                model=user.model,
                custom_llm_provider=user.provider,
                messages=messages,
                api_base=user_sim_base_url,
                api_key=user_sim_api_key,
            )
        except EndpointUnreachableError:
            raise
        except (ConnectionError, TimeoutError, OSError) as exc:
            raise EndpointUnreachableError(
                f"User simulator endpoint unreachable at {user_sim_base_url}: {exc}"
            ) from exc

        message = res.choices[0].message
        user.messages.append(
            message.model_dump() if hasattr(message, "model_dump") else dict(message)
        )
        hidden_params = getattr(res, "_hidden_params", None) or {}
        user.total_cost = hidden_params.get("response_cost") or 0.0
        return message.content

    user.generate_next_message = _routed_generate_next_message


def build_agent(
    method: str,
    tools_info: List[Dict[str, Any]],
    wiki: str,
    profile: Dict[str, Any],
    completion_fn: Optional[Callable[..., Any]] = None,
    window_size: int = 8,
    summary_interval: int = 4,
    domain: str = "retail",
    ablation: str = "none",
) -> InstrumentedToolCallingWrapper:
    """Instantiate the requested agent wrapper from the loaded profile."""
    agent_cfg = profile["agent"]
    updater_cfg = profile["updater"]
    user_cfg = profile["user_simulator"]
    common_kwargs: Dict[str, Any] = {
        "tools_info": tools_info,
        "wiki": wiki,
        "model": agent_cfg["model"],
        "provider": agent_cfg.get("provider", "openai"),
        "temperature": float(agent_cfg.get("temperature", 0.0)),
        "agent_base_url": agent_cfg.get("base_url"),
        "agent_api_key": agent_cfg.get("api_key", "EMPTY"),
        "updater_base_url": updater_cfg.get("base_url"),
        "updater_api_key": updater_cfg.get("api_key", "EMPTY"),
        "user_sim_base_url": user_cfg.get("base_url"),
        "user_sim_api_key": user_cfg.get("api_key", "EMPTY"),
        "user_sim_model": user_cfg.get("model"),
        "completion_fn": completion_fn,
    }
    if method == "full_history":
        return FullHistoryAgent(**common_kwargs)
    if method == "sliding_window":
        return SlidingWindowAgent(**common_kwargs, window_size=window_size)
    if method == "summary_every_k":
        return SummaryEveryKAgent(**common_kwargs, summary_interval=summary_interval)
    if method == "memgpt_paging":
        return MemGPTPagingAgent(**common_kwargs)
    if method == "tewm":
        return TEWMAgent(**common_kwargs, domain=domain, ablation=ablation)
    raise ValueError(f"Unsupported method '{method}'.")


def write_jsonl_record(path: Path, record: TrajectoryRecord) -> None:
    """Append one validated TrajectoryRecord as a JSON line."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")


def is_task_success(reward: float) -> bool:
    """Match tau-bench's exact success threshold for binary pass/fail."""
    return (1.0 - 1e-6) <= reward <= (1.0 + 1e-6)


def run_experiment(
    args: argparse.Namespace,
    cli_command: str,
    env_factory: Optional[Callable[..., Any]] = None,
    completion_fn: Optional[Callable[..., Any]] = None,
    health_check_fn: Callable[..., Dict[str, Any]] = check_endpoint_health,
) -> Path:
    """Execute the experiment and persist trajectories.jsonl + run_metadata.json."""
    profile = load_protocol_profile(config_path=args.config, profile_name=args.profile)
    verify_profile_endpoints(profile, health_check_fn=health_check_fn)

    bench_cfg = profile["benchmark"]
    num_trials = args.trials if args.trials is not None else int(bench_cfg["num_trials"])
    seed = args.seed if args.seed is not None else int(bench_cfg["seeds"][0])
    random.seed(seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectories_path = output_dir / "trajectories.jsonl"
    if trajectories_path.exists():
        trajectories_path.unlink()

    if env_factory is None:
        from tau_bench.envs import get_env as default_get_env

        env_factory = default_get_env

    user_cfg = profile["user_simulator"]
    probe_env = env_factory(
        args.domain,
        user_strategy="llm",
        user_model=user_cfg["model"],
        user_provider=user_cfg.get("provider", "openai"),
        task_split=bench_cfg.get("split", "test"),
    )
    task_ids = args.task_ids if args.task_ids is not None else list(range(len(probe_env.tasks)))
    agent = build_agent(
        method=args.method,
        tools_info=probe_env.tools_info,
        wiki=probe_env.wiki,
        profile=profile,
        completion_fn=completion_fn,
        window_size=args.window_size,
        summary_interval=args.summary_interval,
        domain=args.domain,
        ablation=args.ablation,
    )

    metadata = {
        "git_commit": get_git_commit_hash(),
        "profile": profile["profile_name"],
        "official_results_allowed": bool(profile.get("official_results_allowed", False)),
        "domain": args.domain,
        "method": args.method,
        "ablation": args.ablation,
        "target_horizon": args.target_horizon,
        "window_size": args.window_size,
        "summary_interval": args.summary_interval,
        "task_ids": task_ids,
        "trials": num_trials,
        "seed": seed,
        "agent_model": profile["agent"]["model"],
        "agent_base_url": profile["agent"].get("base_url"),
        "user_sim_model": user_cfg["model"],
        "user_sim_base_url": user_cfg.get("base_url"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cli_command": cli_command,
    }
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    for trial in range(num_trials):
        for task_id in task_ids:
            env = env_factory(
                args.domain,
                user_strategy="llm",
                user_model=user_cfg["model"],
                user_provider=user_cfg.get("provider", "openai"),
                task_split=bench_cfg.get("split", "test"),
                task_index=task_id,
            )
            bind_user_sim_endpoint(
                env,
                user_sim_base_url=user_cfg.get("base_url"),
                user_sim_api_key=user_cfg.get("api_key", "EMPTY"),
                completion_fn=completion_fn or litellm_completion,
            )
            horizon_wrapper: Optional[HorizonStressEnvWrapper] = None
            run_env = env
            if args.target_horizon is not None:
                horizon_wrapper = HorizonStressEnvWrapper(
                    env=env,
                    domain=args.domain,
                    target_horizon_L=args.target_horizon,
                    seed=seed,
                    task_id=task_id,
                )
                run_env = horizon_wrapper
            solve_res = agent.solve(
                env=run_env,
                task_index=task_id,
                max_num_steps=args.max_num_steps,
            )
            horizon_meta = (
                horizon_wrapper.get_horizon_metadata()
                if horizon_wrapper is not None
                else {"target_horizon_L": None, "injected_distractor_turns": 0, "realized_turns": 0}
            )
            metrics = agent.last_metrics
            if metrics is None:
                raise RuntimeError("Wrapper did not populate last_metrics after solve().")

            record = TrajectoryRecord(
                task_id=task_id,
                trial=trial,
                seed=seed,
                method=args.method,
                domain=args.domain,
                success=is_task_success(solve_res.reward),
                reward=float(solve_res.reward),
                total_tokens=metrics.total_tokens,
                agent_tokens=metrics.agent_tokens,
                updater_tokens=metrics.updater_tokens,
                agent_prompt_tokens=metrics.agent_prompt_tokens,
                agent_completion_tokens=metrics.agent_completion_tokens,
                updater_prompt_tokens=metrics.updater_prompt_tokens,
                updater_completion_tokens=metrics.updater_completion_tokens,
                tool_calls=metrics.tool_calls,
                tool_call_count=metrics.tool_call_count,
                turn_count=metrics.turn_count,
                messages=solve_res.messages,
                cli_command=cli_command,
                target_horizon=horizon_meta["target_horizon_L"],
                injected_distractor_turns=horizon_meta["injected_distractor_turns"],
                realized_turns=horizon_meta["realized_turns"],
            )
            write_jsonl_record(trajectories_path, record)

    return trajectories_path


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint."""
    raw_argv = argv if argv is not None else sys.argv[1:]
    cli_command = " ".join(["python", "scripts/run_experiment.py", *raw_argv])
    args = parse_args(raw_argv)
    try:
        trajectories_path = run_experiment(args=args, cli_command=cli_command)
    except EndpointUnreachableError as exc:
        print(f"[FATAL] {exc}", file=sys.stderr)
        return 1
    print(f"[AG2] Saved trajectories to {trajectories_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
