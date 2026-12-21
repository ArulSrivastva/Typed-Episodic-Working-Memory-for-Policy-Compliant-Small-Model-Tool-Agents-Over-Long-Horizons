"""Orchestrate the 6-row TEWM ablation matrix across multiple seeds.

Usage (dry run):
    python scripts/run_ablations.py --profile prod_ag2_fixed --domain retail --dry-run

Usage (live run on GPU server):
    python scripts/run_ablations.py --profile prod_ag2_fixed --domain retail --seeds 42 43 44 --trials 4
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

ABLATION_MODES: List[str] = [
    "none",
    "no_facts",
    "no_commitments",
    "static_policy",
    "no_det_parser",
    "tool_only_update",
]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 6-row TEWM ablation matrix across seeds."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="prod_ag2_fixed",
        help="Hardware profile name in configs/protocol.yaml.",
    )
    parser.add_argument(
        "--domain",
        type=str,
        required=True,
        choices=["retail", "airline"],
        help="tau-bench evaluation domain.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Seeds to sweep (default: 42 43 44).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=4,
        help="Number of trials per task per seed (default: 4).",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="results/ablations",
        help="Root directory for ablation outputs.",
    )
    parser.add_argument(
        "--task-ids",
        type=int,
        nargs="+",
        default=None,
        help="Optional task IDs subset for smoke testing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print exact CLI commands and output paths without executing.",
    )
    return parser.parse_args(argv)


def build_ablation_commands(
    profile: str,
    domain: str,
    seeds: List[int],
    trials: int,
    output_root: str | Path,
    task_ids: Optional[List[int]] = None,
) -> List[Dict[str, object]]:
    """Build exact argument arrays and output paths for all 6 ablations x seeds."""
    root = Path(output_root)
    jobs: List[Dict[str, object]] = []
    for ablation in ABLATION_MODES:
        for seed in seeds:
            out_dir = root / domain / ablation / f"seed_{seed}"
            cmd = [
                sys.executable,
                "scripts/run_experiment.py",
                "--profile",
                profile,
                "--domain",
                domain,
                "--method",
                "tewm",
                "--ablation",
                ablation,
                "--trials",
                str(trials),
                "--seed",
                str(seed),
                "--output-dir",
                str(out_dir),
            ]
            if task_ids is not None:
                cmd.extend(["--task-ids", *[str(t) for t in task_ids]])
            jobs.append(
                {
                    "ablation": ablation,
                    "seed": seed,
                    "output_dir": str(out_dir),
                    "trajectories_path": str(out_dir / "trajectories.jsonl"),
                    "cmd": cmd,
                }
            )
    return jobs


def run_ablation_sweep(args: argparse.Namespace) -> List[Dict[str, object]]:
    """Execute (or print under --dry-run) the full 6-row ablation sweep."""
    jobs = build_ablation_commands(
        profile=args.profile,
        domain=args.domain,
        seeds=args.seeds,
        trials=args.trials,
        output_root=args.output_root,
        task_ids=args.task_ids,
    )
    for job in jobs:
        cmd = job["cmd"]
        assert isinstance(cmd, list)
        cmd_str = " ".join(str(part) for part in cmd)
        if args.dry_run:
            print(f"[DRY-RUN] {cmd_str} -> {job['trajectories_path']}")
            continue
        print(f"[AG2] Running: {cmd_str}")
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"Ablation failed (exit {result.returncode}): {cmd_str}"
            )
    return jobs


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    run_ablation_sweep(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
