"""Pure-Python state adapter for the 3-pane TEWM diagnostic Streamlit workbench.

Strictly separated from UI rendering so every helper is 100% unit-testable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.auditor.tier1_rules import audit_trajectory_tier1


def load_demo_trajectories(path: Path) -> List[Dict[str, Any]]:
    """Load either a single JSON demo fixture or a multi-line trajectories.jsonl."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Trajectory file not found: {file_path}")

    if file_path.suffix == ".jsonl":
        records: List[Dict[str, Any]] = []
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    payload = json.loads(file_path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        return [payload]
    raise ValueError(f"Unexpected JSON root type in {file_path}: {type(payload).__name__}")


def compute_state_diff(
    prev_snapshot: Optional[Dict[str, Any]],
    curr_snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute turn-over-turn additions and changes for color-coded UI badges."""
    prev_state = (prev_snapshot or {}).get("state") or {}
    curr_state = curr_snapshot.get("state") or {}

    prev_entities = (prev_state.get("user_facts") or {}).get("verified_entities") or {}
    curr_entities = (curr_state.get("user_facts") or {}).get("verified_entities") or {}
    added_entities = sorted(
        eid for eid in curr_entities.keys() if eid not in prev_entities
    )
    updated_entities = sorted(
        eid
        for eid in curr_entities.keys()
        if eid in prev_entities and curr_entities[eid] != prev_entities[eid]
    )

    prev_comms = {
        c["commitment_id"]: c for c in (prev_state.get("commitments") or [])
    }
    updated_commitments: List[Dict[str, Any]] = []
    for comm in curr_state.get("commitments") or []:
        cid = comm["commitment_id"]
        if cid not in prev_comms or prev_comms[cid] != comm:
            updated_commitments.append(comm)

    prev_rules = {
        r["rule_id"] for r in (prev_state.get("active_policy_rules") or [])
    }
    newly_activated_rules = [
        r["rule_id"]
        for r in (curr_state.get("active_policy_rules") or [])
        if r["rule_id"] not in prev_rules
    ]

    rejected_ops = list(curr_snapshot.get("rejected_ops") or [])

    return {
        "added_entities": added_entities,
        "updated_entities": updated_entities,
        "updated_commitments": updated_commitments,
        "newly_activated_rules": newly_activated_rules,
        "rejected_ops": rejected_ops,
    }


def build_turn_token_series(
    trajectory: Dict[str, Any],
    up_to_turn: int,
) -> Dict[str, List[int]]:
    """Build cumulative TEWM (agent + updater) vs FullHistory token arrays."""
    snapshots = trajectory.get("memory_snapshots") or []
    turns: List[int] = []
    tewm_agent: List[int] = []
    tewm_updater: List[int] = []
    tewm_total: List[int] = []
    full_history: List[int] = []

    if snapshots:
        limit = min(max(0, up_to_turn), len(snapshots) - 1)
        for idx in range(limit + 1):
            snap = snapshots[idx]
            t_idx = int(snap.get("turn_index", idx))
            a_tok = int(snap.get("tewm_agent_tokens", 0))
            u_tok = int(snap.get("tewm_updater_tokens", 0))
            tot = int(snap.get("tewm_total_tokens", a_tok + u_tok))
            fh = int(snap.get("full_history_baseline_tokens", tot))
            turns.append(t_idx)
            tewm_agent.append(a_tok)
            tewm_updater.append(u_tok)
            tewm_total.append(tot)
            full_history.append(fh)
    else:
        turns = [0]
        tewm_agent = [int(trajectory.get("agent_tokens", 0))]
        tewm_updater = [int(trajectory.get("updater_tokens", 0))]
        tewm_total = [int(trajectory.get("total_tokens", 0))]
        full_history = [int(trajectory.get("total_tokens", 0))]

    return {
        "turns": turns,
        "tewm_agent_tokens": tewm_agent,
        "tewm_updater_tokens": tewm_updater,
        "tewm_total_tokens": tewm_total,
        "full_history_baseline_tokens": full_history,
    }


def get_live_policy_status(
    trajectory: Dict[str, Any],
    domain: str,
    up_to_turn: int,
) -> Dict[str, Any]:
    """Run real deterministic Tier-1 auditor on the trajectory prefix up to ``up_to_turn``."""
    tool_calls = trajectory.get("tool_calls") or []
    prefix_calls = [
        tc for tc in tool_calls if int(tc.get("step", 0)) <= max(0, up_to_turn)
    ]
    messages = trajectory.get("messages") or []
    prefix_messages = messages[: min(len(messages), (up_to_turn + 1) * 3)]

    prefix_traj = {
        **trajectory,
        "tool_calls": prefix_calls,
        "messages": prefix_messages,
    }
    violations = audit_trajectory_tier1(prefix_traj, domain=domain)
    return {
        "is_violation_free": len(violations) == 0,
        "violation_count": len(violations),
        "violations": [v.model_dump() for v in violations],
    }


def discover_trajectory_files(repo_root: Path) -> List[Path]:
    """Return sample demo fixture followed by any real results/**/trajectories.jsonl."""
    files: List[Path] = []
    sample = repo_root / "demo" / "sample_trajectory.json"
    if sample.is_file():
        files.append(sample)
    results_dir = repo_root / "results"
    if results_dir.is_dir():
        files.extend(sorted(results_dir.rglob("trajectories.jsonl")))
    return files
