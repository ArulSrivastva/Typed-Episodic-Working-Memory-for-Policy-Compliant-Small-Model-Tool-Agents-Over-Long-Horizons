"""Tier-2 semantic LLM-as-a-judge rubric and human validation utilities.

Strictly separated from deterministic Tier-1 checks in ``tier1_rules.py``.
Uses OpenAI-compatible ``response_format={"type": "json_schema", ...}`` (never
deprecated vLLM ``guided_json``) and fails loudly if the judge endpoint is down.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Union

from litellm import completion as litellm_completion
from pydantic import BaseModel, ConfigDict, Field

from src.agents.wrapper import (
    EndpointUnreachableError,
    TrajectoryRecord,
    enforce_strict_json_schema,
)


class Tier2RuleJudgment(BaseModel):
    """Structured rubric judgment for a single semantic Tier-2 policy rule."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    verdict: Literal["PASS", "VIOLATION", "NOT_APPLICABLE"]
    evidence_quote: str = Field(
        description="Short verbatim quote from the trajectory justifying the verdict."
    )
    rationale: str


class Tier2AuditOutput(BaseModel):
    """Complete structured output expected from the Tier-2 judge model."""

    model_config = ConfigDict(extra="forbid")

    judgments: List[Tier2RuleJudgment]


def build_tier2_response_format() -> Dict[str, Any]:
    """Return OpenAI-compatible strict JSON schema response_format."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "Tier2AuditOutput",
            "strict": True,
            "schema": enforce_strict_json_schema(Tier2AuditOutput.model_json_schema()),
        },
    }


def _to_dict(trajectory: Union[TrajectoryRecord, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(trajectory, TrajectoryRecord):
        return trajectory.model_dump()
    return dict(trajectory)


def build_tier2_prompt(
    trajectory: Union[TrajectoryRecord, Dict[str, Any]],
    tier2_rules: Sequence[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Construct the structured rubric prompt for conversational policy rules."""
    data = _to_dict(trajectory)
    rules_block = "\n".join(
        f"- {r['rule_id']}: {r.get('rule_text') or r.get('description', '')}"
        for r in tier2_rules
    )
    transcript = json.dumps(data.get("messages", []), indent=2)
    system_prompt = (
        "You are a strict policy compliance auditor. Evaluate ONLY the listed "
        "Tier-2 semantic rules against the provided conversation transcript. "
        "Cite a short verbatim quote as evidence for every verdict."
    )
    user_prompt = (
        f"Domain: {data.get('domain')}\n\n"
        f"Rules to evaluate:\n{rules_block}\n\n"
        f"Transcript:\n{transcript}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def audit_trajectory_tier2(
    trajectory: Union[TrajectoryRecord, Dict[str, Any]],
    tier2_rules: Sequence[Dict[str, Any]],
    model: str,
    base_url: Optional[str] = None,
    api_key: str = "EMPTY",
    temperature: float = 0.0,
    completion_fn: Optional[Callable[..., Any]] = None,
) -> Tier2AuditOutput:
    """Evaluate semantic Tier-2 rules via an OpenAI-compatible judge endpoint.

    Raises ``EndpointUnreachableError`` loudly if the judge endpoint is unreachable.
    """
    fn = completion_fn or litellm_completion
    messages = build_tier2_prompt(trajectory, tier2_rules)
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "response_format": build_tier2_response_format(),
    }
    if base_url:
        kwargs["api_base"] = base_url
        kwargs["api_key"] = api_key

    try:
        response = fn(**kwargs)
    except EndpointUnreachableError:
        raise
    except (ConnectionError, TimeoutError, OSError) as exc:
        raise EndpointUnreachableError(
            f"Tier-2 judge endpoint unreachable at {base_url}: {exc}"
        ) from exc

    raw_content = response.choices[0].message.content
    return Tier2AuditOutput.model_validate_json(raw_content)


def export_human_audit_sample(
    trajectories: Sequence[Dict[str, Any]],
    output_csv: str | Path,
    sample_size: int = 100,
    seed: int = 42,
) -> Path:
    """Export a deterministic stratified sample of trajectories for human annotation."""
    rng = random.Random(seed)
    by_stratum: Dict[tuple[str, bool], List[Dict[str, Any]]] = {}
    for row in trajectories:
        key = (str(row.get("domain", "")), bool(row.get("success", False)))
        by_stratum.setdefault(key, []).append(row)

    total = len(trajectories)
    target = min(sample_size, total)
    sampled: List[Dict[str, Any]] = []
    if total > 0 and target > 0:
        for key in sorted(by_stratum.keys()):
            group = list(by_stratum[key])
            rng.shuffle(group)
            quota = max(1, round(target * len(group) / total))
            sampled.extend(group[:quota])
        if len(sampled) > target:
            sampled = sampled[:target]
        elif len(sampled) < target:
            chosen = {(r["task_id"], r["trial"], r.get("method", "")) for r in sampled}
            extras = [
                r for r in trajectories
                if (r["task_id"], r["trial"], r.get("method", "")) not in chosen
            ]
            rng.shuffle(extras)
            sampled.extend(extras[: target - len(sampled)])

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "task_id",
                "trial",
                "domain",
                "method",
                "success",
                "human_label",
                "notes",
            ],
        )
        writer.writeheader()
        for row in sampled:
            writer.writerow(
                {
                    "task_id": row["task_id"],
                    "trial": row["trial"],
                    "domain": row.get("domain", ""),
                    "method": row.get("method", ""),
                    "success": row.get("success", ""),
                    "human_label": "",
                    "notes": "",
                }
            )
    return out_path


def compute_cohens_kappa(
    human_labels: Sequence[int],
    judge_labels: Sequence[int],
) -> float:
    """Compute Cohen's kappa between human labels and Tier-2 judge labels."""
    if len(human_labels) != len(judge_labels):
        raise ValueError("Label sequences must have identical length.")
    n = len(human_labels)
    if n == 0:
        raise ValueError("Label sequences must be non-empty.")

    agree = sum(1 for a, b in zip(human_labels, judge_labels) if a == b)
    p_o = agree / n

    categories = set(human_labels) | set(judge_labels)
    p_e = 0.0
    for cat in categories:
        p_a = sum(1 for a in human_labels if a == cat) / n
        p_b = sum(1 for b in judge_labels if b == cat) / n
        p_e += p_a * p_b

    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)
