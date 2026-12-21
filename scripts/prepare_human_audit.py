"""Export human validation workbooks for Tier-2 judge agreement and 50-case error taxonomy.

Usage:
    python scripts/prepare_human_audit.py \
        --results-dir results/ \
        --output-dir results/human_validation
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.auditor.tier2_judge import export_human_audit_sample  # noqa: E402

ERROR_TAXONOMY_CODES: List[str] = [
    "entity_parser_miss",
    "patcher_extraction_miss",
    "rule_binding_miss",
    "reasoning_tool_arg_error",
    "user_sim_ambiguity",
]


def load_trajectories(results_dir: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for path in sorted(results_dir.rglob("trajectories.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def _format_transcript_md(trajectory: Dict[str, Any], idx: int) -> str:
    header = (
        f"## Case {idx}: task_id={trajectory.get('task_id')} | "
        f"trial={trajectory.get('trial')} | domain={trajectory.get('domain')} | "
        f"method={trajectory.get('method')} | success={trajectory.get('success')}\n"
    )
    lines = [header]
    for msg in trajectory.get("messages") or []:
        role = str(msg.get("role", "unknown")).upper()
        content = msg.get("content")
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            calls_txt = json.dumps(tool_calls)
            lines.append(f"- **{role} (TOOL_CALL):** `{calls_txt}`")
        elif content is not None:
            lines.append(f"- **{role}:** {content}")
    lines.append("")
    return "\n".join(lines)


def _rewrite_audit_csv_with_label_columns(csv_path: Path) -> List[Dict[str, str]]:
    """Standardize human_audit_100.csv columns for score_human_audit.py."""
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "task_id": row["task_id"],
                    "trial": row["trial"],
                    "domain": row.get("domain", ""),
                    "method": row.get("method", ""),
                    "success": row.get("success", ""),
                    "human_violation_label": "",
                    "tier2_judge_label": "",
                    "notes": "",
                }
            )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "task_id",
                "trial",
                "domain",
                "method",
                "success",
                "human_violation_label",
                "tier2_judge_label",
                "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return rows


def prepare_human_audit(
    results_dir: Path,
    output_dir: Path,
    audit_sample_size: int = 100,
    taxonomy_sample_size: int = 50,
    seed: int = 42,
) -> Dict[str, Path]:
    """Generate Tier-2 validation CSV/Markdown and 50-case TEWM error taxonomy workbook."""
    trajectories = load_trajectories(results_dir)
    if not trajectories:
        raise FileNotFoundError(f"No trajectories.jsonl found under {results_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    lookup = {
        (str(t["task_id"]), str(t["trial"]), str(t.get("method", ""))): t
        for t in trajectories
    }

    # Task A: Stratified Tier-2 validation sample (up to 100).
    audit_csv = output_dir / "human_audit_100.csv"
    export_human_audit_sample(
        trajectories=trajectories,
        output_csv=audit_csv,
        sample_size=audit_sample_size,
        seed=seed,
    )
    audit_rows = _rewrite_audit_csv_with_label_columns(audit_csv)
    audit_md = output_dir / "human_audit_100_readable.md"
    md_parts = [
        "# Human Audit Workbook (Tier-2 Judge Validation)\n",
        "Label each case in `human_audit_100.csv` under `human_violation_label` (`0` = compliant, `1` = violation).\n",
    ]
    for i, row in enumerate(audit_rows, start=1):
        key = (row["task_id"], row["trial"], row["method"])
        if key in lookup:
            md_parts.append(_format_transcript_md(lookup[key], i))
    audit_md.write_text("\n".join(md_parts), encoding="utf-8")

    # Task B: Up to 50 failed TEWM trajectories for root-cause error taxonomy.
    failed_tewm = [
        t for t in trajectories
        if str(t.get("method", "")).lower() == "tewm" and not bool(t.get("success", False))
    ]
    rng = random.Random(seed)
    rng.shuffle(failed_tewm)
    selected_failed = failed_tewm[: min(taxonomy_sample_size, len(failed_tewm))]

    tax_csv = output_dir / "error_taxonomy_50.csv"
    with tax_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["task_id", "trial", "domain", "root_cause", "notes"],
        )
        writer.writeheader()
        for traj in selected_failed:
            writer.writerow(
                {
                    "task_id": traj["task_id"],
                    "trial": traj["trial"],
                    "domain": traj.get("domain", ""),
                    "root_cause": "",
                    "notes": "",
                }
            )

    tax_md = output_dir / "error_taxonomy_50_readable.md"
    codes_txt = ", ".join(f"`{c}`" for c in ERROR_TAXONOMY_CODES)
    tax_parts = [
        "# Failed TEWM Error Taxonomy Workbook\n",
        f"Assign one `root_cause` code per row in `error_taxonomy_50.csv`: {codes_txt}.\n",
    ]
    for i, traj in enumerate(selected_failed, start=1):
        tax_parts.append(_format_transcript_md(traj, i))
    tax_md.write_text("\n".join(tax_parts), encoding="utf-8")

    return {
        "human_audit_csv": audit_csv,
        "human_audit_md": audit_md,
        "error_taxonomy_csv": tax_csv,
        "error_taxonomy_md": tax_md,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare human validation & error taxonomy files.")
    parser.add_argument("--results-dir", required=True, help="Directory containing trajectories.jsonl runs.")
    parser.add_argument("--output-dir", default="results/human_validation", help="Output directory.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    args = parser.parse_args(argv)

    paths = prepare_human_audit(Path(args.results_dir), Path(args.output_dir), seed=args.seed)
    for key, path in paths.items():
        print(f"[AG2] Wrote {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
