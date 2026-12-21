"""Score completed human validation CSVs and emit Cohen's kappa + error taxonomy LaTeX.

Usage:
    python scripts/score_human_audit.py \
        --audit-csv results/human_validation/human_audit_100.csv \
        --taxonomy-csv results/human_validation/error_taxonomy_50.csv \
        --output-dir results/human_validation
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_human_audit import ERROR_TAXONOMY_CODES  # noqa: E402
from src.auditor.tier2_judge import compute_cohens_kappa  # noqa: E402

_VALID_CODES = set(ERROR_TAXONOMY_CODES)


def _load_audit_labels(audit_csv: Path) -> tuple[List[int], List[int]]:
    human: List[int] = []
    judge: List[int] = []
    with audit_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_num, row in enumerate(reader, start=2):
            h_raw = str(row.get("human_violation_label", "")).strip()
            j_raw = str(row.get("tier2_judge_label", "")).strip()
            if h_raw == "" or j_raw == "":
                continue
            if h_raw not in {"0", "1"} or j_raw not in {"0", "1"}:
                raise ValueError(
                    f"Row {row_num}: labels must be 0 or 1, got human={h_raw!r}, judge={j_raw!r}"
                )
            human.append(int(h_raw))
            judge.append(int(j_raw))
    if not human:
        raise ValueError(f"No labeled rows found in {audit_csv}")
    return (human, judge)


def _load_taxonomy_counts(taxonomy_csv: Path) -> tuple[Counter[str], int]:
    counts: Counter[str] = Counter()
    total = 0
    with taxonomy_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_num, row in enumerate(reader, start=2):
            code = str(row.get("root_cause", "")).strip()
            if not code:
                continue
            if code not in _VALID_CODES:
                valid = ", ".join(sorted(_VALID_CODES))
                raise ValueError(
                    f"Row {row_num}: invalid root_cause {code!r}. Expected one of: {valid}"
                )
            counts[code] += 1
            total += 1
    return (counts, total)


def _format_taxonomy_latex(counts: Counter[str], total: int) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Root-cause error taxonomy over failed TEWM trajectories.}",
        r"\label{tab:error_taxonomy}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Root Cause & Count & Share (\%) \\",
        r"\midrule",
    ]
    for code in ERROR_TAXONOMY_CODES:
        c = counts.get(code, 0)
        pct = (100.0 * c / total) if total > 0 else 0.0
        label = code.replace("_", r"\_")
        lines.append(f"{label} & {c} & {pct:.1f} \\\\")
    lines.extend(
        [
            r"\midrule",
            f"Total & {total} & {100.0 if total > 0 else 0.0:.1f} \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


def score_human_audit(
    audit_csv: Path,
    taxonomy_csv: Path,
    output_dir: Path,
) -> Dict[str, Any]:
    """Compute Cohen's kappa, confusion matrix, and root-cause taxonomy table."""
    human, judge = _load_audit_labels(audit_csv)
    kappa = compute_cohens_kappa(human, judge)
    if kappa < 0.85:
        print(
            f"[WARNING] Tier-2 judge Cohen's kappa ({kappa:.3f}) is below target 0.85!",
            file=sys.stderr,
        )

    tp = sum(1 for h, j in zip(human, judge) if h == 1 and j == 1)
    fp = sum(1 for h, j in zip(human, judge) if h == 0 and j == 1)
    tn = sum(1 for h, j in zip(human, judge) if h == 0 and j == 0)
    fn = sum(1 for h, j in zip(human, judge) if h == 1 and j == 0)

    counts, tax_total = _load_taxonomy_counts(taxonomy_csv)
    breakdown = {
        code: {
            "count": int(counts.get(code, 0)),
            "pct": float(100.0 * counts.get(code, 0) / tax_total) if tax_total > 0 else 0.0,
        }
        for code in ERROR_TAXONOMY_CODES
    }

    summary = {
        "n_audit_labeled": len(human),
        "cohens_kappa": float(kappa),
        "meets_kappa_target_0_85": bool(kappa >= 0.85),
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "n_taxonomy_labeled": tax_total,
        "error_taxonomy": breakdown,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "error_taxonomy_table.tex").write_text(
        _format_taxonomy_latex(counts, tax_total) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score human audit CSVs and emit LaTeX tables.")
    parser.add_argument("--audit-csv", required=True, help="Path to completed human_audit_100.csv.")
    parser.add_argument("--taxonomy-csv", required=True, help="Path to completed error_taxonomy_50.csv.")
    parser.add_argument("--output-dir", default="results/human_validation", help="Output directory.")
    args = parser.parse_args(argv)

    score_human_audit(Path(args.audit_csv), Path(args.taxonomy_csv), Path(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
