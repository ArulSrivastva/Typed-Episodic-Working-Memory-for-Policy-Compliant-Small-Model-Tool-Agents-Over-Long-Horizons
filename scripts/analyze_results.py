"""Analyze completed trajectories.jsonl runs and emit Markdown, JSON, and LaTeX tables.

Usage:
    python scripts/analyze_results.py --results-dir results/ --baseline-method full_history
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.auditor.metrics import (  # noqa: E402
    compare_methods_stats,
    compute_pass_at_k,
    summarize_compliance,
)
from src.auditor.tier1_rules import (  # noqa: E402
    AuditResult,
    audit_trajectory_tier1,
    build_audit_result,
)
from src.stress_test.horizon_injector import (  # noqa: E402
    bucket_by_oracle_complexity,
    load_oracle_action_counts,
)


def load_all_trajectories(results_dir: Path) -> List[Dict[str, Any]]:
    """Recursively load every trajectory record from ``trajectories.jsonl`` files."""
    records: List[Dict[str, Any]] = []
    for jsonl_path in sorted(results_dir.rglob("trajectories.jsonl")):
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
    return records


def _align_pairs(
    base_items: List[Tuple[Dict[str, Any], AuditResult]],
    cand_items: List[Tuple[Dict[str, Any], AuditResult]],
) -> Optional[Tuple[Dict[str, List[Any]], Dict[str, List[Any]]]]:
    base_map = {(t["task_id"], t["trial"]): (t, a) for t, a in base_items}
    cand_map = {(t["task_id"], t["trial"]): (t, a) for t, a in cand_items}
    shared = sorted(set(base_map.keys()) & set(cand_map.keys()))
    if not shared:
        return None
    base_scores = {
        "successes": [bool(base_map[k][0]["success"]) for k in shared],
        "violations_per_task": [float(base_map[k][1].total_violations) for k in shared],
        "total_tokens": [float(base_map[k][0]["total_tokens"]) for k in shared],
    }
    cand_scores = {
        "successes": [bool(cand_map[k][0]["success"]) for k in shared],
        "violations_per_task": [float(cand_map[k][1].total_violations) for k in shared],
        "total_tokens": [float(cand_map[k][0]["total_tokens"]) for k in shared],
    }
    return (base_scores, cand_scores)


def _format_markdown_table(method_summaries: List[Dict[str, Any]]) -> str:
    header = (
        "| Method | n | pass^1 | pass^4 | Viol/Task | ViolFree% | "
        "SilentViol% | TotalTok | AgentTok | UpdaterTok |"
    )
    sep = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    rows = [header, sep]
    for s in method_summaries:
        p4 = f"{s['pass_4']:.3f}" if s["pass_4"] is not None else "n/a"
        rows.append(
            f"| {s['method']} | {s['n']} | {s['pass_1']:.3f} | {p4} | "
            f"{s['violations_per_task_mean']:.2f} | "
            f"{s['violation_free_rate'] * 100:.1f}% | "
            f"{s['silent_violation_rate'] * 100:.1f}% | "
            f"{s['mean_total_tokens']:.0f} | "
            f"{s['mean_agent_tokens']:.0f} | "
            f"{s['mean_updater_tokens']:.0f} |"
        )
    return "\n".join(rows)


def _format_latex_table(method_summaries: List[Dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{TEWM evaluation summary (Tier-1 deterministic policy compliance and token accounting).}",
        r"\label{tab:tewm_summary}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Method & $n$ & $\text{pass}^1$ & $\text{pass}^4$ & Viol/Task & SilentViol\% & Total Tok & Agent Tok & Updater Tok \\",
        r"\midrule",
    ]
    for s in method_summaries:
        p4 = f"{s['pass_4']:.3f}" if s["pass_4"] is not None else "--"
        name = str(s["method"]).replace("_", r"\_")
        lines.append(
            f"{name} & {s['n']} & {s['pass_1']:.3f} & {p4} & "
            f"{s['violations_per_task_mean']:.2f} & "
            f"{s['silent_violation_rate'] * 100:.1f} & "
            f"{s['mean_total_tokens']:.0f} & "
            f"{s['mean_agent_tokens']:.0f} & "
            f"{s['mean_updater_tokens']:.0f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def analyze_results(
    results_dir: Path,
    baseline_method: str = "full_history",
    oracle_counts_override: Optional[Mapping[int, int]] = None,
) -> Dict[str, Any]:
    """Audit all trajectories under ``results_dir`` and write JSON + LaTeX reports."""
    trajectories = load_all_trajectories(results_dir)
    if not trajectories:
        raise FileNotFoundError(f"No trajectories.jsonl records found under {results_dir}")

    by_method: Dict[str, List[Tuple[Dict[str, Any], AuditResult]]] = {}
    for traj in trajectories:
        domain = str(traj["domain"])
        tier1 = audit_trajectory_tier1(traj, domain=domain)
        audit_res = build_audit_result(traj, tier1_violations=tier1)
        by_method.setdefault(str(traj["method"]), []).append((traj, audit_res))

    method_summaries: List[Dict[str, Any]] = []
    comparisons: Dict[str, Any] = {}
    complexity_buckets: Dict[str, Dict[str, int]] = {}

    for method in sorted(by_method.keys()):
        items = by_method[method]
        raw_trajs = [t for t, _ in items]
        audits = [a for _, a in items]
        comp = summarize_compliance(audits)
        pass_1 = compute_pass_at_k(raw_trajs, k=1)
        try:
            pass_4: Optional[float] = compute_pass_at_k(raw_trajs, k=4)
        except ValueError:
            pass_4 = None

        method_summaries.append(
            {
                "method": method,
                "n": len(items),
                "pass_1": pass_1,
                "pass_4": pass_4,
                "violations_per_task_mean": comp["violations_per_task_mean"],
                "violations_per_task_sd": comp["violations_per_task_sd"],
                "violation_free_rate": comp["violation_free_rate"],
                "silent_violation_rate": comp["silent_violation_rate"],
                "mean_total_tokens": float(np.mean([t["total_tokens"] for t in raw_trajs])),
                "mean_agent_tokens": float(np.mean([t["agent_tokens"] for t in raw_trajs])),
                "mean_updater_tokens": float(np.mean([t["updater_tokens"] for t in raw_trajs])),
            }
        )

        # Optional intrinsic complexity bucketing (evaluation-time only).
        if oracle_counts_override is not None:
            oracle_counts: Optional[Mapping[int, int]] = oracle_counts_override
        else:
            try:
                domain = str(raw_trajs[0]["domain"])
                oracle_counts = load_oracle_action_counts(domain)
            except Exception:
                oracle_counts = None
        if oracle_counts is not None:
            try:
                buckets = bucket_by_oracle_complexity(raw_trajs, oracle_counts)
                complexity_buckets[method] = {k: len(v) for k, v in buckets.items()}
            except KeyError:
                pass

    if baseline_method in by_method:
        base_items = by_method[baseline_method]
        for method, cand_items in sorted(by_method.items()):
            if method == baseline_method:
                continue
            aligned = _align_pairs(base_items, cand_items)
            if aligned is not None:
                comparisons[f"{method}_vs_{baseline_method}"] = compare_methods_stats(
                    aligned[0], aligned[1]
                )

    report = {
        "results_dir": str(results_dir),
        "baseline_method": baseline_method,
        "methods": method_summaries,
        "paired_comparisons": comparisons,
        "complexity_buckets": complexity_buckets,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    latex = _format_latex_table(method_summaries)
    (results_dir / "summary_table.tex").write_text(latex + "\n", encoding="utf-8")
    report["markdown_table"] = _format_markdown_table(method_summaries)
    return report


def _format_ablation_latex_table(rows: List[Dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{6-row TEWM ablation study (deltas relative to full TEWM \texttt{ablation=none}).}",
        r"\label{tab:tewm_ablations}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Ablation & $n$ & $\text{pass}^1$ & $\Delta\text{pass}^1$ & $\text{pass}^4$ & $\Delta$Viol/Task & $\Delta$Tok & $p_{\text{adj}}$ \\",
        r"\midrule",
    ]
    for r in rows:
        label = str(r["ablation"]).replace("_", r"\_")
        p4 = f"{r['pass_4']:.3f}" if r["pass_4"] is not None else "--"
        padj = f"{r['min_p_adjusted']:.4f}" if r["min_p_adjusted"] is not None else "--"
        lines.append(
            f"{label} & {r['n']} & {r['pass_1']:.3f} & {r['delta_pass1']:+.3f} & "
            f"{p4} & {r['delta_violations']:+.2f} & {r['delta_tokens']:+.0f} & {padj} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def analyze_ablations(ablation_dir: Path) -> Dict[str, Any]:
    """Read the 6 ablation subfolders under ``ablation_dir`` and compute deltas vs ``none``."""
    by_ablation: Dict[str, List[Tuple[Dict[str, Any], AuditResult]]] = {}
    for sub in sorted(p for p in ablation_dir.iterdir() if p.is_dir()):
        trajs = load_all_trajectories(sub)
        if not trajs:
            continue
        items: List[Tuple[Dict[str, Any], AuditResult]] = []
        for traj in trajs:
            tier1 = audit_trajectory_tier1(traj, domain=str(traj["domain"]))
            items.append((traj, build_audit_result(traj, tier1_violations=tier1)))
        by_ablation[sub.name] = items

    if "none" not in by_ablation:
        raise FileNotFoundError(
            f"Expected reference ablation folder 'none' inside {ablation_dir}"
        )

    def _summarize(items: List[Tuple[Dict[str, Any], AuditResult]]) -> Dict[str, Any]:
        raw = [t for t, _ in items]
        audits = [a for _, a in items]
        comp = summarize_compliance(audits)
        p1 = compute_pass_at_k(raw, k=1)
        try:
            p4: Optional[float] = compute_pass_at_k(raw, k=4)
        except ValueError:
            p4 = None
        return {
            "n": len(items),
            "pass_1": p1,
            "pass_4": p4,
            "violations_per_task": comp["violations_per_task_mean"],
            "mean_tokens": float(np.mean([t["total_tokens"] for t in raw])),
        }

    ref_items = by_ablation["none"]
    ref = _summarize(ref_items)
    ordered = ["none", "no_facts", "no_commitments", "static_policy", "no_det_parser", "tool_only_update"]
    keys = [k for k in ordered if k in by_ablation] + [k for k in sorted(by_ablation) if k not in ordered]

    rows: List[Dict[str, Any]] = []
    comparisons: Dict[str, Any] = {}
    for name in keys:
        cur = _summarize(by_ablation[name])
        stats_block: Optional[Dict[str, Any]] = None
        min_p: Optional[float] = None
        if name != "none":
            aligned = _align_pairs(ref_items, by_ablation[name])
            if aligned is not None:
                stats_block = compare_methods_stats(aligned[0], aligned[1])
                comparisons[f"{name}_vs_none"] = stats_block
                min_p = min(
                    stats_block["mcnemar_pass1"]["p_adjusted"],
                    stats_block["wilcoxon_violations"]["p_adjusted"],
                    stats_block["wilcoxon_total_tokens"]["p_adjusted"],
                )
        rows.append(
            {
                "ablation": name,
                "n": cur["n"],
                "pass_1": cur["pass_1"],
                "delta_pass1": cur["pass_1"] - ref["pass_1"],
                "pass_4": cur["pass_4"],
                "delta_pass4": (cur["pass_4"] - ref["pass_4"])
                if (cur["pass_4"] is not None and ref["pass_4"] is not None)
                else None,
                "violations_per_task": cur["violations_per_task"],
                "delta_violations": cur["violations_per_task"] - ref["violations_per_task"],
                "mean_tokens": cur["mean_tokens"],
                "delta_tokens": cur["mean_tokens"] - ref["mean_tokens"],
                "min_p_adjusted": min_p,
            }
        )

    report = {
        "ablation_dir": str(ablation_dir),
        "reference": "none",
        "rows": rows,
        "paired_comparisons": comparisons,
    }
    ablation_dir.mkdir(parents=True, exist_ok=True)
    (ablation_dir / "ablation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (ablation_dir / "ablation_table.tex").write_text(
        _format_ablation_latex_table(rows) + "\n", encoding="utf-8"
    )
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze AG2/TEWM trajectories.jsonl results.")
    parser.add_argument("--results-dir", default=None, help="Root directory containing run folders.")
    parser.add_argument("--ablation-dir", default=None, help="Directory with 6 ablation subfolders.")
    parser.add_argument("--baseline-method", default="full_history", help="Baseline method name.")
    args = parser.parse_args(argv)

    if args.ablation_dir:
        report = analyze_ablations(Path(args.ablation_dir))
        print(json.dumps(report["rows"], indent=2))
        return 0
    if not args.results_dir:
        parser.error("Provide either --results-dir or --ablation-dir.")
    report = analyze_results(Path(args.results_dir), baseline_method=args.baseline_method)
    print(report["markdown_table"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
