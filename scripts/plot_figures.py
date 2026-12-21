"""Publication-quality figure generator for TEWM using Okabe-Ito palette.

Exports both vector ``.pdf`` and 300-DPI ``.png`` versions strictly from real
``summary_report.json`` and ``ablation_report.json`` files (never fabricated data).

Usage:
    python scripts/plot_figures.py \
        --summary-report results/summary_report.json \
        --ablation-report results/ablations/retail/ablation_report.json \
        --output-dir paper/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Colorblind-safe Okabe-Ito palette.
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
}

METHOD_COLORS = {
    "full_history": OKABE_ITO["vermillion"],
    "sliding_window": OKABE_ITO["orange"],
    "summary_every_k": OKABE_ITO["sky_blue"],
    "memgpt_paging": OKABE_ITO["reddish_purple"],
    "tewm": OKABE_ITO["blue"],
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_forgetting_curve(summary_report: Dict[str, Any], out_dir: Path) -> None:
    """Plot pass^1 and violations_per_task vs horizon L with 95% CI bands."""
    horizon_data = summary_report.get("horizon_curves") or {}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.6))

    for method, series in sorted(horizon_data.items()):
        color = METHOD_COLORS.get(method, OKABE_ITO["black"])
        xs = np.asarray(series["horizons"], dtype=float)
        p1 = np.asarray(series["pass_1"], dtype=float)
        p1_lo = np.asarray(series.get("pass_1_ci_low", p1), dtype=float)
        p1_hi = np.asarray(series.get("pass_1_ci_high", p1), dtype=float)
        viol = np.asarray(series["violations_per_task"], dtype=float)
        viol_lo = np.asarray(series.get("viol_ci_low", viol), dtype=float)
        viol_hi = np.asarray(series.get("viol_ci_high", viol), dtype=float)

        ax1.plot(xs, p1, marker="o", label=method, color=color, linewidth=1.8)
        ax1.fill_between(xs, p1_lo, p1_hi, color=color, alpha=0.14)
        ax2.plot(xs, viol, marker="s", label=method, color=color, linewidth=1.8)
        ax2.fill_between(xs, viol_lo, viol_hi, color=color, alpha=0.14)

    ax1.set_title("Task Success vs. Horizon $L$")
    ax1.set_xlabel("Conversation Horizon ($L$ turns)")
    ax1.set_ylabel("pass$^1$")
    ax1.set_xticks([10, 20, 30, 40])

    ax2.set_title("Policy Violations vs. Horizon $L$")
    ax2.set_xlabel("Conversation Horizon ($L$ turns)")
    ax2.set_ylabel("Violations / Task")
    ax2.set_xticks([10, 20, 30, 40])

    if horizon_data:
        ax1.legend(frameon=False)
    else:
        ax1.text(0.5, 0.5, "Awaiting horizon runs", ha="center", va="center", transform=ax1.transAxes)
        ax2.text(0.5, 0.5, "Awaiting horizon runs", ha="center", va="center", transform=ax2.transAxes)

    _save_both(fig, out_dir, "fig1_forgetting_curve")


def plot_fig2_token_crossover(summary_report: Dict[str, Any], out_dir: Path) -> None:
    """Plot cumulative total_tokens vs turn count and annotate crossover L*."""
    curve_data = summary_report.get("token_curves") or {}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))

    fh_turns = None
    fh_toks = None
    tewm_turns = None
    tewm_toks = None

    for method, series in sorted(curve_data.items()):
        xs = np.asarray(series["turns"], dtype=float)
        ys = np.asarray(series["cumulative_total_tokens"], dtype=float)
        color = METHOD_COLORS.get(method, OKABE_ITO["black"])
        ax.plot(xs, ys, marker="o", label=f"{method} (total)", color=color, linewidth=1.9)
        if method == "tewm" and "cumulative_agent_tokens" in series:
            ax.plot(
                xs,
                np.asarray(series["cumulative_agent_tokens"], dtype=float),
                linestyle="--",
                color=color,
                alpha=0.65,
                label="tewm (agent only)",
            )
            tewm_turns, tewm_toks = xs, ys
        if method == "full_history":
            fh_turns, fh_toks = xs, ys

    if fh_turns is not None and tewm_turns is not None and len(fh_turns) == len(tewm_turns):
        diff = fh_toks - tewm_toks
        cross_idx = np.where(diff >= 0)[0]
        if len(cross_idx) > 0:
            idx = int(cross_idx[0])
            l_star = float(tewm_turns[idx])
            y_star = float(tewm_toks[idx])
            ax.axvline(l_star, color=OKABE_ITO["bluish_green"], linestyle=":", linewidth=1.4)
            ax.annotate(
                f"$L^* = {l_star:.0f}$",
                xy=(l_star, y_star),
                xytext=(l_star + 1.0, y_star * 0.9),
                arrowprops={"arrowstyle": "->", "color": OKABE_ITO["bluish_green"]},
                color=OKABE_ITO["bluish_green"],
                fontweight="bold",
            )

    ax.set_title("Cumulative Tokens vs. Turn Count (Agent + Updater)")
    ax.set_xlabel("Turn Count")
    ax.set_ylabel("Cumulative Total Tokens")
    if curve_data:
        ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, "Awaiting token curve data", ha="center", va="center", transform=ax.transAxes)

    _save_both(fig, out_dir, "fig2_token_crossover")


def plot_fig3_silent_violations(summary_report: Dict[str, Any], out_dir: Path) -> None:
    """Plot stacked Violation-Free Success vs Silent-Violation Success per method."""
    methods_info = summary_report.get("methods") or []
    fig, ax = plt.subplots(figsize=(6.8, 3.8))

    if methods_info:
        labels = [m["method"] for m in methods_info]
        silent = np.asarray([float(m["silent_violation_rate"]) * 100.0 for m in methods_info])
        pass_pct = np.asarray([float(m["pass_1"]) * 100.0 for m in methods_info])
        viol_free_pass = np.maximum(0.0, pass_pct - silent)
        xs = np.arange(len(labels))

        ax.bar(xs, viol_free_pass, color=OKABE_ITO["bluish_green"], label="Violation-Free Success")
        ax.bar(xs, silent, bottom=viol_free_pass, color=OKABE_ITO["vermillion"], label="Silent-Violation Success")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=18, ha="right")
        ax.set_ylabel("Share of Trajectories (%)")
        ax.set_title("Violation-Free vs. Silent-Violation Success")
        ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, "Awaiting method summaries", ha="center", va="center", transform=ax.transAxes)

    _save_both(fig, out_dir, "fig3_silent_violations")


def plot_fig4_ablation_delta(ablation_report: Dict[str, Any], out_dir: Path) -> None:
    """Plot horizontal delta bar chart for disabling each TEWM component."""
    rows = [r for r in (ablation_report.get("rows") or []) if r.get("ablation") != "none"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True)

    if rows:
        labels = [r["ablation"] for r in rows]
        ys = np.arange(len(labels))
        d_p1 = np.asarray([float(r["delta_pass1"]) for r in rows])
        d_viol = np.asarray([float(r["delta_violations"]) for r in rows])

        ax1.barh(ys, d_p1, color=OKABE_ITO["blue"])
        ax1.axvline(0.0, color=OKABE_ITO["black"], linewidth=0.9)
        ax1.set_yticks(ys)
        ax1.set_yticklabels(labels)
        ax1.set_xlabel("$\\Delta$ pass$^1$ (vs. full TEWM)")
        ax1.set_title("Impact on Task Success")

        ax2.barh(ys, d_viol, color=OKABE_ITO["vermillion"])
        ax2.axvline(0.0, color=OKABE_ITO["black"], linewidth=0.9)
        ax2.set_xlabel("$\\Delta$ Violations / Task (vs. full TEWM)")
        ax2.set_title("Impact on Policy Violations")
    else:
        ax1.text(0.5, 0.5, "Awaiting ablation data", ha="center", va="center", transform=ax1.transAxes)
        ax2.text(0.5, 0.5, "Awaiting ablation data", ha="center", va="center", transform=ax2.transAxes)

    _save_both(fig, out_dir, "fig4_ablation_delta")


def generate_all_figures(
    summary_report_path: Path,
    ablation_report_path: Path,
    output_dir: Path,
) -> List[Path]:
    _configure_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_report = json.loads(summary_report_path.read_text(encoding="utf-8"))
    ablation_report = json.loads(ablation_report_path.read_text(encoding="utf-8"))

    plot_fig1_forgetting_curve(summary_report, output_dir)
    plot_fig2_token_crossover(summary_report, output_dir)
    plot_fig3_silent_violations(summary_report, output_dir)
    plot_fig4_ablation_delta(ablation_report, output_dir)

    stems = [
        "fig1_forgetting_curve",
        "fig2_token_crossover",
        "fig3_silent_violations",
        "fig4_ablation_delta",
    ]
    paths: List[Path] = []
    for stem in stems:
        paths.append(output_dir / f"{stem}.pdf")
        paths.append(output_dir / f"{stem}.png")
    return paths


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Okabe-Ito publication figures for TEWM.")
    parser.add_argument("--summary-report", required=True, help="Path to summary_report.json.")
    parser.add_argument("--ablation-report", required=True, help="Path to ablation_report.json.")
    parser.add_argument("--output-dir", default="paper/figures", help="Output directory for PDF/PNG.")
    args = parser.parse_args(argv)

    paths = generate_all_figures(
        Path(args.summary_report),
        Path(args.ablation_report),
        Path(args.output_dir),
    )
    for p in paths:
        print(f"[AG2] Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
