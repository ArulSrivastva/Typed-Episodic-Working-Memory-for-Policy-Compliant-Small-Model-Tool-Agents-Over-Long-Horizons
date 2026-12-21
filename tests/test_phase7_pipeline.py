"""Offline unit tests for Phase 7 figure generation, Elsevier paper integrity, and script syntax."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from scripts.plot_figures import generate_all_figures


def test_plot_figures_generates_all_pdf_and_png(tmp_path: Path) -> None:
    summary = {
        "methods": [
            {"method": "full_history", "pass_1": 0.45, "silent_violation_rate": 0.12},
            {"method": "sliding_window", "pass_1": 0.35, "silent_violation_rate": 0.15},
            {"method": "summary_every_k", "pass_1": 0.40, "silent_violation_rate": 0.10},
            {"method": "memgpt_paging", "pass_1": 0.42, "silent_violation_rate": 0.08},
            {"method": "tewm", "pass_1": 0.58, "silent_violation_rate": 0.03},
        ],
        "horizon_curves": {
            "full_history": {
                "horizons": [10, 20, 30, 40],
                "pass_1": [0.55, 0.42, 0.31, 0.22],
                "pass_1_ci_low": [0.48, 0.35, 0.24, 0.15],
                "pass_1_ci_high": [0.62, 0.49, 0.38, 0.29],
                "violations_per_task": [0.4, 0.9, 1.4, 2.0],
            },
            "tewm": {
                "horizons": [10, 20, 30, 40],
                "pass_1": [0.60, 0.57, 0.54, 0.51],
                "pass_1_ci_low": [0.53, 0.50, 0.47, 0.44],
                "pass_1_ci_high": [0.67, 0.64, 0.61, 0.58],
                "violations_per_task": [0.2, 0.25, 0.3, 0.35],
            },
        },
        "token_curves": {
            "full_history": {
                "turns": [5, 10, 15, 20, 25],
                "cumulative_total_tokens": [1000, 3000, 6500, 12000, 19500],
            },
            "tewm": {
                "turns": [5, 10, 15, 20, 25],
                "cumulative_total_tokens": [2200, 4200, 6200, 8200, 10200],
                "cumulative_agent_tokens": [1500, 3000, 4500, 6000, 7500],
            },
        },
    }
    ablation = {
        "rows": [
            {"ablation": "none", "delta_pass1": 0.0, "delta_violations": 0.0},
            {"ablation": "no_facts", "delta_pass1": -0.08, "delta_violations": 0.45},
            {"ablation": "no_commitments", "delta_pass1": -0.06, "delta_violations": 0.55},
            {"ablation": "static_policy", "delta_pass1": -0.04, "delta_violations": 0.20},
            {"ablation": "no_det_parser", "delta_pass1": -0.11, "delta_violations": 0.80},
            {"ablation": "tool_only_update", "delta_pass1": -0.05, "delta_violations": 0.30},
        ]
    }
    sum_path = tmp_path / "summary_report.json"
    ab_path = tmp_path / "ablation_report.json"
    sum_path.write_text(json.dumps(summary), encoding="utf-8")
    ab_path.write_text(json.dumps(ablation), encoding="utf-8")

    out_dir = tmp_path / "figures"
    paths = generate_all_figures(sum_path, ab_path, out_dir)
    assert len(paths) == 8
    for p in paths:
        assert p.is_file()
        assert p.stat().st_size > 1000


def test_paper_citations_and_elsevier_declarations() -> None:
    tex = Path("paper/main.tex").read_text(encoding="utf-8")
    bib = Path("paper/references.bib").read_text(encoding="utf-8")

    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cite_keys = set()
    for group in re.findall(r"\\cite\{([^}]+)\}", tex):
        for key in group.split(","):
            cite_keys.add(key.strip())

    # All 4 mandatory seed papers must be cited.
    mandatory = {
        "packer2023memgpt",
        "shinn2023reflexion",
        "liu2024lost",
        "yao2024taubench",
    }
    assert mandatory.issubset(cite_keys)
    # Every \cite{} key must resolve to paper/references.bib.
    missing = sorted(cite_keys - bib_keys)
    assert missing == [], f"Missing BibTeX entries: {missing}"

    # Mandatory Elsevier front/back matter declarations.
    assert r"\begin{highlights}" in tex
    assert "CRediT authorship contribution statement" in tex
    assert "Declaration of generative AI and AI-assisted technologies" in tex
    assert "Declaration of competing interest" in tex
    assert "Data and code availability" in tex


def test_reproduce_all_shell_syntax() -> None:
    script = Path("scripts/reproduce_all.sh")
    assert script.is_file()
    result = subprocess.run(
        ["wsl", "bash", "-n", "scripts/reproduce_all.sh"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"bash -n failed: {result.stderr}"
