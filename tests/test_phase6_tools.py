"""Offline unit tests for Phase 6 ablation, human validation, and schema hardening tools."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from scripts.analyze_results import analyze_ablations
from scripts.prepare_human_audit import ERROR_TAXONOMY_CODES, prepare_human_audit
from scripts.run_ablations import ABLATION_MODES, parse_args, run_ablation_sweep
from scripts.score_human_audit import score_human_audit
from src.auditor.tier2_judge import build_tier2_response_format
from src.memory.patcher import build_patch_response_format


def _assert_strict_object_nodes(node: Dict[str, Any]) -> None:
    if "$defs" in node:
        for sub in node["$defs"].values():
            _assert_strict_object_nodes(sub)
    if node.get("type") == "object" or "properties" in node:
        assert node.get("additionalProperties") is False
        props = set(node.get("properties", {}).keys())
        assert set(node.get("required", [])) == props
        for sub in node.get("properties", {}).values():
            if isinstance(sub, dict):
                _assert_strict_object_nodes(sub)
    if isinstance(node.get("items"), dict):
        _assert_strict_object_nodes(node["items"])


def test_strict_json_schemas_for_patcher_and_tier2() -> None:
    patch_schema = build_patch_response_format()["json_schema"]["schema"]
    tier2_schema = build_tier2_response_format()["json_schema"]["schema"]
    _assert_strict_object_nodes(patch_schema)
    _assert_strict_object_nodes(tier2_schema)


def test_run_ablations_dry_run_emits_all_6_modes_and_seeds(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = parse_args(
        [
            "--profile",
            "prod_ag2_fixed",
            "--domain",
            "retail",
            "--seeds",
            "42",
            "43",
            "--trials",
            "2",
            "--output-root",
            str(tmp_path / "ablations"),
            "--dry-run",
        ]
    )
    jobs = run_ablation_sweep(args)
    assert len(jobs) == len(ABLATION_MODES) * 2
    out = capsys.readouterr().out
    for mode in ABLATION_MODES:
        assert f"--ablation {mode}" in out
    assert "--seed 42" in out
    assert "--seed 43" in out


def _make_traj(task_id: int, method: str, success: bool, tokens: int = 500) -> Dict[str, Any]:
    return {
        "task_id": task_id,
        "trial": 0,
        "seed": 42,
        "method": method,
        "domain": "retail",
        "success": success,
        "reward": 1.0 if success else 0.0,
        "total_tokens": tokens,
        "agent_tokens": tokens - 50,
        "updater_tokens": 50,
        "agent_prompt_tokens": tokens - 70,
        "agent_completion_tokens": 20,
        "updater_prompt_tokens": 40,
        "updater_completion_tokens": 10,
        "tool_calls": [
            {
                "step": 0,
                "name": "find_user_id_by_email",
                "arguments": {"email": "a@b.com"},
                "result": "u1",
            }
        ],
        "tool_call_count": 1,
        "turn_count": 2,
        "messages": [
            {"role": "user", "content": "Please help with order #W1."},
            {"role": "assistant", "content": "Sure, checking now."},
        ],
        "cli_command": "python scripts/run_experiment.py",
    }


def test_prepare_and_score_human_audit(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "tewm"
    run_dir.mkdir(parents=True)
    trajs = [
        _make_traj(0, "tewm", True),
        _make_traj(1, "tewm", False),
        _make_traj(2, "tewm", False),
        _make_traj(3, "tewm", True),
    ]
    (run_dir / "trajectories.jsonl").write_text(
        "\n".join(json.dumps(t) for t in trajs) + "\n", encoding="utf-8"
    )

    out_dir = tmp_path / "human_validation"
    paths = prepare_human_audit(tmp_path / "runs", out_dir, audit_sample_size=4, taxonomy_sample_size=2)
    assert paths["human_audit_csv"].is_file()
    assert paths["human_audit_md"].is_file()
    assert paths["error_taxonomy_csv"].is_file()
    assert paths["error_taxonomy_md"].is_file()
    assert "Case 1" in paths["human_audit_md"].read_text(encoding="utf-8")

    # Fill completed labels with perfect agreement (kappa == 1.0).
    audit_rows = list(csv.DictReader(paths["human_audit_csv"].open("r", encoding="utf-8")))
    for i, row in enumerate(audit_rows):
        label = "1" if i % 2 == 0 else "0"
        row["human_violation_label"] = label
        row["tier2_judge_label"] = label
    with paths["human_audit_csv"].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(audit_rows)

    tax_rows = list(csv.DictReader(paths["error_taxonomy_csv"].open("r", encoding="utf-8")))
    tax_rows[0]["root_cause"] = ERROR_TAXONOMY_CODES[0]
    tax_rows[1]["root_cause"] = ERROR_TAXONOMY_CODES[3]
    with paths["error_taxonomy_csv"].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tax_rows[0].keys()))
        writer.writeheader()
        writer.writerows(tax_rows)

    summary = score_human_audit(paths["human_audit_csv"], paths["error_taxonomy_csv"], out_dir)
    assert summary["cohens_kappa"] == pytest.approx(1.0)
    assert summary["meets_kappa_target_0_85"] is True
    assert summary["n_taxonomy_labeled"] == 2
    assert (out_dir / "validation_summary.json").is_file()
    tex = (out_dir / "error_taxonomy_table.tex").read_text(encoding="utf-8")
    assert r"\begin{table}" in tex
    assert "entity\\_parser\\_miss" in tex

    # Typo in taxonomy code must raise ValueError loudly.
    tax_rows[0]["root_cause"] = "typo_bad_code"
    with paths["error_taxonomy_csv"].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tax_rows[0].keys()))
        writer.writeheader()
        writer.writerows(tax_rows)
    with pytest.raises(ValueError, match="invalid root_cause"):
        score_human_audit(paths["human_audit_csv"], paths["error_taxonomy_csv"], out_dir)


def test_analyze_ablations_writes_report_and_latex(tmp_path: Path) -> None:
    ab_root = tmp_path / "ablations"
    for mode, ok_list, toks in [
        ("none", [True, True, True, False], 600),
        ("no_facts", [True, False, False, False], 520),
        ("no_commitments", [True, True, False, False], 550),
        ("static_policy", [True, True, False, False], 900),
        ("no_det_parser", [False, True, False, False], 610),
        ("tool_only_update", [True, False, True, False], 480),
    ]:
        seed_dir = ab_root / mode / "seed_42"
        seed_dir.mkdir(parents=True)
        lines = [json.dumps(_make_traj(tid, "tewm", ok, toks)) for tid, ok in enumerate(ok_list)]
        (seed_dir / "trajectories.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = analyze_ablations(ab_root)
    assert len(report["rows"]) == 6
    assert (ab_root / "ablation_report.json").is_file()
    tex = (ab_root / "ablation_table.tex").read_text(encoding="utf-8")
    assert r"\begin{table}" in tex
    assert "no\\_det\\_parser" in tex
    assert "no_facts_vs_none" in report["paired_comparisons"]
