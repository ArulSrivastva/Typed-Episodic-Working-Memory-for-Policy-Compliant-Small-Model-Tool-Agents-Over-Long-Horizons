"""Unit tests for src/auditor/metrics.py on exact hand-verified analytical values."""

from __future__ import annotations

import pytest

from src.auditor.metrics import (
    bootstrap_ci,
    compare_methods_stats,
    compute_pass_at_k,
    holm_bonferroni,
    mcnemar_test,
    summarize_compliance,
    wilcoxon_test,
)
from src.auditor.tier1_rules import AuditResult, PolicyViolation


def test_pass_at_k_matches_tau_bench_combinatorial_estimator() -> None:
    # Task 0: 4/4 pass -> C(4,1)/C(4,1)=1.0, C(4,4)/C(4,4)=1.0
    # Task 1: 2/4 pass -> C(2,1)/C(4,1)=0.5, C(2,4)/C(4,4)=0.0
    # Task 2: 0/4 pass -> 0.0, 0.0
    trajectories = [
        {"task_id": 0, "trial": t, "success": True} for t in range(4)
    ] + [
        {"task_id": 1, "trial": t, "success": (t < 2)} for t in range(4)
    ] + [
        {"task_id": 2, "trial": t, "success": False} for t in range(4)
    ]
    assert compute_pass_at_k(trajectories, k=1) == pytest.approx(0.5)
    assert compute_pass_at_k(trajectories, k=4) == pytest.approx(1.0 / 3.0)


def test_summarize_compliance_silent_violations() -> None:
    v = PolicyViolation(rule_id="RET-AUTH-01", turn_index=0, tool_name="get_order_details", evidence="no auth")
    results = [
        AuditResult(task_id=0, trial=0, domain="retail", tier1_violations=[], tier2_violations=[], total_violations=0, is_violation_free=True, is_silent_violation=False),
        AuditResult(task_id=1, trial=0, domain="retail", tier1_violations=[v, v], tier2_violations=[], total_violations=2, is_violation_free=False, is_silent_violation=True),
        AuditResult(task_id=2, trial=0, domain="retail", tier1_violations=[v], tier2_violations=[], total_violations=1, is_violation_free=False, is_silent_violation=False),
        AuditResult(task_id=3, trial=0, domain="retail", tier1_violations=[], tier2_violations=[], total_violations=0, is_violation_free=True, is_silent_violation=False),
    ]
    summary = summarize_compliance(results)
    assert summary["n"] == 4.0
    assert summary["violations_per_task_mean"] == pytest.approx(0.75)
    assert summary["violation_free_rate"] == pytest.approx(0.5)
    assert summary["silent_violation_rate"] == pytest.approx(0.25)


def test_mcnemar_exact_binomial() -> None:
    # 10 discordant pairs all favoring A -> exact two-sided p = 2 / 2^10
    a = [True] * 10 + [False] * 5
    b = [False] * 10 + [False] * 5
    res = mcnemar_test(a, b)
    assert res["b"] == 10.0
    assert res["c"] == 0.0
    assert res["p_value"] == pytest.approx(2.0 / (2**10))


def test_mcnemar_identical_returns_one() -> None:
    res = mcnemar_test([True, False, True], [True, False, True])
    assert res["discordant"] == 0.0
    assert res["p_value"] == 1.0


def test_wilcoxon_and_holm_bonferroni() -> None:
    a = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    b = [2.0, 3.0, 1.0, 4.0, 2.0, 5.0]
    wx = wilcoxon_test(a, b)
    assert wx["p_value"] < 0.05
    assert wx["median_diff"] < 0.0

    wx_same = wilcoxon_test(b, b)
    assert wx_same["p_value"] == 1.0

    adj = holm_bonferroni([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_bootstrap_ci_and_compare_methods_stats() -> None:
    mean, lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_resamples=2000, seed=42)
    assert mean == pytest.approx(3.0)
    assert lo <= mean <= hi

    baseline = {
        "successes": [True] * 2 + [False] * 8,
        "violations_per_task": [2] * 10,
        "total_tokens": [1000] * 10,
    }
    candidate = {
        "successes": [True] * 8 + [False] * 2,
        "violations_per_task": [0] * 10,
        "total_tokens": [500] * 10,
    }
    cmp_res = compare_methods_stats(baseline, candidate, alpha=0.05, n_resamples=1000, seed=42)
    assert cmp_res["alpha"] == 0.05
    assert "p_adjusted" in cmp_res["mcnemar_pass1"]
    assert "significant" in cmp_res["mcnemar_pass1"]
    assert cmp_res["wilcoxon_violations"]["p_adjusted"] < 0.05
    assert cmp_res["wilcoxon_violations"]["significant"] is True
