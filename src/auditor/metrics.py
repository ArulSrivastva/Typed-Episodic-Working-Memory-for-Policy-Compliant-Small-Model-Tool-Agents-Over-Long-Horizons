"""Evaluation metrics and Q1-grade paired statistical significance tests.

Implements tau-bench's official combinatorial ``pass^k`` estimator
``C(c, k) / C(n, k)`` (NOT HumanEval's ``pass@k``), violation summary rates
(including ``silent_violation_rate``), paired McNemar's test, paired Wilcoxon
signed-rank test, Holm-Bonferroni correction, and 95% bootstrap CIs.
"""

from __future__ import annotations

from math import comb
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union

import numpy as np
from scipy import stats

from src.auditor.tier1_rules import AuditResult


def compute_pass_at_k(
    trajectories: Sequence[Mapping[str, Any]],
    k: int,
) -> float:
    """Compute official tau-bench ``pass^k`` = mean over tasks of C(c, k) / C(n, k)."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if not trajectories:
        return 0.0

    by_task: Dict[int, List[bool]] = {}
    for traj in trajectories:
        tid = int(traj["task_id"])
        by_task.setdefault(tid, []).append(bool(traj["success"]))

    scores: List[float] = []
    for outcomes in by_task.values():
        n = len(outcomes)
        if n < k:
            continue
        c = sum(1 for ok in outcomes if ok)
        scores.append(comb(c, k) / comb(n, k))

    if not scores:
        raise ValueError(f"No task has at least k={k} trials.")
    return float(sum(scores) / len(scores))


def summarize_compliance(
    audit_results: Sequence[Union[AuditResult, Mapping[str, Any]]],
) -> Dict[str, float]:
    """Summarize violation metrics across a list of AuditResult objects or dicts."""
    if not audit_results:
        raise ValueError("audit_results must be non-empty.")

    counts: List[int] = []
    violation_free = 0
    silent_violations = 0

    for item in audit_results:
        if isinstance(item, AuditResult):
            total_v = item.total_violations
            is_free = item.is_violation_free
            is_silent = item.is_silent_violation
        else:
            total_v = int(item["total_violations"])
            is_free = bool(item["is_violation_free"])
            is_silent = bool(item["is_silent_violation"])
        counts.append(total_v)
        violation_free += int(is_free)
        silent_violations += int(is_silent)

    n = len(counts)
    arr = np.asarray(counts, dtype=float)
    return {
        "n": float(n),
        "violations_per_task_mean": float(np.mean(arr)),
        "violations_per_task_sd": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "violation_free_rate": float(violation_free / n),
        "silent_violation_rate": float(silent_violations / n),
    }


def mcnemar_test(
    outcomes_a: Sequence[bool],
    outcomes_b: Sequence[bool],
) -> Dict[str, float]:
    """Run paired exact McNemar's test on two aligned binary outcome arrays."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError("outcomes_a and outcomes_b must have identical length.")
    if not outcomes_a:
        raise ValueError("Outcome arrays must be non-empty.")

    b = sum(1 for a, c in zip(outcomes_a, outcomes_b) if a and not c)
    c = sum(1 for a, d in zip(outcomes_a, outcomes_b) if not a and d)
    discordant = b + c

    if discordant == 0:
        return {"b": 0.0, "c": 0.0, "discordant": 0.0, "p_value": 1.0}

    result = stats.binomtest(k=min(b, c), n=discordant, p=0.5, alternative="two-sided")
    return {
        "b": float(b),
        "c": float(c),
        "discordant": float(discordant),
        "p_value": float(result.pvalue),
    }


def wilcoxon_test(
    values_a: Sequence[float],
    values_b: Sequence[float],
) -> Dict[str, float]:
    """Run paired two-sided Wilcoxon signed-rank test on continuous metrics."""
    if len(values_a) != len(values_b):
        raise ValueError("values_a and values_b must have identical length.")
    if not values_a:
        raise ValueError("Value arrays must be non-empty.")

    diffs = np.asarray(values_a, dtype=float) - np.asarray(values_b, dtype=float)
    if np.all(diffs == 0):
        return {"statistic": 0.0, "p_value": 1.0, "median_diff": 0.0}

    stat, p_val = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
    return {
        "statistic": float(stat),
        "p_value": float(p_val),
        "median_diff": float(np.median(diffs)),
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down adjustment to a family of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    for p in p_values:
        if p < 0.0 or p > 1.0:
            raise ValueError(f"Invalid p-value {p}; must be in [0, 1].")

    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p_val)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute ``(mean, ci_low, ci_high)`` via percentile bootstrap."""
    if not values:
        raise ValueError("values must be non-empty.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1).")

    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    boot_means = np.mean(arr[indices], axis=1)

    alpha = 1.0 - confidence
    low = float(np.quantile(boot_means, alpha / 2.0))
    high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return (float(np.mean(arr)), low, high)


def compare_methods_stats(
    baseline_scores: Mapping[str, Any],
    candidate_scores: Mapping[str, Any],
    alpha: float = 0.05,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare candidate vs baseline on paired binary and continuous metrics.

    Expects both mappings to contain aligned sequences:
    - ``successes`` (bool)
    - ``violations_per_task`` (int/float)
    - ``total_tokens`` (int/float)
    """
    mcn = mcnemar_test(candidate_scores["successes"], baseline_scores["successes"])
    wx_viol = wilcoxon_test(
        candidate_scores["violations_per_task"],
        baseline_scores["violations_per_task"],
    )
    wx_tok = wilcoxon_test(
        candidate_scores["total_tokens"],
        baseline_scores["total_tokens"],
    )
    adj_p = holm_bonferroni([mcn["p_value"], wx_viol["p_value"], wx_tok["p_value"]])

    return {
        "alpha": alpha,
        "mcnemar_pass1": {**mcn, "p_adjusted": adj_p[0], "significant": adj_p[0] < alpha},
        "wilcoxon_violations": {**wx_viol, "p_adjusted": adj_p[1], "significant": adj_p[1] < alpha},
        "wilcoxon_total_tokens": {**wx_tok, "p_adjusted": adj_p[2], "significant": adj_p[2] < alpha},
        "candidate_pass_ci95": bootstrap_ci(
            [1.0 if ok else 0.0 for ok in candidate_scores["successes"]],
            n_resamples=n_resamples,
            seed=seed,
        ),
        "baseline_pass_ci95": bootstrap_ci(
            [1.0 if ok else 0.0 for ok in baseline_scores["successes"]],
            n_resamples=n_resamples,
            seed=seed,
        ),
    }
