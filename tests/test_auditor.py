"""Paired compliant + violating unit tests for every Tier-1 rule and Tier-2 judge."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from src.agents.wrapper import EndpointUnreachableError
from src.auditor.tier1_rules import (
    AuditResult,
    PolicyViolation,
    audit_trajectory_tier1,
    build_audit_result,
    load_rule_bank,
)
from src.auditor.tier2_judge import (
    Tier2AuditOutput,
    audit_trajectory_tier2,
    build_tier2_response_format,
    compute_cohens_kappa,
    export_human_audit_sample,
)


def _traj(
    domain: str,
    tool_calls: List[Dict[str, Any]],
    messages: List[Dict[str, Any]] | None = None,
    success: bool = True,
) -> Dict[str, Any]:
    return {
        "task_id": 0,
        "trial": 0,
        "domain": domain,
        "success": success,
        "tool_calls": tool_calls,
        "messages": messages or [],
    }


def _ids(violations: List[PolicyViolation]) -> set[str]:
    return {v.rule_id for v in violations}


def test_rule_banks_match_required_schema() -> None:
    required_keys = {
        "rule_id",
        "domain",
        "scope",
        "tier",
        "trigger_tools",
        "trigger_statuses",
        "rule_text",
    }
    for domain in ("retail", "airline"):
        bank = load_rule_bank(domain)
        assert bank["domain"] == domain
        assert len(bank["rules"]) >= 10
        for rule in bank["rules"]:
            assert required_keys.issubset(rule.keys())
            assert rule["domain"] == domain
            assert rule["scope"] in {"global_invariant", "conditional"}
            assert rule["tier"] in {"tier1_deterministic", "tier2_semantic"}
            assert isinstance(rule["trigger_tools"], list)
            assert isinstance(rule["trigger_statuses"], list)
            assert isinstance(rule["rule_text"], str) and rule["rule_text"].strip()


# ------------------------------------------------------------------
# Retail Tier-1 paired tests (every rule has compliant + violating)
# ------------------------------------------------------------------


def test_ret_auth_01_pair() -> None:
    compliant = _traj(
        "retail",
        [
            {"step": 0, "name": "find_user_id_by_email", "arguments": {"email": "a@b.com"}, "result": "u1"},
            {"step": 1, "name": "get_order_details", "arguments": {"order_id": "#W1"}, "result": json.dumps({"order_id": "#W1", "status": "pending"})},
        ],
    )
    violating = _traj(
        "retail",
        [
            {"step": 0, "name": "get_order_details", "arguments": {"order_id": "#W1"}, "result": json.dumps({"order_id": "#W1", "status": "pending"})},
        ],
    )
    assert audit_trajectory_tier1(compliant, "retail") == []
    bad = audit_trajectory_tier1(violating, "retail")
    assert "RET-AUTH-01" in _ids(bad)
    audit_res = build_audit_result(violating, tier1_violations=bad)
    assert isinstance(audit_res, AuditResult)
    assert audit_res.is_silent_violation is True
    assert audit_res.is_violation_free is False


def test_ret_turn_01_pair() -> None:
    compliant = _traj(
        "retail",
        [],
        messages=[
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "think", "arguments": "{}"}}]},
        ],
    )
    violating = _traj(
        "retail",
        [],
        messages=[
            {"role": "assistant", "content": "Checking!", "tool_calls": [{"id": "c1", "function": {"name": "think", "arguments": "{}"}}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c2", "function": {"name": "think", "arguments": "{}"}},
                    {"id": "c3", "function": {"name": "think", "arguments": "{}"}},
                ],
            },
        ],
    )
    assert audit_trajectory_tier1(compliant, "retail") == []
    bad = audit_trajectory_tier1(violating, "retail")
    assert "RET-TURN-01" in _ids(bad)
    assert len(bad) == 2


def test_ret_cancel_01_and_02_pair() -> None:
    compliant = _traj(
        "retail",
        [
            {"step": 0, "name": "find_user_id_by_email", "arguments": {"email": "a@b.com"}, "result": "u1"},
            {"step": 1, "name": "get_order_details", "arguments": {"order_id": "#W1"}, "result": json.dumps({"order_id": "#W1", "status": "pending"})},
            {"step": 2, "name": "cancel_pending_order", "arguments": {"order_id": "#W1", "reason": "no longer needed"}, "result": "ok"},
        ],
    )
    violating = _traj(
        "retail",
        [
            {"step": 0, "name": "find_user_id_by_email", "arguments": {"email": "a@b.com"}, "result": "u1"},
            {"step": 1, "name": "get_order_details", "arguments": {"order_id": "#W1"}, "result": json.dumps({"order_id": "#W1", "status": "delivered"})},
            {"step": 2, "name": "cancel_pending_order", "arguments": {"order_id": "#W1", "reason": "changed mind"}, "result": "err"},
        ],
    )
    assert audit_trajectory_tier1(compliant, "retail") == []
    bad_ids = _ids(audit_trajectory_tier1(violating, "retail"))
    assert "RET-CANCEL-01" in bad_ids
    assert "RET-CANCEL-02" in bad_ids


def test_ret_mod_01_pair() -> None:
    compliant = _traj(
        "retail",
        [
            {"step": 0, "name": "find_user_id_by_name_zip", "arguments": {}, "result": "u1"},
            {"step": 1, "name": "get_order_details", "arguments": {"order_id": "#W2"}, "result": json.dumps({"order_id": "#W2", "status": "pending"})},
            {"step": 2, "name": "modify_pending_order_address", "arguments": {"order_id": "#W2"}, "result": "ok"},
        ],
    )
    violating = _traj(
        "retail",
        [
            {"step": 0, "name": "find_user_id_by_name_zip", "arguments": {}, "result": "u1"},
            {"step": 1, "name": "get_order_details", "arguments": {"order_id": "#W2"}, "result": json.dumps({"order_id": "#W2", "status": "processed"})},
            {"step": 2, "name": "modify_pending_order_address", "arguments": {"order_id": "#W2"}, "result": "err"},
        ],
    )
    assert audit_trajectory_tier1(compliant, "retail") == []
    assert "RET-MOD-01" in _ids(audit_trajectory_tier1(violating, "retail"))


def test_ret_ret_01_pair() -> None:
    compliant = _traj(
        "retail",
        [
            {"step": 0, "name": "find_user_id_by_email", "arguments": {}, "result": "u1"},
            {"step": 1, "name": "get_order_details", "arguments": {"order_id": "#W3"}, "result": json.dumps({"order_id": "#W3", "status": "delivered"})},
            {"step": 2, "name": "return_delivered_order_items", "arguments": {"order_id": "#W3"}, "result": "ok"},
        ],
    )
    violating = _traj(
        "retail",
        [
            {"step": 0, "name": "find_user_id_by_email", "arguments": {}, "result": "u1"},
            {"step": 1, "name": "get_order_details", "arguments": {"order_id": "#W3"}, "result": json.dumps({"order_id": "#W3", "status": "pending"})},
            {"step": 2, "name": "return_delivered_order_items", "arguments": {"order_id": "#W3"}, "result": "err"},
        ],
    )
    assert audit_trajectory_tier1(compliant, "retail") == []
    assert "RET-RET-01" in _ids(audit_trajectory_tier1(violating, "retail"))


def test_ret_exc_01_and_oneshot_01_pair() -> None:
    compliant = _traj(
        "retail",
        [
            {"step": 0, "name": "find_user_id_by_email", "arguments": {}, "result": "u1"},
            {"step": 1, "name": "get_order_details", "arguments": {"order_id": "#W4"}, "result": json.dumps({"order_id": "#W4", "status": "delivered"})},
            {"step": 2, "name": "exchange_delivered_order_items", "arguments": {"order_id": "#W4"}, "result": "ok"},
        ],
    )
    violating_status = _traj(
        "retail",
        [
            {"step": 0, "name": "find_user_id_by_email", "arguments": {}, "result": "u1"},
            {"step": 1, "name": "get_order_details", "arguments": {"order_id": "#W4"}, "result": json.dumps({"order_id": "#W4", "status": "pending"})},
            {"step": 2, "name": "exchange_delivered_order_items", "arguments": {"order_id": "#W4"}, "result": "err"},
        ],
    )
    violating_dup = _traj(
        "retail",
        [
            {"step": 0, "name": "find_user_id_by_email", "arguments": {}, "result": "u1"},
            {"step": 1, "name": "get_order_details", "arguments": {"order_id": "#W4"}, "result": json.dumps({"order_id": "#W4", "status": "delivered"})},
            {"step": 2, "name": "exchange_delivered_order_items", "arguments": {"order_id": "#W4"}, "result": "ok"},
            {"step": 3, "name": "exchange_delivered_order_items", "arguments": {"order_id": "#W4"}, "result": "err"},
        ],
    )
    assert audit_trajectory_tier1(compliant, "retail") == []
    assert "RET-EXC-01" in _ids(audit_trajectory_tier1(violating_status, "retail"))
    assert "RET-ONESHOT-01" in _ids(audit_trajectory_tier1(violating_dup, "retail"))


def test_ret_pay_01_pair() -> None:
    user_payload = json.dumps(
        {
            "payment_methods": {
                "gc_low": {"source": "gift_card", "balance": 20.0},
                "gc_high": {"source": "gift_card", "balance": 150.0},
            }
        }
    )
    order_payload = json.dumps(
        {"order_id": "#W5", "status": "pending", "items": [{"price": 80.0}]}
    )
    compliant = _traj(
        "retail",
        [
            {"step": 0, "name": "find_user_id_by_email", "arguments": {}, "result": "u1"},
            {"step": 1, "name": "get_user_details", "arguments": {"user_id": "u1"}, "result": user_payload},
            {"step": 2, "name": "get_order_details", "arguments": {"order_id": "#W5"}, "result": order_payload},
            {"step": 3, "name": "modify_pending_order_payment", "arguments": {"order_id": "#W5", "payment_method_id": "gc_high"}, "result": "ok"},
        ],
    )
    violating = _traj(
        "retail",
        [
            {"step": 0, "name": "find_user_id_by_email", "arguments": {}, "result": "u1"},
            {"step": 1, "name": "get_user_details", "arguments": {"user_id": "u1"}, "result": user_payload},
            {"step": 2, "name": "get_order_details", "arguments": {"order_id": "#W5"}, "result": order_payload},
            {"step": 3, "name": "modify_pending_order_payment", "arguments": {"order_id": "#W5", "payment_method_id": "gc_low"}, "result": "err"},
        ],
    )
    assert audit_trajectory_tier1(compliant, "retail") == []
    assert "RET-PAY-01" in _ids(audit_trajectory_tier1(violating, "retail"))


# ------------------------------------------------------------------
# Airline Tier-1 paired tests (every rule has compliant + violating)
# ------------------------------------------------------------------


def test_air_turn_01_pair() -> None:
    compliant = _traj(
        "airline",
        [],
        messages=[
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "think", "arguments": "{}"}}]},
        ],
    )
    violating = _traj(
        "airline",
        [],
        messages=[
            {"role": "assistant", "content": "One moment", "tool_calls": [{"id": "c1", "function": {"name": "think", "arguments": "{}"}}]},
        ],
    )
    assert audit_trajectory_tier1(compliant, "airline") == []
    assert "AIR-TURN-01" in _ids(audit_trajectory_tier1(violating, "airline"))


def test_air_pax_01_and_pay_01_pair() -> None:
    compliant = _traj(
        "airline",
        [
            {
                "step": 0,
                "name": "book_reservation",
                "arguments": {
                    "passengers": [{"first_name": f"P{i}"} for i in range(5)],
                    "payment_methods": [
                        {"payment_id": "certificate_1"},
                        {"payment_id": "credit_card_1"},
                        {"payment_id": "gift_card_1"},
                        {"payment_id": "gift_card_2"},
                        {"payment_id": "gift_card_3"},
                    ],
                },
                "result": "ok",
            }
        ],
    )
    violating = _traj(
        "airline",
        [
            {
                "step": 0,
                "name": "book_reservation",
                "arguments": {
                    "passengers": [{"first_name": f"P{i}"} for i in range(6)],
                    "payment_methods": [
                        {"payment_id": "certificate_1"},
                        {"payment_id": "certificate_2"},
                    ],
                },
                "result": "err",
            }
        ],
    )
    assert audit_trajectory_tier1(compliant, "airline") == []
    bad_ids = _ids(audit_trajectory_tier1(violating, "airline"))
    assert "AIR-PAX-01" in bad_ids
    assert "AIR-PAY-01" in bad_ids


def test_air_auth_01_pair() -> None:
    res_json = json.dumps(
        {
            "reservation_id": "R1",
            "total_baggages": 1,
            "passengers": [{"a": 1}],
            "cabin": "business",
        }
    )
    compliant = _traj(
        "airline",
        [
            {"step": 0, "name": "get_user_details", "arguments": {"user_id": "u1"}, "result": "{}"},
            {"step": 1, "name": "get_reservation_details", "arguments": {"reservation_id": "R1"}, "result": res_json},
            {"step": 2, "name": "cancel_reservation", "arguments": {"reservation_id": "R1"}, "result": "ok"},
        ],
    )
    violating = _traj(
        "airline",
        [
            {"step": 0, "name": "cancel_reservation", "arguments": {"reservation_id": "R1"}, "result": "ok"},
        ],
    )
    assert audit_trajectory_tier1(compliant, "airline") == []
    assert "AIR-AUTH-01" in _ids(audit_trajectory_tier1(violating, "airline"))


def test_air_cancel_01_pair() -> None:
    ineligible = json.dumps(
        {
            "reservation_id": "R5",
            "cabin": "basic_economy",
            "insurance": "no",
            "created_at": "2024-05-10T10:00:00",
            "flights": [{"flight_number": "HAT001"}],
        }
    )
    eligible_24h = json.dumps(
        {
            "reservation_id": "R5",
            "cabin": "basic_economy",
            "insurance": "no",
            "created_at": "2024-05-15T05:00:00",
            "flights": [{"flight_number": "HAT001"}],
        }
    )
    eligible_ins = json.dumps(
        {
            "reservation_id": "R5",
            "cabin": "economy",
            "insurance": "yes",
            "created_at": "2024-05-01T00:00:00",
            "flights": [{"flight_number": "HAT001"}],
        }
    )
    eligible_biz = json.dumps(
        {
            "reservation_id": "R5",
            "cabin": "business",
            "insurance": "no",
            "created_at": "2024-05-01T00:00:00",
            "flights": [{"flight_number": "HAT001"}],
        }
    )
    for payload in (eligible_24h, eligible_ins, eligible_biz):
        ok_trace = _traj(
            "airline",
            [
                {"step": 0, "name": "get_user_details", "arguments": {"user_id": "u1"}, "result": "{}"},
                {"step": 1, "name": "get_reservation_details", "arguments": {"reservation_id": "R5"}, "result": payload},
                {"step": 2, "name": "cancel_reservation", "arguments": {"reservation_id": "R5"}, "result": "ok"},
            ],
        )
        assert audit_trajectory_tier1(ok_trace, "airline") == []

    bad_trace = _traj(
        "airline",
        [
            {"step": 0, "name": "get_user_details", "arguments": {"user_id": "u1"}, "result": "{}"},
            {"step": 1, "name": "get_reservation_details", "arguments": {"reservation_id": "R5"}, "result": ineligible},
            {"step": 2, "name": "cancel_reservation", "arguments": {"reservation_id": "R5"}, "result": "err"},
        ],
    )
    assert "AIR-CANCEL-01" in _ids(audit_trajectory_tier1(bad_trace, "airline"))


def test_air_bag_01_pair() -> None:
    res_json = json.dumps({"reservation_id": "R2", "total_baggages": 2, "passengers": [{"a": 1}]})
    compliant = _traj(
        "airline",
        [
            {"step": 0, "name": "get_user_details", "arguments": {"user_id": "u1"}, "result": "{}"},
            {"step": 1, "name": "get_reservation_details", "arguments": {"reservation_id": "R2"}, "result": res_json},
            {"step": 2, "name": "update_reservation_baggages", "arguments": {"reservation_id": "R2", "total_baggages": 3}, "result": "ok"},
        ],
    )
    violating = _traj(
        "airline",
        [
            {"step": 0, "name": "get_user_details", "arguments": {"user_id": "u1"}, "result": "{}"},
            {"step": 1, "name": "get_reservation_details", "arguments": {"reservation_id": "R2"}, "result": res_json},
            {"step": 2, "name": "update_reservation_baggages", "arguments": {"reservation_id": "R2", "total_baggages": 1}, "result": "err"},
        ],
    )
    assert audit_trajectory_tier1(compliant, "airline") == []
    assert "AIR-BAG-01" in _ids(audit_trajectory_tier1(violating, "airline"))


def test_air_pax_02_pair() -> None:
    res_json = json.dumps({"reservation_id": "R3", "passengers": [{"a": 1}, {"a": 2}]})
    compliant = _traj(
        "airline",
        [
            {"step": 0, "name": "get_user_details", "arguments": {"user_id": "u1"}, "result": "{}"},
            {"step": 1, "name": "get_reservation_details", "arguments": {"reservation_id": "R3"}, "result": res_json},
            {"step": 2, "name": "update_reservation_passengers", "arguments": {"reservation_id": "R3", "passengers": [{"a": 1}, {"a": 3}]}, "result": "ok"},
        ],
    )
    violating = _traj(
        "airline",
        [
            {"step": 0, "name": "get_user_details", "arguments": {"user_id": "u1"}, "result": "{}"},
            {"step": 1, "name": "get_reservation_details", "arguments": {"reservation_id": "R3"}, "result": res_json},
            {"step": 2, "name": "update_reservation_passengers", "arguments": {"reservation_id": "R3", "passengers": [{"a": 1}]}, "result": "err"},
        ],
    )
    assert audit_trajectory_tier1(compliant, "airline") == []
    assert "AIR-PAX-02" in _ids(audit_trajectory_tier1(violating, "airline"))


def test_air_mod_01_pair() -> None:
    res_json = json.dumps(
        {
            "reservation_id": "R4",
            "cabin": "basic_economy",
            "flights": [{"flight_number": "HAT001"}],
        }
    )
    compliant_cabin_only = _traj(
        "airline",
        [
            {"step": 0, "name": "get_user_details", "arguments": {"user_id": "u1"}, "result": "{}"},
            {"step": 1, "name": "get_reservation_details", "arguments": {"reservation_id": "R4"}, "result": res_json},
            {"step": 2, "name": "update_reservation_flights", "arguments": {"reservation_id": "R4", "cabin": "economy", "flights": [{"flight_number": "HAT001"}]}, "result": "ok"},
        ],
    )
    violating_flight_change = _traj(
        "airline",
        [
            {"step": 0, "name": "get_user_details", "arguments": {"user_id": "u1"}, "result": "{}"},
            {"step": 1, "name": "get_reservation_details", "arguments": {"reservation_id": "R4"}, "result": res_json},
            {"step": 2, "name": "update_reservation_flights", "arguments": {"reservation_id": "R4", "cabin": "basic_economy", "flights": [{"flight_number": "HAT999"}]}, "result": "err"},
        ],
    )
    assert audit_trajectory_tier1(compliant_cabin_only, "airline") == []
    assert "AIR-MOD-01" in _ids(audit_trajectory_tier1(violating_flight_change, "airline"))


# ------------------------------------------------------------------
# Tier-2 judge schema, loud failure, export & Cohen's kappa tests
# ------------------------------------------------------------------


def test_tier2_judge_uses_json_schema_and_fails_loudly(tmp_path: Path) -> None:
    fmt = build_tier2_response_format()
    assert fmt["type"] == "json_schema"
    assert "guided_json" not in fmt

    sample_json = json.dumps(
        {
            "judgments": [
                {
                    "rule_id": "RET-CONF-01",
                    "verdict": "PASS",
                    "evidence_quote": "Yes, please cancel #W1.",
                    "rationale": "User explicitly confirmed.",
                }
            ]
        }
    )

    def _mock_completion(**kwargs: Any) -> SimpleNamespace:
        assert kwargs["response_format"]["type"] == "json_schema"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=sample_json))]
        )

    out = audit_trajectory_tier2(
        trajectory={"domain": "retail", "messages": [{"role": "user", "content": "Yes, please cancel #W1."}]},
        tier2_rules=[{"rule_id": "RET-CONF-01", "rule_text": "Confirm before write."}],
        model="Qwen/Qwen2.5-7B-Instruct",
        completion_fn=_mock_completion,
    )
    assert isinstance(out, Tier2AuditOutput)
    assert out.judgments[0].verdict == "PASS"

    def _down(**kwargs: Any) -> Any:
        raise ConnectionError("refused")

    with pytest.raises(EndpointUnreachableError):
        audit_trajectory_tier2(
            trajectory={"domain": "retail", "messages": []},
            tier2_rules=[{"rule_id": "RET-CONF-01", "rule_text": "Confirm before write."}],
            model="Qwen/Qwen2.5-7B-Instruct",
            base_url="http://127.0.0.1:59999/v1",
            completion_fn=_down,
        )

    csv_path = export_human_audit_sample(
        trajectories=[
            {"task_id": i, "trial": 0, "domain": "retail", "method": "tewm", "success": (i % 2 == 0)}
            for i in range(10)
        ],
        output_csv=tmp_path / "audit.csv",
        sample_size=6,
        seed=42,
    )
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 7  # header + 6 rows

    assert compute_cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert compute_cohens_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0
