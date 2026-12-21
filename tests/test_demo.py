"""Offline unit tests and headless AppTest smoke check for Phase 8 demo/."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from demo.state_adapter import (
    build_turn_token_series,
    compute_state_diff,
    get_live_policy_status,
    load_demo_trajectories,
)

SAMPLE_PATH = Path("demo/sample_trajectory.json")


def test_sample_trajectory_loads_and_diff_detects_changes() -> None:
    trajs = load_demo_trajectories(SAMPLE_PATH)
    assert len(trajs) == 1
    traj = trajs[0]
    assert traj["is_synthetic_demo_fixture"] is True

    snaps = traj["memory_snapshots"]
    assert len(snaps) == 5

    # Turn 2 adds #W40812, item_9102, prod_441, activates conditional rules, and blocks 2 bad ops.
    diff_t2 = compute_state_diff(snaps[1], snaps[2])
    assert "#W40812" in diff_t2["added_entities"]
    assert "item_9102" in diff_t2["added_entities"]
    assert "prod_441" in diff_t2["added_entities"]
    assert "RET-CANCEL-01" in diff_t2["newly_activated_rules"]
    assert len(diff_t2["rejected_ops"]) == 2

    # Turn 3 confirms commitment with verbatim quote.
    diff_t3 = compute_state_diff(snaps[2], snaps[3])
    assert any(c["status"] == "confirmed" for c in diff_t3["updated_commitments"])
    assert any(c["confirmed_quote"] for c in diff_t3["updated_commitments"])


def test_token_series_and_live_policy_status() -> None:
    traj = load_demo_trajectories(SAMPLE_PATH)[0]
    series = build_turn_token_series(traj, up_to_turn=4)
    assert len(series["turns"]) == 5
    assert series["tewm_total_tokens"][-1] == (
        series["tewm_agent_tokens"][-1] + series["tewm_updater_tokens"][-1]
    )
    # By turn 4, TEWM total is cheaper than FullHistory baseline in the demo fixture.
    assert series["tewm_total_tokens"][-1] < series["full_history_baseline_tokens"][-1]

    # Compliant sample trajectory passes Tier-1 audit at every turn prefix.
    for turn in range(5):
        status = get_live_policy_status(traj, domain="retail", up_to_turn=turn)
        assert status["is_violation_free"] is True

    # Mutated prefix calling get_order_details before auth must flag RET-AUTH-01.
    bad_traj = {
        **traj,
        "tool_calls": [
            {
                "step": 0,
                "name": "get_order_details",
                "arguments": {"order_id": "#W40812"},
                "result": "{}",
            }
        ],
    }
    bad_status = get_live_policy_status(bad_traj, domain="retail", up_to_turn=0)
    assert bad_status["is_violation_free"] is False
    assert any(v["rule_id"] == "RET-AUTH-01" for v in bad_status["violations"])


def test_streamlit_app_renders_headlessly_without_exceptions() -> None:
    app_path = Path(__file__).resolve().parent.parent / "demo" / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=20)
    assert not at.exception
    assert len(at.subheader) == 3
