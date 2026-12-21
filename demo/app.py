"""Interactive 3-Pane TEWM Diagnostic Memory Inspector (Streamlit).

Run with:
    streamlit run demo/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.state_adapter import (  # noqa: E402
    build_turn_token_series,
    compute_state_diff,
    discover_trajectory_files,
    get_live_policy_status,
    load_demo_trajectories,
)
from src.agents.wrapper import (  # noqa: E402
    EndpointUnreachableError,
    check_endpoint_health,
    load_protocol_profile,
)


def _render_sidebar(repo_root: Path) -> Dict[str, Any]:
    st.sidebar.title("TEWM Controls")
    mode = st.sidebar.radio(
        "Mode",
        ["Replay Trajectory (Zero-GPU Viva Mode)", "Live Agent Mode"],
        index=0,
    )
    if mode == "Live Agent Mode":
        profile_name = st.sidebar.selectbox("Profile", ["api_smoke_test", "local_dev_8gb", "prod_ag2_fixed"])
        if st.sidebar.button("Check Endpoint Health"):
            try:
                profile = load_protocol_profile(profile_name=profile_name)
                check_endpoint_health(
                    profile["agent"]["base_url"],
                    api_key=profile["agent"].get("api_key", "EMPTY"),
                    timeout=3.0,
                )
                st.sidebar.success(f"Connected to {profile['agent']['base_url']}")
            except EndpointUnreachableError as exc:
                st.sidebar.error(f"Endpoint unreachable: {exc}")
        return {"mode": "live", "profile": profile_name}

    files = discover_trajectory_files(repo_root)
    if not files:
        st.sidebar.error("No trajectory files found.")
        return {"mode": "replay", "trajectory": None, "turn": 0}

    labels = [str(f.relative_to(repo_root)) for f in files]
    selected_label = st.sidebar.selectbox("Trajectory File", labels, index=0)
    selected_path = files[labels.index(selected_label)]
    trajectories = load_demo_trajectories(selected_path)
    idx = 0
    if len(trajectories) > 1:
        idx = int(
            st.sidebar.selectbox(
                "Episode Index",
                list(range(len(trajectories))),
                format_func=lambda i: f"task={trajectories[i].get('task_id')} trial={trajectories[i].get('trial')}",
            )
        )
    traj = trajectories[idx]
    snapshots = traj.get("memory_snapshots") or []
    max_turn = max(0, len(snapshots) - 1)

    if "turn_idx" not in st.session_state:
        st.session_state["turn_idx"] = 0
    st.session_state["turn_idx"] = min(st.session_state["turn_idx"], max_turn)

    c1, c2, c3 = st.sidebar.columns(3)
    if c1.button("Prev"):
        st.session_state["turn_idx"] = max(0, st.session_state["turn_idx"] - 1)
    if c2.button("Next"):
        st.session_state["turn_idx"] = min(max_turn, st.session_state["turn_idx"] + 1)
    if c3.button("Reset"):
        st.session_state["turn_idx"] = 0

    turn = st.sidebar.slider("Turn", 0, max_turn, st.session_state["turn_idx"])
    st.session_state["turn_idx"] = turn
    return {"mode": "replay", "trajectory": traj, "turn": turn, "max_turn": max_turn}


def _render_pane1_dialogue(traj: Dict[str, Any], turn: int) -> None:
    st.subheader("Pane 1: Dialogue & Tool Calls")
    messages: List[Dict[str, Any]] = traj.get("messages") or []
    visible_limit = min(len(messages), (turn + 1) * 3)
    for msg in messages[:visible_limit]:
        role = msg.get("role", "unknown")
        if role == "system":
            continue
        if role == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                with st.expander(f"TOOL CALL: `{fn.get('name', '?')}`", expanded=False):
                    st.code(str(fn.get("arguments", "{}")), language="json")
        elif role == "tool":
            with st.expander(f"TOOL RESULT: `{msg.get('name', '?')}`", expanded=False):
                st.code(str(msg.get("content", "")), language="json")
        else:
            icon = "User" if role == "user" else "Agent"
            st.markdown(f"**{icon}:** {msg.get('content', '')}")


def _render_pane2_memory(curr_snap: Dict[str, Any], diff: Dict[str, Any]) -> None:
    st.subheader("Pane 2: Live Typed Memory State")
    state = curr_snap.get("state") or {}
    facts = state.get("user_facts") or {}
    entities = facts.get("verified_entities") or {}

    st.markdown("**Verified Entities (Immutable Provenance)**")
    if not entities:
        st.caption("No verified entities extracted yet.")
    for eid, ent in sorted(entities.items()):
        badge = "NEW" if eid in diff["added_entities"] else ("UPDATED" if eid in diff["updated_entities"] else "VERIFIED")
        st.markdown(
            f"- `{eid}` (`{ent.get('entity_type')}`, status=`{ent.get('status')}`) "
            f"— source: `{ent.get('source_tool')}` **[{badge}]**"
        )

    st.markdown("**Commitments & Verbatim Quotes**")
    comms = state.get("commitments") or []
    changed_cids = {c["commitment_id"] for c in diff["updated_commitments"]}
    if not comms:
        st.caption("No open commitments.")
    for comm in comms:
        marker = " **[CHANGED]**" if comm["commitment_id"] in changed_cids else ""
        st.markdown(
            f"- `{comm['commitment_id']}` [{comm['status']}] `{comm['action']}` "
            f"target=`{comm.get('target_id')}`{marker}"
        )
        if comm.get("confirmed_quote"):
            st.success(f"Verified quote: \"{comm['confirmed_quote']}\"")

    st.markdown("**Active Policy Rules**")
    for rule in state.get("active_policy_rules") or []:
        new_tag = " **[ACTIVATED]**" if rule["rule_id"] in diff["newly_activated_rules"] else ""
        st.markdown(
            f"- `{rule['rule_id']}` ({rule['scope']}, via `{rule['trigger_reason']}`){new_tag}"
        )

    st.markdown("**Sanitizer Gate (Rejected Patches)**")
    rejected = diff["rejected_ops"]
    if not rejected:
        st.caption("No rejected patch operations on this turn.")
    for item in rejected:
        st.warning(f"BLOCKED (`{item.get('reason')}`): `{item.get('op')}`")


def _render_pane3_diagnostics(traj: Dict[str, Any], turn: int) -> None:
    st.subheader("Pane 3: Cost & Policy Diagnostics")
    series = build_turn_token_series(traj, up_to_turn=turn)
    st.markdown("**Cumulative Tokens: TEWM vs Full History**")
    chart_data = {
        "TEWM Total (Agent + Updater)": series["tewm_total_tokens"],
        "Full History Baseline": series["full_history_baseline_tokens"],
    }
    st.line_chart(chart_data)
    st.caption(
        f"Current Turn — TEWM Agent: `{series['tewm_agent_tokens'][-1]}` | "
        f"Updater: `{series['tewm_updater_tokens'][-1]}` | "
        f"Total: `{series['tewm_total_tokens'][-1]}` vs "
        f"FullHistory: `{series['full_history_baseline_tokens'][-1]}`"
    )

    st.markdown("**Tier-1 Deterministic Policy Status**")
    status = get_live_policy_status(traj, domain=str(traj.get("domain", "retail")), up_to_turn=turn)
    if status["is_violation_free"]:
        st.success("VIOLATION-FREE (0 Tier-1 policy breaches through current turn)")
    else:
        st.error(f"{status['violation_count']} Tier-1 violation(s) detected!")
        for v in status["violations"]:
            st.markdown(f"- **`{v['rule_id']}`** (turn {v['turn_index']}): {v['evidence']}")


def main() -> None:
    st.set_page_config(page_title="TEWM 3-Pane Inspector", layout="wide")
    st.title("TEWM — Typed Episodic Working Memory Inspector")

    cfg = _render_sidebar(REPO_ROOT)
    if cfg["mode"] == "live":
        st.warning(
            f"Live Agent Mode selected (`{cfg['profile']}`). "
            "Use the sidebar health check to verify your vLLM/API endpoint. "
            "No mock completions are ever substituted."
        )
        return

    traj = cfg.get("trajectory")
    if traj is None:
        st.error("Select a valid trajectory file in the sidebar.")
        return

    if traj.get("is_synthetic_demo_fixture"):
        st.info("Synthetic Zero-GPU Viva replay fixture (`demo/sample_trajectory.json`).")

    snapshots = traj.get("memory_snapshots") or []
    turn = int(cfg["turn"])
    curr_snap = snapshots[turn] if snapshots else {"state": {}, "rejected_ops": []}
    prev_snap = snapshots[turn - 1] if (snapshots and turn > 0) else None
    diff = compute_state_diff(prev_snap, curr_snap)

    col1, col2, col3 = st.columns([1.15, 1.25, 1.0])
    with col1:
        _render_pane1_dialogue(traj, turn)
    with col2:
        _render_pane2_memory(curr_snap, diff)
    with col3:
        _render_pane3_diagnostics(traj, turn)


if __name__ == "__main__":
    main()
