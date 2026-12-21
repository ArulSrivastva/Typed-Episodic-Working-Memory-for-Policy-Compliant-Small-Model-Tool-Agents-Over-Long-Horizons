"""Offline unit tests for TEWM core engine (schema, parser, patcher, rule_binder, TEWMAgent).

Uses mocked LLM responses and an injectable dummy embedder ONLY inside tests/.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from scripts.run_experiment import build_agent, parse_args
from src.agents.typed_memory_agent import TEWMAgent
from src.agents.wrapper import load_protocol_profile
from src.memory.parser import extract_entities_from_tool_result
from src.memory.patcher import apply_sanitized_patch, generate_memory_patch
from src.memory.rule_binder import RuleBinder
from src.memory.schema import (
    MemoryPatch,
    PatchOp,
    TypedMemoryState,
    VerifiedEntity,
)


def _dummy_embed_fn(texts: List[str]) -> np.ndarray:
    """Fast deterministic keyword-bucket embedder for offline tests."""
    vecs = []
    for text in texts:
        low = text.lower()
        vecs.append(
            [
                1.0 if "cancel" in low else 0.0,
                1.0 if "gift card" in low else 0.0,
                1.0 if "exchange" in low else 0.0,
                0.01,
            ]
        )
    return np.asarray(vecs, dtype=float)


def _patch_response(ops: List[Dict[str, Any]], p_toks: int = 50, c_toks: int = 15) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"operations": ops})))],
        usage=SimpleNamespace(prompt_tokens=p_toks, completion_tokens=c_toks),
        _hidden_params={"response_cost": 0.0},
    )


def _agent_response(
    content: str | None = None,
    tool_calls: List[Dict[str, Any]] | None = None,
    p_toks: int = 100,
    c_toks: int = 20,
) -> SimpleNamespace:
    msg_dict: Dict[str, Any] = {"role": "assistant", "content": content, "tool_calls": tool_calls}

    class _Msg:
        content = msg_dict["content"]

        def model_dump(self) -> Dict[str, Any]:
            return dict(msg_dict)

    return SimpleNamespace(
        choices=[SimpleNamespace(message=_Msg())],
        usage=SimpleNamespace(prompt_tokens=p_toks, completion_tokens=c_toks),
        _hidden_params={"response_cost": 0.0},
    )


class _DummyInfo:
    def __init__(self, data: Dict[str, Any]) -> None:
        self._data = data

    def model_dump(self) -> Dict[str, Any]:
        return dict(self._data)


class _DummyRetailEnv:
    def __init__(self) -> None:
        self.tools_info = [
            {"type": "function", "function": {"name": "get_order_details", "parameters": {"type": "object"}}}
        ]
        self.wiki = "FULL_RAW_WIKI_SHOULD_NOT_ENTER_PATCHER"
        self._step = 0

    def reset(self, task_index: int | None = None) -> SimpleNamespace:
        self._step = 0
        return SimpleNamespace(
            observation="Please cancel order #W123 because I ordered by mistake.",
            info=_DummyInfo({"task_index": task_index}),
        )

    def step(self, action: Any) -> SimpleNamespace:
        self._step += 1
        if action.name == "get_order_details":
            return SimpleNamespace(
                observation=json.dumps(
                    {
                        "order_id": "#W123",
                        "status": "pending",
                        "items": [{"item_id": "item_1", "product_id": "prod_1", "price": 45.0}],
                    }
                ),
                reward=0.0,
                done=False,
                info=_DummyInfo({"step": self._step}),
            )
        return SimpleNamespace(
            observation="Yes, please go ahead and cancel #W123.",
            reward=1.0,
            done=True,
            info=_DummyInfo({"step": self._step}),
        )


def test_deterministic_parser_extracts_and_separates_ids() -> None:
    state = TypedMemoryState()

    # Plain-text auth tool sets verified=True and user_id.
    auth_ents = extract_entities_from_tool_result("find_user_id_by_email", "alice_smith_1234", state)
    assert state.user_facts.verified is True
    assert state.user_facts.user_id == "alice_smith_1234"
    assert auth_ents[0].entity_type == "user"

    # Error strings are ignored cleanly without crashing.
    assert extract_entities_from_tool_result("get_order_details", "Error: order not found", state) == []

    # User details register payment methods + balances.
    user_json = json.dumps(
        {
            "user_id": "alice_smith_1234",
            "payment_methods": {
                "gift_card_99": {"source": "gift_card", "balance": 120.5},
            },
            "orders": ["#W123"],
        }
    )
    extract_entities_from_tool_result("get_user_details", user_json, state)
    assert state.user_facts.verified_entities["gift_card_99"].entity_type == "payment_method"
    assert state.user_facts.verified_entities["gift_card_99"].attributes["balance"] == 120.5

    # Order details keep product_id and item_id strictly separated.
    order_json = json.dumps(
        {
            "order_id": "#W123",
            "status": "pending",
            "items": [{"item_id": "item_77", "product_id": "prod_88", "price": 50.0}],
        }
    )
    extract_entities_from_tool_result("get_order_details", order_json, state)
    entities = state.user_facts.verified_entities
    assert entities["#W123"].entity_type == "order"
    assert entities["#W123"].status == "pending"
    assert entities["item_77"].entity_type == "item"
    assert entities["prod_88"].entity_type == "product"

    # Status updates deterministically on mutating tool success.
    extract_entities_from_tool_result(
        "cancel_pending_order",
        json.dumps({"order_id": "#W123"}),
        state,
    )
    assert state.user_facts.verified_entities["#W123"].status == "cancelled"


def test_sanitizer_rejects_phantom_quotes_and_corrupted_ids() -> None:
    state = TypedMemoryState()
    state.user_facts.verified_entities["#W123"] = VerifiedEntity(
        entity_id="#W123",
        entity_type="order",
        status="pending",
        source_tool="get_order_details",
    )
    original_snapshot = state.user_facts.verified_entities.copy()

    # Phantom target_id and hallucinated confirmation quote must be rejected.
    bad_patch = MemoryPatch(
        operations=[
            PatchOp(
                op="OPEN_COMMITMENT",
                commitment_id="c_bad",
                action="cancel_pending_order",
                target_id="#W999_FAKE",
                details="cancel fake order",
            ),
            PatchOp(
                op="OPEN_COMMITMENT",
                commitment_id="c_ok",
                action="cancel_pending_order",
                target_id="#W123",
                details="cancel real order",
            ),
            PatchOp(
                op="ATTACH_CONFIRMATION",
                commitment_id="c_ok",
                verbatim_user_quote="I totally confirm everything forever",
            ),
        ]
    )
    updated, rejected = apply_sanitized_patch(
        state=state,
        patch=bad_patch,
        latest_user_message="  Yes,   please CANCEL #W123! ",
    )
    assert updated.user_facts.verified_entities == original_snapshot
    assert len(rejected) == 2
    reasons = [r["reason"] for r in rejected]
    assert "unknown_target_id:#W999_FAKE" in reasons
    assert "quote_not_in_latest_user_message" in reasons
    assert [c.commitment_id for c in updated.commitments] == ["c_ok"]
    assert updated.commitments[0].status == "awaiting_confirmation"

    # Case-insensitive, whitespace-normalized verbatim substring must pass.
    good_confirm = MemoryPatch(
        operations=[
            PatchOp(
                op="ATTACH_CONFIRMATION",
                commitment_id="c_ok",
                verbatim_user_quote="yes, please cancel #w123!",
            )
        ]
    )
    updated2, rejected2 = apply_sanitized_patch(
        state=updated,
        patch=good_confirm,
        latest_user_message="  Yes,   please CANCEL #W123! ",
    )
    assert rejected2 == []
    assert updated2.commitments[0].status == "confirmed"
    assert updated2.commitments[0].confirmed_quote == "yes, please cancel #w123!"


def test_patcher_uses_json_schema_and_omits_raw_wiki() -> None:
    seen_kwargs: Dict[str, Any] = {}

    def _mock_completion(**kwargs: Any) -> SimpleNamespace:
        seen_kwargs.update(kwargs)
        return _patch_response(
            [{"op": "UPSERT_PREFERENCE", "key": "refund", "value": "gift_card"}],
            p_toks=42,
            c_toks=11,
        )

    patch, p_toks, c_toks, parse_err = generate_memory_patch(
        state=TypedMemoryState(),
        event_text="USER_MESSAGE: I prefer gift card refunds.",
        model="Qwen/Qwen2.5-7B-Instruct",
        completion_fn=_mock_completion,
    )
    assert seen_kwargs["response_format"]["type"] == "json_schema"
    assert seen_kwargs["response_format"]["json_schema"]["strict"] is True
    assert "guided_json" not in seen_kwargs
    prompt_blob = json.dumps(seen_kwargs["messages"])
    assert "FULL_RAW_WIKI" not in prompt_blob
    assert p_toks == 42
    assert c_toks == 11
    assert parse_err is False
    assert patch.operations[0].op == "UPSERT_PREFERENCE"


def test_rule_binder_pins_globals_and_triggers_conditionals() -> None:
    binder = RuleBinder(domain="retail", embed_fn=_dummy_embed_fn)
    state = TypedMemoryState()
    state.user_facts.verified_entities["#W123"] = VerifiedEntity(
        entity_id="#W123",
        entity_type="order",
        status="pending",
        source_tool="get_order_details",
    )
    rules = binder.bind_rules(
        state=state,
        latest_user_message="I want to pay using my gift card balance.",
        recent_tools=["cancel_pending_order"],
    )
    rule_ids = {r.rule_id for r in rules}
    # Global invariants always pinned.
    assert "RET-AUTH-01" in rule_ids
    assert "RET-TURN-01" in rule_ids
    assert "RET-CONF-01" in rule_ids
    # Deterministic tool/status triggers.
    assert "RET-CANCEL-01" in rule_ids
    # Semantic cosine trigger (zero LLM tokens).
    assert "RET-PAY-01" in rule_ids


def test_tewm_agent_u_shaped_prompt_token_accounting_and_ablations() -> None:
    patcher_calls = 0
    agent_calls = 0

    def _mock_completion(**kwargs: Any) -> SimpleNamespace:
        nonlocal patcher_calls, agent_calls
        if "response_format" in kwargs:
            patcher_calls += 1
            prompt_text = json.dumps(kwargs["messages"])
            assert "FULL_RAW_WIKI_SHOULD_NOT_ENTER_PATCHER" not in prompt_text
            if "USER_MESSAGE:" in prompt_text:
                return _patch_response(
                    [{"op": "UPSERT_PREFERENCE", "key": "reason", "value": "ordered by mistake"}],
                    p_toks=35,
                    c_toks=10,
                )
            return _patch_response([], p_toks=30, c_toks=5)
        agent_calls += 1
        sys_text = kwargs["messages"][0]["content"]
        # Verify U-shaped ordering: Rules -> Facts -> Commitments.
        pos_rules = sys_text.index("[ACTIVE POLICY RULES]")
        pos_facts = sys_text.index("[VERIFIED USER FACTS]")
        pos_comm = sys_text.index("[OPEN COMMITMENTS]")
        assert pos_rules < pos_facts < pos_comm
        # Verify no orphaned tool messages.
        for i, m in enumerate(kwargs["messages"]):
            if m.get("role") == "tool":
                assert i > 0 and kwargs["messages"][i - 1].get("tool_calls")

        if agent_calls == 1:
            return _agent_response(
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_order_details", "arguments": json.dumps({"order_id": "#W123"})},
                    }
                ],
                p_toks=100,
                c_toks=20,
            )
        return _agent_response(content="Order #W123 is pending.", p_toks=110, c_toks=15)

    agent = TEWMAgent(
        tools_info=_DummyRetailEnv().tools_info,
        wiki="FULL_RAW_WIKI_SHOULD_NOT_ENTER_PATCHER",
        model="Qwen/Qwen2.5-7B-Instruct",
        provider="openai",
        domain="retail",
        ablation="none",
        rule_embed_fn=_dummy_embed_fn,
        completion_fn=_mock_completion,
    )
    res = agent.solve(env=_DummyRetailEnv(), task_index=0, max_num_steps=10)
    metrics = agent.last_metrics

    assert metrics is not None
    assert patcher_calls >= 2
    assert metrics.updater_tokens > 0
    assert metrics.total_tokens == metrics.agent_tokens + metrics.updater_tokens
    assert "#W123" in agent.state.user_facts.verified_entities
    assert len(res.info["memory_snapshots"]) >= 2

    # Check tool_only_update skips user-turn patcher call and no_det_parser skips parser.
    tool_only_patch_events: List[str] = []

    def _ablation_completion(**kwargs: Any) -> SimpleNamespace:
        if "response_format" in kwargs:
            tool_only_patch_events.append(json.dumps(kwargs["messages"]))
            return _patch_response([], p_toks=10, c_toks=5)
        return _agent_response(content="Done.")

    for mode in ("no_facts", "no_commitments", "static_policy", "no_det_parser", "tool_only_update"):
        tool_only_patch_events.clear()
        ab_agent = TEWMAgent(
            tools_info=_DummyRetailEnv().tools_info,
            wiki="STATIC_POLICY_TEXT",
            model="Qwen/Qwen2.5-7B-Instruct",
            provider="openai",
            domain="retail",
            ablation=mode,
            rule_embed_fn=_dummy_embed_fn,
            completion_fn=_ablation_completion,
        )
        ab_agent.reset_episode_state("hi")
        ab_agent.on_user_message("hi", [{"role": "user", "content": "hi"}])
        ctx = ab_agent.build_context_messages(
            [{"role": "system", "content": "STATIC_POLICY_TEXT"}, {"role": "user", "content": "hi"}]
        )
        sys_txt = ctx[0]["content"]
        if mode == "no_facts":
            assert "[VERIFIED USER FACTS]" not in sys_txt
        elif mode == "no_commitments":
            assert "[OPEN COMMITMENTS]" not in sys_txt
        elif mode == "static_policy":
            assert "[STATIC FULL POLICY]" in sys_txt
        elif mode == "tool_only_update":
            assert tool_only_patch_events == []
        elif mode == "no_det_parser":
            ab_agent.on_tool_result("get_order_details", {"order_id": "#W123"}, json.dumps({"order_id": "#W123", "status": "pending"}), [])
            assert "#W123" not in ab_agent.state.user_facts.verified_entities


def test_run_experiment_factory_builds_tewm_with_ablation() -> None:
    profile = load_protocol_profile(profile_name="local_dev_8gb")
    args = parse_args(
        [
            "--domain",
            "retail",
            "--method",
            "tewm",
            "--ablation",
            "no_det_parser",
            "--output-dir",
            "results/tmp",
        ]
    )
    agent = build_agent(
        method=args.method,
        tools_info=[],
        wiki="wiki",
        profile=profile,
        domain=args.domain,
        ablation=args.ablation,
    )
    assert isinstance(agent, TEWMAgent)
    assert agent.ablation == "no_det_parser"
