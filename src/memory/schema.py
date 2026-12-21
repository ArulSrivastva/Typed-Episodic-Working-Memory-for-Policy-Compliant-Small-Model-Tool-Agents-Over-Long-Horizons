"""Strict Pydantic v2 schemas for Typed Episodic Working Memory (TEWM).

Uses flat ``PatchOp`` fields (avoiding nested ``oneOf``/``anyOf`` unions) so
vLLM ``xgrammar`` decodes reliably on ``Qwen/Qwen2.5-7B-Instruct``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


EntityType = Literal[
    "user",
    "order",
    "item",
    "product",
    "payment_method",
    "reservation",
    "flight",
    "certificate",
]

CommitmentStatus = Literal[
    "open",
    "awaiting_confirmation",
    "confirmed",
    "resolved",
    "cancelled",
]

PatchOpType = Literal[
    "UPSERT_PREFERENCE",
    "OPEN_COMMITMENT",
    "ATTACH_CONFIRMATION",
    "RESOLVE_COMMITMENT",
    "CANCEL_COMMITMENT",
]


class VerifiedEntity(BaseModel):
    """Immutable entity extracted deterministically from tool outputs."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str
    entity_type: EntityType
    status: Optional[str] = None
    attributes: Dict[str, Any] = Field(default_factory=dict)
    source_tool: str


class UserFacts(BaseModel):
    """Structured user identity, verified entities, and stated preferences."""

    model_config = ConfigDict(extra="forbid")

    user_id: Optional[str] = None
    verified: bool = False
    verified_entities: Dict[str, VerifiedEntity] = Field(default_factory=dict)
    preferences: Dict[str, str] = Field(default_factory=dict)


class Commitment(BaseModel):
    """Tracked action commitment and its verbatim confirmation status."""

    model_config = ConfigDict(extra="forbid")

    commitment_id: str
    action: str
    target_id: Optional[str] = None
    details: str
    status: CommitmentStatus = "open"
    confirmed_quote: Optional[str] = None


class ActiveRule(BaseModel):
    """Compact policy rule activated for the current turn."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    scope: Literal["global_invariant", "conditional"]
    rule_text: str
    trigger_reason: str


class TypedMemoryState(BaseModel):
    """Complete typed working memory state carried across an episode."""

    model_config = ConfigDict(extra="forbid")

    user_facts: UserFacts = Field(default_factory=UserFacts)
    commitments: List[Commitment] = Field(default_factory=list)
    active_policy_rules: List[ActiveRule] = Field(default_factory=list)
    turn_index: int = Field(default=0, ge=0)


class PatchOp(BaseModel):
    """Flat atomic patch operation emitted by the neural memory patcher."""

    model_config = ConfigDict(extra="forbid")

    op: PatchOpType
    key: Optional[str] = None
    value: Optional[str] = None
    commitment_id: Optional[str] = None
    action: Optional[str] = None
    target_id: Optional[str] = None
    details: Optional[str] = None
    verbatim_user_quote: Optional[str] = None


class MemoryPatch(BaseModel):
    """Batch of atomic patch operations returned in a single updater call."""

    model_config = ConfigDict(extra="forbid")

    operations: List[PatchOp] = Field(default_factory=list)
