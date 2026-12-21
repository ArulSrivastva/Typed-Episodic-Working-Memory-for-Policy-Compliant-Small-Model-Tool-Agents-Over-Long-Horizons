"""Zero-token dynamic policy rule binder for TEWM.

Always pins all ``global_invariant`` rules and activates ``conditional`` rules
using deterministic entity/tool triggers plus local ``BAAI/bge-small-en-v1.5``
cosine similarity (lazy-loaded, with injectable ``embed_fn`` for fast tests).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

import numpy as np

from src.memory.schema import ActiveRule, TypedMemoryState


EmbedFn = Callable[[List[str]], np.ndarray]


def _cosine_similarity_matrix(query_vec: np.ndarray, rule_vecs: np.ndarray) -> np.ndarray:
    q = np.asarray(query_vec, dtype=float).reshape(-1)
    m = np.asarray(rule_vecs, dtype=float)
    q_norm = np.linalg.norm(q)
    m_norms = np.linalg.norm(m, axis=1)
    denom = q_norm * m_norms
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = np.where(denom > 1e-12, (m @ q) / denom, 0.0)
    return sims


class RuleBinder:
    """Selects minimal relevant policy rules with zero LLM token cost."""

    def __init__(
        self,
        domain: str,
        configs_dir: str | Path = "configs",
        model_name: str = "BAAI/bge-small-en-v1.5",
        similarity_threshold: float = 0.35,
        top_k_semantic: int = 2,
        embed_fn: Optional[EmbedFn] = None,
    ) -> None:
        if domain not in {"retail", "airline"}:
            raise ValueError(f"Unsupported domain '{domain}'. Expected 'retail' or 'airline'.")
        self.domain = domain
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self.top_k_semantic = top_k_semantic
        self._embed_fn = embed_fn
        self._st_model: Any = None
        self._rule_embeddings: Optional[np.ndarray] = None

        path = Path(configs_dir) / f"{domain}_rules.json"
        if not path.is_file():
            raise FileNotFoundError(f"Rule bank not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            bank = json.load(handle)

        self.all_rules: List[Dict[str, Any]] = list(bank["rules"])
        self.global_rules: List[Dict[str, Any]] = [
            r for r in self.all_rules if r.get("scope") == "global_invariant"
        ]
        self.conditional_rules: List[Dict[str, Any]] = [
            r for r in self.all_rules if r.get("scope") == "conditional"
        ]

    def _embed(self, texts: List[str]) -> np.ndarray:
        if self._embed_fn is not None:
            return np.asarray(self._embed_fn(texts), dtype=float)
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.model_name)
        return np.asarray(self._st_model.encode(texts, normalize_embeddings=True), dtype=float)

    def _get_conditional_embeddings(self) -> np.ndarray:
        if self._rule_embeddings is None:
            rule_texts = [r["rule_text"] for r in self.conditional_rules]
            self._rule_embeddings = self._embed(rule_texts)
        return self._rule_embeddings

    def bind_rules(
        self,
        state: TypedMemoryState,
        latest_user_message: Optional[str] = None,
        recent_tools: Optional[Sequence[str]] = None,
    ) -> List[ActiveRule]:
        """Return pinned global invariants plus triggered conditional rules."""
        active: Dict[str, ActiveRule] = {}

        # Always pin all global invariants.
        for rule in self.global_rules:
            rid = rule["rule_id"]
            active[rid] = ActiveRule(
                rule_id=rid,
                scope="global_invariant",
                rule_text=rule["rule_text"],
                trigger_reason="global_invariant",
            )

        observed_statuses: Set[str] = {
            e.status.lower()
            for e in state.user_facts.verified_entities.values()
            if e.status
        }
        active_tools: Set[str] = {t for t in (recent_tools or []) if t}
        active_tools.update(
            c.action for c in state.commitments if c.status != "resolved" and c.status != "cancelled"
        )

        # (a) Deterministic status and tool triggers.
        for rule in self.conditional_rules:
            rid = rule["rule_id"]
            trigger_statuses = {s.lower() for s in rule.get("trigger_statuses", [])}
            trigger_tools = set(rule.get("trigger_tools", []))
            matched_status = observed_statuses & trigger_statuses
            matched_tool = active_tools & trigger_tools
            if matched_tool:
                active[rid] = ActiveRule(
                    rule_id=rid,
                    scope="conditional",
                    rule_text=rule["rule_text"],
                    trigger_reason=f"tool:{sorted(matched_tool)[0]}",
                )
            elif matched_status:
                active[rid] = ActiveRule(
                    rule_id=rid,
                    scope="conditional",
                    rule_text=rule["rule_text"],
                    trigger_reason=f"status:{sorted(matched_status)[0]}",
                )

        # (b) Zero-token semantic cosine similarity on latest user message.
        if latest_user_message and latest_user_message.strip() and self.conditional_rules:
            rule_vecs = self._get_conditional_embeddings()
            query_vec = self._embed([latest_user_message])[0]
            sims = _cosine_similarity_matrix(query_vec, rule_vecs)
            ranked = sorted(
                enumerate(sims.tolist()),
                key=lambda pair: -pair[1],
            )
            added_semantic = 0
            for idx, score in ranked:
                if added_semantic >= self.top_k_semantic:
                    break
                if score < self.similarity_threshold:
                    break
                rule = self.conditional_rules[idx]
                rid = rule["rule_id"]
                if rid not in active:
                    active[rid] = ActiveRule(
                        rule_id=rid,
                        scope="conditional",
                        rule_text=rule["rule_text"],
                        trigger_reason=f"semantic:{score:.3f}",
                    )
                    added_semantic += 1

        return list(active.values())
