"""Schema-constrained neural memory patcher and deterministic sanitizer gate.

Uses OpenAI-compatible ``response_format={"type": "json_schema", ...}`` (never
deprecated vLLM ``guided_json``). Never passes the full raw ``wiki.md`` into
the patcher prompt.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from litellm import completion as litellm_completion
from pydantic import ValidationError

from src.agents.wrapper import (
    EndpointUnreachableError,
    enforce_strict_json_schema,
    extract_usage_tokens,
)
from src.memory.schema import Commitment, MemoryPatch, TypedMemoryState


def _normalize_text(text: str) -> str:
    """Lowercase and collapse consecutive whitespace for verbatim quote checks."""
    return re.sub(r"\s+", " ", text.strip().lower())


def build_patch_response_format() -> Dict[str, Any]:
    """Return strict OpenAI-compatible JSON schema response_format for MemoryPatch."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "memory_patch",
            "schema": enforce_strict_json_schema(MemoryPatch.model_json_schema()),
            "strict": True,
        },
    }


def build_patcher_prompt(
    state: TypedMemoryState,
    event_text: str,
) -> List[Dict[str, str]]:
    """Construct a compact patcher prompt without the full raw wiki.md."""
    compact_state = {
        "verified_entity_ids": sorted(state.user_facts.verified_entities.keys()),
        "preferences": state.user_facts.preferences,
        "commitments": [c.model_dump() for c in state.commitments],
    }
    system_prompt = (
        "You are a precise episodic memory patcher. Emit ONLY atomic patch ops "
        "in JSON matching the provided schema. "
        "Valid ops: UPSERT_PREFERENCE, OPEN_COMMITMENT, ATTACH_CONFIRMATION, "
        "RESOLVE_COMMITMENT, CANCEL_COMMITMENT. "
        "NEVER fabricate entity IDs or confirmation quotes. "
        "For ATTACH_CONFIRMATION, verbatim_user_quote MUST be copied word-for-word "
        "from the latest user message. If no memory update is needed, return "
        '{"operations": []}.'
    )
    user_prompt = (
        f"Current compact memory state:\n{json.dumps(compact_state)}\n\n"
        f"Latest event:\n{event_text}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def generate_memory_patch(
    state: TypedMemoryState,
    event_text: str,
    model: str,
    provider: str = "openai",
    base_url: Optional[str] = None,
    api_key: str = "EMPTY",
    temperature: float = 0.0,
    completion_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[MemoryPatch, int, int, bool]:
    """Call the updater model to emit a structured ``MemoryPatch``.

    Returns ``(patch, prompt_tokens, completion_tokens, parse_error)``.
    Raises ``EndpointUnreachableError`` loudly if the endpoint is unreachable.
    """
    fn = completion_fn or litellm_completion
    messages = build_patcher_prompt(state, event_text)
    kwargs: Dict[str, Any] = {
        "model": model,
        "custom_llm_provider": provider,
        "messages": messages,
        "temperature": temperature,
        "response_format": build_patch_response_format(),
    }
    if base_url:
        kwargs["api_base"] = base_url
        kwargs["api_key"] = api_key

    try:
        response = fn(**kwargs)
    except EndpointUnreachableError:
        raise
    except (ConnectionError, TimeoutError, OSError) as exc:
        raise EndpointUnreachableError(
            f"Memory patcher endpoint unreachable at {base_url}: {exc}"
        ) from exc

    prompt_tokens, completion_tokens = extract_usage_tokens(response)
    raw_content = response.choices[0].message.content or ""
    try:
        patch = MemoryPatch.model_validate_json(raw_content)
        return (patch, prompt_tokens, completion_tokens, False)
    except (ValidationError, ValueError, TypeError):
        return (MemoryPatch(operations=[]), prompt_tokens, completion_tokens, True)


def _find_commitment(
    commitments: List[Commitment],
    commitment_id: Optional[str],
) -> Optional[Commitment]:
    if not commitment_id:
        return None
    for item in commitments:
        if item.commitment_id == commitment_id:
            return item
    return None


def apply_sanitized_patch(
    state: TypedMemoryState,
    patch: MemoryPatch,
    latest_user_message: Optional[str],
) -> Tuple[TypedMemoryState, List[Dict[str, Any]]]:
    """Validate and apply atomic patch ops without ever touching verified_entities.

    Returns ``(updated_state, rejected_ops)``.
    """
    updated = state.model_copy(deep=True)
    rejected_ops: List[Dict[str, Any]] = []
    verified_ids = set(updated.user_facts.verified_entities.keys())
    norm_user = _normalize_text(latest_user_message) if latest_user_message else ""

    for op in patch.operations:
        if op.op == "UPSERT_PREFERENCE":
            key = (op.key or "").strip()
            value = (op.value or "").strip()
            if not key or not value:
                rejected_ops.append(
                    {"op": op.model_dump(), "reason": "missing_preference_key_or_value"}
                )
                continue
            updated.user_facts.preferences[key] = value
            continue

        if op.op == "OPEN_COMMITMENT":
            cid = (op.commitment_id or "").strip()
            action = (op.action or "").strip()
            details = (op.details or "").strip()
            target_id = op.target_id.strip() if isinstance(op.target_id, str) and op.target_id.strip() else None
            if not cid or not action:
                rejected_ops.append(
                    {"op": op.model_dump(), "reason": "missing_commitment_id_or_action"}
                )
                continue
            # Sanitizer Rule 2: block phantom/corrupted entity IDs.
            if target_id is not None and verified_ids and target_id not in verified_ids:
                rejected_ops.append(
                    {
                        "op": op.model_dump(),
                        "reason": f"unknown_target_id:{target_id}",
                    }
                )
                continue
            existing = _find_commitment(updated.commitments, cid)
            if existing is not None:
                existing.action = action
                existing.target_id = target_id
                existing.details = details or existing.details
            else:
                updated.commitments.append(
                    Commitment(
                        commitment_id=cid,
                        action=action,
                        target_id=target_id,
                        details=details,
                        status="awaiting_confirmation",
                    )
                )
            continue

        if op.op == "ATTACH_CONFIRMATION":
            quote = op.verbatim_user_quote
            if not quote or not quote.strip():
                rejected_ops.append(
                    {"op": op.model_dump(), "reason": "missing_verbatim_user_quote"}
                )
                continue
            # Sanitizer Rule 1: require exact normalized substring match in user utterance.
            norm_quote = _normalize_text(quote)
            if not norm_user or norm_quote not in norm_user:
                rejected_ops.append(
                    {
                        "op": op.model_dump(),
                        "reason": "quote_not_in_latest_user_message",
                    }
                )
                continue
            target = _find_commitment(updated.commitments, op.commitment_id)
            if target is None:
                rejected_ops.append(
                    {
                        "op": op.model_dump(),
                        "reason": f"commitment_not_found:{op.commitment_id}",
                    }
                )
                continue
            target.status = "confirmed"
            target.confirmed_quote = quote.strip()
            continue

        if op.op == "RESOLVE_COMMITMENT":
            target = _find_commitment(updated.commitments, op.commitment_id)
            if target is None:
                rejected_ops.append(
                    {
                        "op": op.model_dump(),
                        "reason": f"commitment_not_found:{op.commitment_id}",
                    }
                )
                continue
            target.status = "resolved"
            continue

        if op.op == "CANCEL_COMMITMENT":
            target = _find_commitment(updated.commitments, op.commitment_id)
            if target is None:
                rejected_ops.append(
                    {
                        "op": op.model_dump(),
                        "reason": f"commitment_not_found:{op.commitment_id}",
                    }
                )
                continue
            target.status = "cancelled"
            continue

    return (updated, rejected_ops)
