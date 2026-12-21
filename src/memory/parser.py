"""Deterministic entity and provenance extractor for TEWM (zero LLM calls).

Parses structured JSON tool outputs to register canonical entity IDs, balances,
and statuses into ``state.user_facts.verified_entities``. Keeps ``product_id``
and ``item_id`` strictly separated by ``entity_type``.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from src.memory.schema import TypedMemoryState, VerifiedEntity

_AUTH_USER_TOOLS = {
    "find_user_id_by_email",
    "find_user_id_by_name_zip",
}

_STATUS_UPDATES_ON_SUCCESS = {
    "cancel_pending_order": "cancelled",
    "modify_pending_order_items": "pending (items modified)",
    "return_delivered_order_items": "return requested",
    "exchange_delivered_order_items": "exchange requested",
    "cancel_reservation": "cancelled",
}

_USER_ID_PATTERN = re.compile(r"\b([a-z]+_[a-z]+_\d{4})\b")


def _safe_json_loads(raw: str) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped or not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _is_error_output(raw: str) -> bool:
    if not isinstance(raw, str):
        return True
    lower = raw.strip().lower()
    return lower.startswith("error:") or lower.startswith("error ")


def _register(
    state: TypedMemoryState,
    extracted: List[VerifiedEntity],
    entity: VerifiedEntity,
) -> None:
    state.user_facts.verified_entities[entity.entity_id] = entity
    extracted.append(entity)


def _extract_order_entities(
    data: Dict[str, Any],
    tool_name: str,
    state: TypedMemoryState,
    extracted: List[VerifiedEntity],
) -> None:
    order_id = data.get("order_id")
    if order_id:
        attrs: Dict[str, Any] = {}
        for key in ("user_id", "fulfillment_history", "payment_history", "address"):
            if key in data:
                attrs[key] = data[key]
        items = data.get("items")
        if isinstance(items, list):
            prices = [it.get("price") for it in items if isinstance(it, dict) and isinstance(it.get("price"), (int, float))]
            if prices:
                attrs["total"] = float(sum(prices))
            attrs["item_ids"] = [str(it["item_id"]) for it in items if isinstance(it, dict) and it.get("item_id")]
        _register(
            state,
            extracted,
            VerifiedEntity(
                entity_id=str(order_id),
                entity_type="order",
                status=str(data["status"]) if data.get("status") is not None else None,
                attributes=attrs,
                source_tool=tool_name,
            ),
        )

    items = data.get("items")
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            item_id = item.get("item_id")
            if item_id:
                _register(
                    state,
                    extracted,
                    VerifiedEntity(
                        entity_id=str(item_id),
                        entity_type="item",
                        status=None,
                        attributes={
                            k: v
                            for k, v in item.items()
                            if k in ("name", "product_id", "price", "options")
                        },
                        source_tool=tool_name,
                    ),
                )
            product_id = item.get("product_id")
            if product_id:
                _register(
                    state,
                    extracted,
                    VerifiedEntity(
                        entity_id=str(product_id),
                        entity_type="product",
                        status=None,
                        attributes={k: v for k, v in item.items() if k in ("name",)},
                        source_tool=tool_name,
                    ),
                )


def _extract_product_entities(
    data: Dict[str, Any],
    tool_name: str,
    state: TypedMemoryState,
    extracted: List[VerifiedEntity],
) -> None:
    product_id = data.get("product_id")
    if product_id:
        _register(
            state,
            extracted,
            VerifiedEntity(
                entity_id=str(product_id),
                entity_type="product",
                status=None,
                attributes={"name": data.get("name")},
                source_tool=tool_name,
            ),
        )
    variants = data.get("variants")
    if isinstance(variants, dict):
        for item_id, variant_info in variants.items():
            if not isinstance(variant_info, dict):
                continue
            _register(
                state,
                extracted,
                VerifiedEntity(
                    entity_id=str(item_id),
                    entity_type="item",
                    status="available" if variant_info.get("available") else "unavailable",
                    attributes={
                        "product_id": str(product_id) if product_id else None,
                        "options": variant_info.get("options"),
                        "price": variant_info.get("price"),
                    },
                    source_tool=tool_name,
                ),
            )


def _extract_user_entities(
    data: Dict[str, Any],
    tool_name: str,
    state: TypedMemoryState,
    extracted: List[VerifiedEntity],
) -> None:
    user_id = data.get("user_id")
    if user_id:
        uid = str(user_id)
        state.user_facts.user_id = uid
        state.user_facts.verified = True
        _register(
            state,
            extracted,
            VerifiedEntity(
                entity_id=uid,
                entity_type="user",
                status="verified",
                attributes={
                    k: v
                    for k, v in data.items()
                    if k in ("name", "email", "address", "membership")
                },
                source_tool=tool_name,
            ),
        )

    payment_methods = data.get("payment_methods")
    if isinstance(payment_methods, dict):
        for pm_id, pm_info in payment_methods.items():
            if not isinstance(pm_info, dict):
                continue
            source = str(pm_info.get("source", ""))
            entity_type = "certificate" if "certificate" in source.lower() else "payment_method"
            attrs: Dict[str, Any] = {"source": source}
            if "balance" in pm_info:
                attrs["balance"] = pm_info["balance"]
            if "amount" in pm_info:
                attrs["amount"] = pm_info["amount"]
            if "brand" in pm_info:
                attrs["brand"] = pm_info["brand"]
            if "last_four" in pm_info:
                attrs["last_four"] = pm_info["last_four"]
            _register(
                state,
                extracted,
                VerifiedEntity(
                    entity_id=str(pm_id),
                    entity_type=entity_type,
                    status=None,
                    attributes=attrs,
                    source_tool=tool_name,
                ),
            )

    for order_id in data.get("orders") or []:
        oid = str(order_id)
        if oid not in state.user_facts.verified_entities:
            _register(
                state,
                extracted,
                VerifiedEntity(
                    entity_id=oid,
                    entity_type="order",
                    status=None,
                    attributes={},
                    source_tool=tool_name,
                ),
            )

    for res_id in data.get("reservations") or []:
        rid = str(res_id)
        if rid not in state.user_facts.verified_entities:
            _register(
                state,
                extracted,
                VerifiedEntity(
                    entity_id=rid,
                    entity_type="reservation",
                    status=None,
                    attributes={},
                    source_tool=tool_name,
                ),
            )


def _extract_reservation_entities(
    data: Dict[str, Any],
    tool_name: str,
    state: TypedMemoryState,
    extracted: List[VerifiedEntity],
) -> None:
    res_id = data.get("reservation_id")
    if res_id:
        _register(
            state,
            extracted,
            VerifiedEntity(
                entity_id=str(res_id),
                entity_type="reservation",
                status=str(data.get("cabin") or data.get("status") or ""),
                attributes={
                    k: v
                    for k, v in data.items()
                    if k in ("cabin", "insurance", "total_baggages", "nonfree_baggages", "created_at", "origin", "destination", "flight_type")
                },
                source_tool=tool_name,
            ),
        )
    flights = data.get("flights")
    if isinstance(flights, list):
        for fl in flights:
            if not isinstance(fl, dict) or not fl.get("flight_number"):
                continue
            _register(
                state,
                extracted,
                VerifiedEntity(
                    entity_id=str(fl["flight_number"]),
                    entity_type="flight",
                    status=str(fl["status"]) if fl.get("status") is not None else None,
                    attributes={
                        k: v
                        for k, v in fl.items()
                        if k in ("origin", "destination", "date", "price")
                    },
                    source_tool=tool_name,
                ),
            )


def extract_entities_from_tool_result(
    tool_name: str,
    tool_output: str,
    state: TypedMemoryState,
) -> List[VerifiedEntity]:
    """Deterministically extract canonical entities from a tool output string.

    Mutates ``state.user_facts.verified_entities`` (and ``user_id`` / ``verified``
    on auth success) and returns the list of newly extracted/updated entities.
    """
    extracted: List[VerifiedEntity] = []
    if _is_error_output(tool_output):
        return extracted

    # Handle plain-text user lookup tools (e.g., find_user_id_by_email).
    if tool_name in _AUTH_USER_TOOLS:
        raw = tool_output.strip()
        match = _USER_ID_PATTERN.search(raw)
        uid = match.group(1) if match else raw
        if uid and len(uid) < 80 and "not found" not in uid.lower():
            state.user_facts.user_id = uid
            state.user_facts.verified = True
            _register(
                state,
                extracted,
                VerifiedEntity(
                    entity_id=uid,
                    entity_type="user",
                    status="verified",
                    attributes={},
                    source_tool=tool_name,
                ),
            )
        return extracted

    data = _safe_json_loads(tool_output)
    if data is None:
        return extracted

    # Update status deterministically when mutating tools return updated records.
    if "order_id" in data:
        if tool_name in _STATUS_UPDATES_ON_SUCCESS and "status" not in data:
            data = {**data, "status": _STATUS_UPDATES_ON_SUCCESS[tool_name]}
        _extract_order_entities(data, tool_name, state, extracted)
    if "product_id" in data and "variants" in data:
        _extract_product_entities(data, tool_name, state, extracted)
    if "payment_methods" in data or ("user_id" in data and "order_id" not in data and "reservation_id" not in data):
        _extract_user_entities(data, tool_name, state, extracted)
    if "reservation_id" in data:
        if tool_name in _STATUS_UPDATES_ON_SUCCESS and "status" not in data:
            data = {**data, "status": _STATUS_UPDATES_ON_SUCCESS[tool_name]}
        _extract_reservation_entities(data, tool_name, state, extracted)

    return extracted
