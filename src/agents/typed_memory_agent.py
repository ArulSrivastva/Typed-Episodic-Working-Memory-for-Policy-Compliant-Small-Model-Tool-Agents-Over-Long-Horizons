"""TEWMAgent: Hybrid Typed Episodic Working Memory agent wrapper.

Inherits from ``InstrumentedToolCallingWrapper`` and orchestrates:
1. Deterministic entity extraction (``parser.py``)
2. Schema-constrained neural patching + sanitizer gate (``patcher.py``)
3. Zero-token dynamic policy rule binding (``rule_binder.py``)
4. U-shaped attention-aware prompt assembly:
   ``[TOP: Rules R_t] -> [MIDDLE: Facts F_t] -> [BOTTOM: Commitments C_t + Micro-Buffer B_t]``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from tau_bench.envs.base import Env
from tau_bench.types import SolveResult

from src.agents.baselines import group_atomic_turns
from src.agents.wrapper import InstrumentedToolCallingWrapper
from src.memory.parser import extract_entities_from_tool_result
from src.memory.patcher import apply_sanitized_patch, generate_memory_patch
from src.memory.rule_binder import EmbedFn, RuleBinder
from src.memory.schema import TypedMemoryState

AblationMode = Literal[
    "none",
    "no_facts",
    "no_commitments",
    "static_policy",
    "no_det_parser",
    "tool_only_update",
]

VALID_ABLATIONS = {
    "none",
    "no_facts",
    "no_commitments",
    "static_policy",
    "no_det_parser",
    "tool_only_update",
}


def _format_rules_section(state: TypedMemoryState) -> str:
    if not state.active_policy_rules:
        return "[ACTIVE POLICY RULES]\n(none)"
    lines = ["[ACTIVE POLICY RULES]"]
    for rule in state.active_policy_rules:
        lines.append(f"- [{rule.rule_id} | {rule.scope}] {rule.rule_text}")
    return "\n".join(lines)


def _format_facts_section(state: TypedMemoryState) -> str:
    facts = state.user_facts
    payload = {
        "user_id": facts.user_id,
        "verified": facts.verified,
        "verified_entities": {
            eid: {
                "type": ent.entity_type,
                "status": ent.status,
                "attributes": ent.attributes,
            }
            for eid, ent in sorted(facts.verified_entities.items())
        },
        "preferences": facts.preferences,
    }
    return f"[VERIFIED USER FACTS]\n{json.dumps(payload, indent=2)}"


def _format_commitments_section(state: TypedMemoryState) -> str:
    if not state.commitments:
        return "[OPEN COMMITMENTS]\n(none)"
    lines = ["[OPEN COMMITMENTS]"]
    for c in state.commitments:
        quote_part = f' | quote="{c.confirmed_quote}"' if c.confirmed_quote else ""
        target_part = f" target={c.target_id}" if c.target_id else ""
        lines.append(
            f"- {c.commitment_id} [{c.status}] action={c.action}{target_part} "
            f"details={c.details}{quote_part}"
        )
    return "\n".join(lines)


class TEWMAgent(InstrumentedToolCallingWrapper):
    """Typed Episodic Working Memory agent wrapper with built-in ablation hooks."""

    def __init__(
        self,
        *args: Any,
        domain: str = "retail",
        configs_dir: str | Path = "configs",
        ablation: AblationMode = "none",
        micro_buffer_groups: int = 1,
        rule_embed_fn: Optional[EmbedFn] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if ablation not in VALID_ABLATIONS:
            raise ValueError(
                f"Invalid ablation '{ablation}'. Valid: {sorted(VALID_ABLATIONS)}"
            )
        if micro_buffer_groups < 1:
            raise ValueError("micro_buffer_groups must be >= 1")
        self.domain = domain
        self.ablation: AblationMode = ablation
        self.micro_buffer_groups = int(micro_buffer_groups)
        self.rule_binder = RuleBinder(
            domain=domain,
            configs_dir=configs_dir,
            embed_fn=rule_embed_fn,
        )
        self.state = TypedMemoryState()
        self._latest_user_message: Optional[str] = None
        self._recent_tools: List[str] = []
        self.memory_snapshots: List[Dict[str, Any]] = []
        self.rejected_patches: List[Dict[str, Any]] = []
        self.parse_errors: int = 0

    def reset_episode_state(self, initial_user_message: str) -> None:
        self.state = TypedMemoryState()
        self._latest_user_message = initial_user_message
        self._recent_tools = []
        self.memory_snapshots = []
        self.rejected_patches = []
        self.parse_errors = 0
        self._refresh_active_rules()

    def _refresh_active_rules(self) -> None:
        if self.ablation == "static_policy":
            return
        self.state.active_policy_rules = self.rule_binder.bind_rules(
            state=self.state,
            latest_user_message=self._latest_user_message,
            recent_tools=self._recent_tools[-3:],
        )

    def _run_patch_cycle(self, event_text: str) -> None:
        patch, p_toks, c_toks, parse_error = generate_memory_patch(
            state=self.state,
            event_text=event_text,
            model=self.model,
            provider=self.provider,
            base_url=self.updater_base_url,
            api_key=self.updater_api_key,
            temperature=0.0,
            completion_fn=self.completion_fn,
        )
        self.record_updater_tokens(p_toks, c_toks)
        if parse_error:
            self.parse_errors += 1
        updated, rejected = apply_sanitized_patch(
            state=self.state,
            patch=patch,
            latest_user_message=self._latest_user_message,
        )
        self.state = updated
        if rejected:
            self.rejected_patches.extend(
                [{"turn_index": self.state.turn_index, **item} for item in rejected]
            )

    def _snapshot(self) -> None:
        self.memory_snapshots.append(
            {
                "turn_index": self.state.turn_index,
                "state": self.state.model_dump(),
            }
        )

    def on_user_message(self, content: str, messages: List[Dict[str, Any]]) -> None:
        _ = messages
        self._latest_user_message = content
        self.state.turn_index += 1
        if self.ablation != "tool_only_update":
            self._run_patch_cycle(f"USER_MESSAGE: {content}")
        self._refresh_active_rules()
        self._snapshot()

    def on_tool_result(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        observation: str,
        messages: List[Dict[str, Any]],
    ) -> None:
        _ = messages
        self._recent_tools.append(tool_name)
        self.state.turn_index += 1
        if self.ablation != "no_det_parser":
            extract_entities_from_tool_result(tool_name, observation, self.state)
        event_text = (
            f"TOOL_RESULT: name={tool_name} "
            f"args={json.dumps(tool_args)} output={observation}"
        )
        self._run_patch_cycle(event_text)
        self._refresh_active_rules()
        self._snapshot()

    def build_context_messages(
        self,
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Assemble prompt in U-shaped attention order: Rules -> Facts -> Commitments + Buffer."""
        sections: List[str] = []

        # [TOP]: Global invariants + dynamically bound rules (or static wiki).
        if self.ablation == "static_policy":
            sections.append(f"[STATIC FULL POLICY]\n{self.wiki}")
        else:
            sections.append(_format_rules_section(self.state))

        # [MIDDLE]: Verified user facts & entity registry.
        if self.ablation != "no_facts":
            sections.append(_format_facts_section(self.state))

        # [BOTTOM]: Open commitments & verbatim confirmation status.
        if self.ablation != "no_commitments":
            sections.append(_format_commitments_section(self.state))

        system_prompt = "\n\n".join(sections)

        # Verbatim micro-buffer: last atomic turn-group(s), never splitting tool pairs.
        groups = group_atomic_turns(messages[1:]) if len(messages) > 1 else []
        kept_groups = groups[-self.micro_buffer_groups :] if groups else []
        micro_buffer = [m for grp in kept_groups for m in grp]

        return [{"role": "system", "content": system_prompt}, *micro_buffer]

    def solve(
        self,
        env: Env,
        task_index: Optional[int] = None,
        max_num_steps: int = 30,
    ) -> SolveResult:
        """Run one episode and attach memory snapshots + rejected patches to info."""
        result = super().solve(env=env, task_index=task_index, max_num_steps=max_num_steps)
        result.info["ablation"] = self.ablation
        result.info["memory_snapshots"] = list(self.memory_snapshots)
        result.info["rejected_patches"] = list(self.rejected_patches)
        result.info["parse_errors"] = self.parse_errors
        return result
