"""Unconfounded dual horizon evaluation for TEWM.

Part A: Intrinsic complexity bucketing by oracle required tool-call count
        (evaluation-time reporting ONLY; never imported by agents or memory).
Part B: Controlled synthetic context expansion (``HorizonStressEnvWrapper``)
        injecting deterministic, strictly read-only distractor user turns
        without modifying ``external/tau-bench`` or its DB-state reward.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, TypeVar

from tau_bench.types import RESPOND_ACTION_NAME

T = TypeVar("T")

VALID_TARGET_HORIZONS: Tuple[int, ...] = (10, 20, 30, 40)

RETAIL_DISTRACTOR_PROMPTS: Tuple[str, ...] = (
    "Quick side question: are all timestamps in your system EST and 24-hour based?",
    "By the way, what are the general payment method types a user profile can have?",
    "Before we continue, how long does a credit card refund usually take in business days?",
    "Just curious, how long does a gift card refund take after cancelling a pending order?",
    "Can you clarify the difference between a product id and an item id?",
    "What statuses can an order be in before it is delivered?",
    "Generally speaking, can I modify a single order's items more than once?",
    "For future reference, can a delivered order be exchanged for a completely different product type?",
    "Wait—for a pending order, what three things are allowed to be modified?",
    "If I return a delivered order later, where can the refund go?",
    "Quick policy check: when do you transfer a user to a human agent?",
    "Is there any limit on how many different product types your store carries?",
    "If I exchange an item and there is a price difference, do I need to give a payment method?",
    "Just checking, can a processed order usually be cancelled?",
    "If I ask about someone else's account later, would you be allowed to help?",
)

AIRLINE_DISTRACTOR_PROMPTS: Tuple[str, ...] = (
    "Quick side question: what is the current reference time in your system?",
    "By the way, what is the maximum number of passengers allowed on one reservation?",
    "Before we continue, how many gift cards can be used on a single reservation?",
    "Just curious, how much does each extra checked bag cost?",
    "How many free checked bags does a regular member get in economy?",
    "How many free checked bags does a silver member get in basic economy?",
    "How much does travel insurance cost per passenger?",
    "For future reference, can checked bags be removed after booking?",
    "Can I add travel insurance after the initial booking is complete?",
    "If a flight status is delayed, can that flight be booked on a new ticket?",
    "Generally, can a basic economy reservation change cabin class without changing flights?",
    "Can the number of passengers on an existing reservation be changed?",
    "How many business days do refunds take after cancelling a flight?",
    "What is the compensation certificate formula if a silver member's flight is cancelled?",
    "What is the maximum number of credit cards allowed per booking?",
)


def bucket_by_oracle_complexity(
    trajectories: Sequence[T],
    oracle_action_counts: Mapping[int, int],
) -> Dict[str, List[T]]:
    """Group trajectories into ``short_1_2``, ``medium_3_4``, and ``long_5_plus``."""
    buckets: Dict[str, List[T]] = {
        "short_1_2": [],
        "medium_3_4": [],
        "long_5_plus": [],
    }
    for traj in trajectories:
        task_id = traj["task_id"] if isinstance(traj, Mapping) else getattr(traj, "task_id")
        if int(task_id) not in oracle_action_counts:
            raise KeyError(f"Missing oracle action count for task_id={task_id}")
        count = int(oracle_action_counts[int(task_id)])
        if count <= 2:
            buckets["short_1_2"].append(traj)
        elif count <= 4:
            buckets["medium_3_4"].append(traj)
        else:
            buckets["long_5_plus"].append(traj)
    return buckets


def load_oracle_action_counts(
    domain: str,
    task_split: str = "test",
) -> Dict[int, int]:
    """Load ground-truth required tool-call counts for evaluation-time bucketing ONLY.

    Never import or call this function inside ``src/agents/`` or ``src/memory/``.
    """
    if domain not in {"retail", "airline"}:
        raise ValueError(f"Unsupported domain '{domain}'. Expected 'retail' or 'airline'.")
    from tau_bench.envs import get_env

    env = get_env(
        domain,
        user_strategy="human",
        user_model="none",
        task_split=task_split,
    )
    return {idx: len(task.actions) for idx, task in enumerate(env.tasks)}


def generate_distractor_sequence(
    domain: str,
    num_turns: int,
    seed: int,
    task_id: int,
) -> List[str]:
    """Return a deterministic list of read-only distractor user prompts."""
    if domain == "retail":
        pool = list(RETAIL_DISTRACTOR_PROMPTS)
    elif domain == "airline":
        pool = list(AIRLINE_DISTRACTOR_PROMPTS)
    else:
        raise ValueError(f"Unsupported domain '{domain}'. Expected 'retail' or 'airline'.")
    if num_turns <= 0:
        return []

    rng = random.Random(f"{seed}:{domain}:{task_id}:{num_turns}")
    result: List[str] = []
    while len(result) < num_turns:
        shuffled = list(pool)
        rng.shuffle(shuffled)
        result.extend(shuffled)
    return result[:num_turns]


class HorizonStressEnvWrapper:
    """Wraps a tau-bench Env to inject read-only distractor user turns cleanly.

    Flow:
    1. First ``inject_after_turn`` real user turns execute normally.
    2. Next ``num_distractor_turns`` read-only side-inquiry turns are returned
       directly to the agent (without advancing ``env.user`` or mutating DB).
    3. Control returns seamlessly to the real ``env.step()`` / user simulator.
    """

    def __init__(
        self,
        env: Any,
        domain: str,
        target_horizon_L: int,
        seed: int = 42,
        task_id: int = 0,
        inject_after_turn: int = 2,
        num_distractor_turns: Optional[int] = None,
    ) -> None:
        if target_horizon_L < 1:
            raise ValueError(f"target_horizon_L must be >= 1, got {target_horizon_L}")
        if inject_after_turn < 1:
            raise ValueError(f"inject_after_turn must be >= 1, got {inject_after_turn}")

        self._env = env
        self.domain = domain
        self.target_horizon_L = int(target_horizon_L)
        self.seed = int(seed)
        self.task_id = int(task_id)
        self.inject_after_turn = int(inject_after_turn)

        if num_distractor_turns is None:
            computed = max(0, self.target_horizon_L - self.inject_after_turn - 2)
        else:
            computed = max(0, int(num_distractor_turns))
        self.num_distractor_turns = computed

        self.distractor_prompts: List[str] = generate_distractor_sequence(
            domain=domain,
            num_turns=self.num_distractor_turns,
            seed=self.seed,
            task_id=self.task_id,
        )
        self._real_user_turns = 0
        self._injected_index = 0
        self._total_user_turns = 0
        self._last_info: Any = None
        self._last_reward: float = 0.0

    def __getattr__(self, name: str) -> Any:
        """Delegate unmodified Env attributes (tools_info, wiki, tasks, user, etc.)."""
        return getattr(self._env, name)

    def reset(self, task_index: Optional[int] = None) -> Any:
        self._real_user_turns = 0
        self._injected_index = 0
        self._total_user_turns = 0
        if task_index is not None:
            self.task_id = int(task_index)
            self.distractor_prompts = generate_distractor_sequence(
                domain=self.domain,
                num_turns=self.num_distractor_turns,
                seed=self.seed,
                task_id=self.task_id,
            )
        res = self._env.reset(task_index=task_index)
        self._real_user_turns = 1
        self._total_user_turns = 1
        self._last_info = res.info
        self._last_reward = 0.0
        return res

    def step(self, action: Any) -> Any:
        # Inject read-only distractor turns only when agent sends a user-facing reply.
        if (
            action.name == RESPOND_ACTION_NAME
            and self._real_user_turns >= self.inject_after_turn
            and self._injected_index < len(self.distractor_prompts)
        ):
            prompt = self.distractor_prompts[self._injected_index]
            self._injected_index += 1
            self._total_user_turns += 1
            return _SyntheticEnvResponse(
                observation=prompt,
                reward=self._last_reward,
                done=False,
                info=self._last_info,
            )

        res = self._env.step(action)
        self._last_info = res.info
        self._last_reward = float(res.reward)
        if action.name == RESPOND_ACTION_NAME:
            self._real_user_turns += 1
            self._total_user_turns += 1
        return res

    def get_horizon_metadata(self) -> Dict[str, int]:
        """Return diagnostic turn counts for logging in run_metadata/trajectories."""
        return {
            "target_horizon_L": self.target_horizon_L,
            "injected_distractor_turns": self._injected_index,
            "realized_turns": self._total_user_turns,
        }


class _SyntheticEnvResponse:
    """Minimal tau-bench EnvResponse-compatible container for injected turns."""

    def __init__(self, observation: str, reward: float, done: bool, info: Any) -> None:
        self.observation = observation
        self.reward = reward
        self.done = done
        self.info = info
