# Data Card: τ-bench (`retail` & `airline`)

## 1. Benchmark Provenance
- **Source Repository:** [`https://github.com/sierra-research/tau-bench`](https://github.com/sierra-research/tau-bench)
- **Pinned Commit:** `59a200c6d575d595120f1cb70fea53cef0632f6b`
- **License:** MIT License (Copyright (c) 2024 Sierra) — see `external/tau-bench/LICENSE`.
- **Citation:** Yao et al. (2024), *"τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains"*, arXiv:2406.12045.
- **Note from Upstream README:** Upstream notes that `tau-bench` contains the original `retail` and `airline` task versions (newer fixes and domains live in `tau2-bench` / `tau3-bench`, Barres et al. 2025, arXiv:2506.07982). AG2 strictly pins unmodified `sierra-research/tau-bench` for protocol comparability.

## 2. Domains & Scope

| Domain | Policy Source | Core Capabilities | Key Policy Constraints (from `wiki.md`) |
| :--- | :--- | :--- | :--- |
| **`retail`** | `external/tau-bench/tau_bench/envs/retail/wiki.md` | Authenticate users, inspect profile/orders/products, cancel/modify pending orders, return/exchange delivered orders, update default user address. | Mandatory auth via email or name + zip code even if `user_id` is given; explicit user confirmation before DB-mutating actions; one tool call at a time; modify/exchange item tools callable once; gift card balance checks; 50 product types with distinct `product_id` vs `item_id`. |
| **`airline`** | `external/tau-bench/tau_bench/envs/airline/wiki.md` | Book, modify, and cancel flight reservations; manage checked baggage, cabin changes, passenger details, and compensation certificates. | Explicit user confirmation before DB updates; one tool call at a time; max 5 passengers; payment limits (≤1 travel certificate, ≤1 credit card, ≤3 gift cards); tier-based checked bag allowance (regular/silver/gold); 24-hour/airline-cancel/insurance cancellation rules; no basic-economy flight changes; fixed reference time `2024-05-15 15:00:00 EST`. |

## 3. Official Splits & Anti-Leakage Note
- **Evaluated Splits:** Official `test` splits for `retail` and `airline` (`num_trials: 4`, `seeds: [42, 43, 44]` under `prod_ag2_fixed`).
- **Anti-Leakage Invariant:** In accordance with `AGENTS.md`, ground-truth test task files (`tasks_test.py`) were **not** inspected when authoring this data card, configs, prompts, or rule banks. All domain rules are derived strictly from `wiki.md` and tool schemas. Exact split task counts are loaded dynamically at runtime via `tau_bench.envs.get_env(...)`.

## 4. Reference Leaderboard Numbers (from Upstream README)
Reported by upstream for reference only (note: AG2 evaluates `Qwen/Qwen2.5-7B-Instruct` with `Qwen/Qwen2.5-14B-Instruct` user simulator):

| Domain | Strategy | `pass^1` | `pass^4` |
| :--- | :--- | :---: | :---: |
| Airline | TC (`claude-3-5-sonnet-20241022`) | 0.460 | 0.225 |
| Airline | TC (`gpt-4o`) | 0.420 | 0.200 |
| Airline | TC (`gpt-4o-mini`) | 0.225 | 0.100 |
| Retail | TC (`claude-3-5-sonnet-20241022`) | 0.692 | 0.462 |
| Retail | TC (`gpt-4o`) | 0.604 | 0.383 |

## 5. Known Limitations & Benchmark Protocol
- Upstream README cautions that simulated LLM users can introduce variance and that auto error identification uses an LLM.
- In AG2, Tier-1 policy compliance is evaluated **deterministically** from `trajectories.jsonl` logs and `wiki.md`-derived rules, strictly separated from any semantic Tier-2 judge.
- `external/tau-bench` is treated as read-only and never modified.
