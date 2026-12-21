# AG2 Research Protocol — Strict Invariants

## 1. Fixed Benchmark & Model Protocol (NEVER VIOLATE)
- Benchmark: unmodified `sierra-research/tau-bench` (retail & airline official splits).
- NEVER edit `tau-bench` library internals; implement all methods strictly as wrappers around `ToolCallingAgent`.
- Agent & memory patcher model: `Qwen/Qwen2.5-7B-Instruct` via vLLM at `temperature=0`.
- User simulator model: `Qwen/Qwen2.5-14B-Instruct`.
- Every run must emit `trajectories.jsonl` with: `task_id`, `trial`, `success`, `total_tokens`, `agent_tokens`, `updater_tokens`, `tool_calls`. `total_tokens` MUST equal `agent_tokens + updater_tokens`.

## 2. Anti-Leakage & Scientific Integrity
- NEVER read or inspect ground-truth test task files (`tasks_test.py`) when designing `retail_rules.json`, `airline_rules.json`, prompts, or parsers. Derive rules ONLY from `wiki.md` and tool schemas.
- NEVER silently fall back to mocks or fake outputs when vLLM is unreachable; fail loudly.
- Keep system policy pinned in `SlidingWindow` and `SummaryEveryK` baselines for fairness.

## 3. Code & Verification Standards
- Use Pydantic v2 for all memory state and patch schemas; use vLLM `response_format={"type": "json_schema", ...}` (do NOT use deprecated `guided_json`).
- Every code change must include or pass `pytest` unit tests before reporting completion.
- Commit exact CLI commands alongside every logged experiment in `results/`.

## 4. Project Identity & Viva-Readability Rules
- Project title: "Typed Episodic Working Memory for Policy-Compliant Small-Model Tool Agents Over Long Horizons" (method label: `TEWM`, package: `tewm`).
- Keep code simple, flat, and beginner-readable: prefer small functions with clear docstrings over deep inheritance or clever one-liners.
- At the end of every milestone or code change, summarize:
  1. What files changed
  2. Data flow (`input -> processing -> output`)
  3. One potential bug or edge case to watch out for

## 5. Git Hygiene Rules
- Before starting a new milestone, verify we are on a dedicated branch (e.g., `m1-scaffold`), never directly on `main`.
- NEVER commit `.env`, API keys, model weights, or any single file larger than 25 MB.
- Pin `external/tau-bench` as a Git submodule; never modify files inside it.
- Before proposing a commit, run `pytest` and show me `git status` + a 1-line summary of changed files.
- Use minimal plain commit messages (max 6 words, no prefixes like `feat:` or `docs:`).


