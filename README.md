# AG2 — Hybrid Deterministic-Neural Typed Episodic Memory on τ-bench

Research scaffold for evaluating hybrid deterministic-neural typed episodic memory against baselines on unmodified [`sierra-research/tau-bench`](https://github.com/sierra-research/tau-bench) (`retail` and `airline` official splits).

## Hardware Profiles (Strict Two-Profile Workflow)

An 8 GB laptop GPU **cannot** run `Qwen/Qwen2.5-7B-Instruct` (BF16) and `Qwen/Qwen2.5-14B-Instruct` (BF16) simultaneously (~55–65 GB VRAM required). This repository enforces two explicit profiles in [`configs/protocol.yaml`](configs/protocol.yaml):

| Profile | Target Hardware | Agent / Patcher | User Simulator | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `local_dev_8gb` | RTX 4070 Laptop (8 GB VRAM, WSL2/Linux) | `Qwen/Qwen2.5-7B-Instruct-AWQ` (`awq_marlin`, 8K ctx, port `8000`) | External OpenAI-compatible API via env vars (or local 7B for plumbing only) | Coding, `pytest`, smoke tests |
| `prod_ag2_fixed` | University server / A100 80 GB | `Qwen/Qwen2.5-7B-Instruct` BF16 (port `8000`, `temp=0`) | `Qwen/Qwen2.5-14B-Instruct` BF16 (port `8001`, `temp=0`) | **Official `pass^1` / `pass^4` paper tables** |

> **Rule:** Never publish `local_dev_8gb` (4-bit quantized) numbers as final AG2 results.

## Setup

On **Windows 11**, run inside **WSL2 (Ubuntu 22.04/24.04)** with NVIDIA WSL CUDA drivers so `scripts/start_vllm.sh` and dependencies transfer identically to Linux GPU servers.

```bash
# 1. Create Python 3.11+ virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Clone unmodified tau-bench (do NOT edit files inside external/tau-bench)
git clone https://github.com/sierra-research/tau-bench.git external/tau-bench

# 3. Install tau-bench editable and project dependencies
pip install -e external/tau-bench
pip install -e ".[dev]"
```

## Launching vLLM

```bash
# Local 8 GB dev profile
bash scripts/start_vllm.sh --profile local_dev_8gb

# Full BF16 evaluation profile (80 GB GPU)
bash scripts/start_vllm.sh --profile prod_ag2_fixed
```

Optional environment variables for `local_dev_8gb` user simulator routing:
- `USER_SIM_BASE_URL` (default: `http://localhost:8000/v1`)
- `USER_SIM_MODEL` (default: `Qwen/Qwen2.5-7B-Instruct-AWQ`)
- `USER_SIM_OPENAI_API_KEY` (default: `EMPTY`)
- `AGENT_OPENAI_API_KEY` (default: `EMPTY`)

## Repository Layout

```text
configs/protocol.yaml            # Dual hardware & benchmark profiles
data_cards/tau_bench_datacard.md # Benchmark provenance & domain summary
external/tau-bench/              # Unmodified upstream tau-bench clone (gitignored)
results/                         # Logged trajectories & exact CLI commands
scripts/start_vllm.sh            # vLLM launcher (--profile local_dev_8gb | prod_ag2_fixed)
src/
  agents/                        # Instrumented ToolCallingAgent wrappers & baselines
  memory/                        # Typed memory schema, parser, patcher, rule binder
  auditor/                       # Deterministic Tier-1 auditor & statistical tests
  stress_test/                   # Horizon injection stress tests
tests/                           # Pytest unit test suite
```

## Verification

```bash
python -c "import tau_bench; from tau_bench.agents.tool_calling_agent import ToolCallingAgent; print(ToolCallingAgent)"
bash -n scripts/start_vllm.sh
```
