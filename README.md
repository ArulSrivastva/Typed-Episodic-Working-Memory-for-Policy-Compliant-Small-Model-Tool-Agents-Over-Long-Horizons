# Typed Episodic Working Memory (`TEWM`) for Policy-Compliant Small-Model Tool Agents Over Long Horizons

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Benchmark](https://img.shields.io/badge/benchmark-tau--bench%20(unmodified)-green.svg)
![Target Venues](https://img.shields.io/badge/target-IPM%20%2F%20KBS%20(Elsevier)-orange.svg)
![License](https://img.shields.io/badge/tau--bench%20license-MIT-lightgrey.svg)

Small open-weights models (7B parameters) deployed as multi-turn tool-using agents degrade sharply over long conversations, corrupting entity IDs and committing **silent violations**—episodes marked successful by end-state database rewards while breaching mandatory domain policies. This repository implements **`TEWM`**, a hybrid deterministic-neural working-memory framework evaluated on unmodified [`sierra-research/tau-bench`](https://github.com/sierra-research/tau-bench) (`retail` and `airline` official splits) alongside four fair baselines, a two-tier compliance auditor, an unconfounded horizon stress test, an Elsevier `elsarticle` manuscript pipeline, and a live 3-pane diagnostic demo.

### Three Core Research Contributions
1. **Hybrid Typed Episodic Working Memory (`TEWM`):** Separates immutable entities extracted deterministically from tool outputs (`src/memory/parser.py`), flat Pydantic v2 schema-constrained atomic patches filtered by a verbatim-confirmation sanitizer gate (`src/memory/patcher.py`), and zero-token dynamic policy rule binding (`src/memory/rule_binder.py`) serialized in U-shaped attention order (`src/agents/typed_memory_agent.py`).
2. **Two-Tier Policy Compliance Auditor:** Combines a 100% deterministic, zero-LLM Tier-1 rule engine (`src/auditor/tier1_rules.py`) derived strictly from `wiki.md` and tool schemas with a strict JSON-schema Tier-2 semantic judge (`src/auditor/tier2_judge.py`) and paired McNemar / Wilcoxon / Holm-Bonferroni statistics (`src/auditor/metrics.py`).
3. **Unconfounded Dual Horizon Stress Test:** Evaluates intrinsic oracle-action-count complexity buckets alongside a controlled read-only distractor wrapper (`src/stress_test/horizon_injector.py`) hitting exact target horizons $L \in \{10, 20, 30, 40\}$ without modifying `tau-bench` database rewards.

---

## 2. System Architecture

```mermaid
flowchart LR
    E["User / Tool Event"] --> P["Deterministic Parser<br/>(src/memory/parser.py)"]
    E --> N["JSON-Schema Patcher<br/>(Qwen2.5-7B, no wiki.md)"]
    P --> VE["Immutable verified_entities"]
    N --> SG["Sanitizer Gate<br/>(Verbatim Quote + Entity ID Check)"]
    VE --> SG
    SG --> RB["Zero-Token Rule Binder<br/>(bge-small + Triggers)"]
    RB --> CTX["U-Shaped Attention Prompt<br/>[TOP: Rules] -> [MID: Facts]<br/>-> [BOTTOM: Commitments + Micro-Buffer]"]
    CTX --> AG["Agent Model (Qwen2.5-7B)<br/>Wrapped ToolCallingAgent"]
    AG --> AUD["Two-Tier Auditor<br/>(Tier-1 Deterministic + Tier-2 Judge)"]
```

---

## 3. Repository Structure

```text
configs/
  protocol.yaml                # Three hardware/API profiles (local_dev_8gb, api_smoke_test, prod_ag2_fixed)
  retail_rules.json            # 12 atomic retail rules derived strictly from retail/wiki.md
  airline_rules.json           # 11 atomic airline rules derived strictly from airline/wiki.md
data_cards/
  tau_bench_datacard.md        # Benchmark provenance, MIT license, and anti-leakage notes
demo/
  app.py                       # Interactive 3-pane Streamlit diagnostic inspector
  state_adapter.py             # Pure-Python state diff, token series, and live Tier-1 status helpers
  sample_trajectory.json       # Clearly marked synthetic Zero-GPU Viva replay fixture
external/
  tau-bench/                   # Unmodified pinned Git submodule (59a200c) — NEVER edited
paper/
  main.tex                     # Official Elsevier elsarticle manuscript skeleton (TBD result cells)
  references.bib               # Verified BibTeX bibliography
results/
  EXPERIMENT_LOG.md            # Experiment tracking table (pending BF16 GPU runs)
scripts/
  start_vllm.sh                # Launch vLLM (--profile local_dev_8gb | prod_ag2_fixed)
  run_experiment.py            # Main experiment runner emitting validated trajectories.jsonl
  run_ablations.py             # 6-row TEWM ablation sweep runner (supports --dry-run)
  analyze_results.py           # Tier-1 audit, pass^k, silent violations, stats, LaTeX tables
  plot_figures.py              # Okabe-Ito PDF + 300-DPI PNG figure generator (fig1-fig4)
  prepare_human_audit.py       # Exports human_audit_100.csv/.md & error_taxonomy_50.csv/.md
  score_human_audit.py         # Computes Cohen's kappa, confusion matrix, taxonomy LaTeX table
  reproduce_all.sh             # One-command reproduction (--mode check | full)
src/
  agents/
    wrapper.py                 # InstrumentedToolCallingWrapper, strict schemas, health checks
    baselines.py               # FullHistory, SlidingWindow, SummaryEveryK, MemGPTPaging
    typed_memory_agent.py      # TEWMAgent with U-shaped prompt builder & 6 ablation modes
  memory/
    schema.py                  # Strict Pydantic v2 models (flat PatchOp for vLLM xgrammar)
    parser.py                  # Zero-LLM entity/status extractor (product_id vs item_id)
    patcher.py                 # Schema-constrained neural patcher + sanitizer gate
    rule_binder.py             # Zero-token global invariant + trigger + bge-small rule binder
  auditor/
    tier1_rules.py             # Pure-Python deterministic Tier-1 auditor (retail + airline)
    tier2_judge.py             # Structured JSON Tier-2 judge + stratified export + Cohen's kappa
    metrics.py                 # Combinatorial pass^k, McNemar, Wilcoxon, Holm-Bonferroni, bootstrap CI
  stress_test/
    horizon_injector.py        # Oracle complexity bucketing + read-only HorizonStressEnvWrapper
tests/                         # Offline pytest unit-test suite (56 passing tests)
```

---

## 4. Installation & Hardware Profiles

> **OS Note:** On Windows 11, run vLLM inside **WSL2 (Ubuntu 22.04/24.04)** with NVIDIA WSL CUDA drivers so `scripts/start_vllm.sh` transfers identically to Linux GPU servers.

```bash
# 1. Clone with the pinned unmodified tau-bench submodule
git clone --recurse-submodules https://github.com/ArulSrivastva/Typed-Episodic-Working-Memory-for-Policy-Compliant-Small-Model-Tool-Agents-Over-Long-Horizons.git
cd Typed-Episodic-Working-Memory-for-Policy-Compliant-Small-Model-Tool-Agents-Over-Long-Horizons

# 2. Create a Python 3.11+ virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install unmodified tau-bench editable and project dependencies
pip install -e external/tau-bench
pip install -e ".[dev]"
```

### Three Explicit Profiles (`configs/protocol.yaml`)

| Profile | Target Hardware | Agent & Patcher | User Simulator | Official Paper Results? |
| :--- | :--- | :--- | :--- | :---: |
| **`local_dev_8gb`** | RTX 4070 Laptop (8 GB VRAM, WSL2) | `Qwen/Qwen2.5-7B-Instruct-AWQ` (`awq_marlin`, 8K ctx, port `8000`) | Env-overridable (`USER_SIM_BASE_URL`, `USER_SIM_MODEL`) | **No** (debug only) |
| **`api_smoke_test`** | Laptop (no local GPU needed) | `Qwen/Qwen2.5-7B-Instruct` via `TEWM_AGENT_BASE_URL` / `TEWM_AGENT_API_KEY` | `Qwen/Qwen2.5-14B-Instruct` via `TEWM_USER_BASE_URL` / `TEWM_USER_API_KEY` | **No** (smoke only) |
| **`prod_ag2_fixed`** | University / Cloud A100 80 GB | `Qwen/Qwen2.5-7B-Instruct` BF16 (port `8000`, `temp=0`, 32K ctx) | `Qwen/Qwen2.5-14B-Instruct` BF16 (port `8001`, `temp=0`, 16K ctx) | **Yes** (3 seeds, 4 trials) |

---

## 5. Complete End-to-End Walkthrough

Every command and flag below is verified against each script's `--help` output.

### Step 1 — Offline Verification (Zero GPU)
```bash
pytest -v
bash scripts/reproduce_all.sh --mode check
```

### Step 2 — Launch vLLM Server(s)
```bash
# Local 8 GB debugging
bash scripts/start_vllm.sh --profile local_dev_8gb

# Full-precision BF16 evaluation (80 GB GPU)
bash scripts/start_vllm.sh --profile prod_ag2_fixed
```

### Step 3 — Run All 4 Baselines + `TEWM`
```bash
# Example: 3-task retail smoke test
python scripts/run_experiment.py \
  --profile api_smoke_test \
  --domain retail \
  --method tewm \
  --task-ids 0 1 2 \
  --trials 1 \
  --seed 42 \
  --output-dir results/smoke_retail_tewm

# Full benchmark runs (swap --method: full_history | sliding_window | summary_every_k | memgpt_paging | tewm)
python scripts/run_experiment.py \
  --profile prod_ag2_fixed \
  --domain retail \
  --method full_history \
  --trials 4 \
  --seed 42 \
  --output-dir results/retail/full_history/seed_42

python scripts/run_experiment.py \
  --profile prod_ag2_fixed \
  --domain airline \
  --method tewm \
  --trials 4 \
  --seed 42 \
  --output-dir results/airline/tewm/seed_42
```

### Step 4 — Controlled Horizon Stress Tests ($L \in \{10, 20, 30, 40\}$)
```bash
for L in 10 20 30 40; do
  python scripts/run_experiment.py \
    --profile prod_ag2_fixed \
    --domain retail \
    --method tewm \
    --target-horizon "$L" \
    --trials 4 \
    --seed 42 \
    --output-dir "results/horizon/retail/L${L}/tewm"
done
```

### Step 5 — 6-Row Ablation Sweep
```bash
# Preview exact commands offline first
python scripts/run_ablations.py --profile prod_ag2_fixed --domain retail --dry-run

# Execute full sweep across seeds 42, 43, 44
python scripts/run_ablations.py \
  --profile prod_ag2_fixed \
  --domain retail \
  --seeds 42 43 44 \
  --trials 4 \
  --output-root results/ablations
```

### Step 6 — Tier-1 Audit, Paired Statistics & Publication Figures
```bash
# Main benchmark report (Markdown + summary_report.json + summary_table.tex)
python scripts/analyze_results.py \
  --results-dir results/retail \
  --baseline-method full_history

# 6-row ablation report (ablation_report.json + ablation_table.tex)
python scripts/analyze_results.py \
  --ablation-dir results/ablations/retail

# Generate Okabe-Ito vector PDF + 300-DPI PNG figures (fig1–fig4)
python scripts/plot_figures.py \
  --summary-report results/retail/summary_report.json \
  --ablation-report results/ablations/retail/ablation_report.json \
  --output-dir paper/figures
```

### Step 7 — Human Validation & 50-Case Error Taxonomy
```bash
# Export human_audit_100.csv/.md and error_taxonomy_50.csv/.md
python scripts/prepare_human_audit.py \
  --results-dir results/ \
  --output-dir results/human_validation \
  --seed 42

# After labeling CSVs, compute Cohen's kappa and error_taxonomy_table.tex
python scripts/score_human_audit.py \
  --audit-csv results/human_validation/human_audit_100.csv \
  --taxonomy-csv results/human_validation/error_taxonomy_50.csv \
  --output-dir results/human_validation
```

### Step 8 — Interactive 3-Pane Viva Demo
```bash
streamlit run demo/app.py
```
- **Replay Trajectory (Zero-GPU Viva Mode):** Defaults to `demo/sample_trajectory.json` (clearly labeled synthetic fixture) and auto-discovers any real `results/**/trajectories.jsonl` files. Step turn-by-turn across Dialogue & Tool Calls, Live Typed Memory Diffs + Sanitizer Gate alerts, and Cumulative Token / Tier-1 Compliance Diagnostics.
- **Live Agent Mode:** Connects to the configured `api_smoke_test`, `local_dev_8gb`, or `prod_ag2_fixed` endpoint and fails loudly if unreachable (never substitutes mocks).

---

## 6. Output Schema & Results Status

Every line in `<output-dir>/trajectories.jsonl` validates strictly against `TrajectoryRecord` (`extra="forbid"` in `src/agents/wrapper.py`):

| Field | Type | Description |
| :--- | :--- | :--- |
| `task_id`, `trial`, `seed` | `int` | Episode identity and random seed |
| `method`, `domain` | `str` | Method name and `retail` / `airline` domain |
| `success`, `reward` | `bool`, `float` | Official `tau-bench` task outcome |
| `total_tokens` | `int` | **Strictly equals `agent_tokens + updater_tokens`** |
| `agent_tokens`, `updater_tokens` | `int` | Exact prompt + completion sums (no hidden auxiliary calls) |
| `tool_calls`, `tool_call_count` | `list`, `int` | Structured domain tool call log (`step`, `name`, `arguments`, `result`) |
| `turn_count`, `messages` | `int`, `list` | Turn count and full message trace |
| `target_horizon`, `injected_distractor_turns`, `realized_turns` | `int\|null`, `int`, `int` | Horizon stress-test tracking |
| `cli_command` | `str` | Exact reproducible CLI command |

Official BF16 GPU benchmark runs are tracked in **[`results/EXPERIMENT_LOG.md`](results/EXPERIMENT_LOG.md)** (currently pending GPU execution — **zero fabricated numbers** appear in this repository or in `paper/main.tex`).

---

## 7. Manuscript & One-Command Reproducibility

- **Manuscript:** [`paper/main.tex`](paper/main.tex) (official Elsevier `elsarticle` format) and [`paper/references.bib`](paper/references.bib).
- **Build PDF:**
  ```bash
  cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
  ```
- **Full automated reproduction (on an 80 GB BF16 GPU host):**
  ```bash
  bash scripts/reproduce_all.sh --mode full
  ```

---

## 8. Citation, License & Scientific Integrity

```bibtex
@misc{srivastva2026tewm,
  title={Typed Episodic Working Memory for Policy-Compliant Small-Model Tool Agents Over Long Horizons},
  author={Srivastva, Arul},
  year={2026},
  howpublished={\url{https://github.com/ArulSrivastva/Typed-Episodic-Working-Memory-for-Policy-Compliant-Small-Model-Tool-Agents-Over-Long-Horizons}}
}

@misc{yao2024taubench,
  title={$\tau$-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains},
  author={Yao, Shunyu and Shinn, Noah and Razavi, Pedram and Narasimhan, Karthik},
  year={2024},
  eprint={2406.12045},
  archivePrefix={arXiv},
  primaryClass={cs.AI}
}
```

- **Benchmark License:** `external/tau-bench` is pinned unmodified under the **MIT License** (Copyright (c) 2024 Sierra).
- **Anti-Leakage & Integrity:** All domain rules in `configs/retail_rules.json` and `configs/airline_rules.json` were derived strictly from `wiki.md` and official tool schemas (`tasks_test.py` was never inspected). Unreachable LLM endpoints fail loudly instead of falling back to mocks.
