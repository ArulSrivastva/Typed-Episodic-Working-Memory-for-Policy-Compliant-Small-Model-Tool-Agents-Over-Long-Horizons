#!/usr/bin/env bash
set -euo pipefail

# One-command reproduction script for TEWM (AG2 protocol).
# Usage:
#   bash scripts/reproduce_all.sh --mode check
#   bash scripts/reproduce_all.sh --mode full

MODE="check"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      if [[ $# -lt 2 ]]; then
        echo "Error: --mode requires an argument (check | full)" >&2
        exit 1
      fi
      MODE="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 --mode <check|full>"
      exit 0
      ;;
    *)
      echo "Error: Unknown argument '$1'" >&2
      exit 1
      ;;
  esac
done

case "${MODE}" in
  check)
    echo "[TEWM] Running verification checks..."
    pytest -v
    python3 scripts/run_ablations.py --profile prod_ag2_fixed --domain retail --dry-run
    python3 scripts/run_ablations.py --profile prod_ag2_fixed --domain airline --dry-run
    if [[ -n "$(git -C external/tau-bench status --short)" ]]; then
      echo "Error: external/tau-bench has uncommitted modifications!" >&2
      exit 1
    fi
    python3 -c '
import re
from pathlib import Path
tex = Path("paper/main.tex").read_text(encoding="utf-8")
bib = Path("paper/references.bib").read_text(encoding="utf-8")
bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
cite_keys = set()
for grp in re.findall(r"\\cite\{([^}]+)\}", tex):
    for key in grp.split(","):
        cite_keys.add(key.strip())
missing = sorted(cite_keys - bib_keys)
if missing:
    raise SystemExit(f"Missing BibTeX keys: {missing}")
print(f"[TEWM] Citation check OK ({len(cite_keys)} unique citations matched).")
'
    echo "[TEWM] Check mode passed."
    ;;
  full)
    echo "[TEWM] Executing full prod_ag2_fixed pipeline (seeds 42 43 44, trials=4)..."
    SEEDS=(42 43 44)
    DOMAINS=(retail airline)
    METHODS=(full_history sliding_window summary_every_k memgpt_paging tewm)
    HORIZONS=(10 20 30 40)

    for domain in "${DOMAINS[@]}"; do
      for method in "${METHODS[@]}"; do
        for seed in "${SEEDS[@]}"; do
          python3 scripts/run_experiment.py \
            --profile prod_ag2_fixed \
            --domain "${domain}" \
            --method "${method}" \
            --trials 4 \
            --seed "${seed}" \
            --output-dir "results/${domain}/${method}/seed_${seed}"
        done
      done

      for L in "${HORIZONS[@]}"; do
        for method in full_history tewm; do
          python3 scripts/run_experiment.py \
            --profile prod_ag2_fixed \
            --domain "${domain}" \
            --method "${method}" \
            --target-horizon "${L}" \
            --trials 4 \
            --seed 42 \
            --output-dir "results/horizon/${domain}/L${L}/${method}"
        done
      done

      python3 scripts/run_ablations.py \
        --profile prod_ag2_fixed \
        --domain "${domain}" \
        --seeds 42 43 44 \
        --trials 4 \
        --output-root results/ablations

      python3 scripts/analyze_results.py \
        --results-dir "results/${domain}" \
        --baseline-method full_history

      python3 scripts/analyze_results.py \
        --ablation-dir "results/ablations/${domain}"
    done

    python3 scripts/plot_figures.py \
      --summary-report results/retail/summary_report.json \
      --ablation-report results/ablations/retail/ablation_report.json \
      --output-dir paper/figures

    echo "[TEWM] Full reproduction pipeline completed."
    ;;
  *)
    echo "Error: Unsupported mode '${MODE}'. Choose 'check' or 'full'." >&2
    exit 1
    ;;
esac
