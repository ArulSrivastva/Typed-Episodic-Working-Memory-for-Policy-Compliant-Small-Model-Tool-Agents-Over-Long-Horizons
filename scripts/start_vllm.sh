#!/usr/bin/env bash
set -euo pipefail

# Launch vLLM server(s) for AG2 according to hardware profile.
# Usage:
#   bash scripts/start_vllm.sh --profile local_dev_8gb
#   bash scripts/start_vllm.sh --profile prod_ag2_fixed

PROFILE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      if [[ $# -lt 2 ]]; then
        echo "Error: --profile requires an argument (local_dev_8gb | prod_ag2_fixed)" >&2
        exit 1
      fi
      PROFILE="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 --profile <local_dev_8gb|prod_ag2_fixed>"
      exit 0
      ;;
    *)
      echo "Error: Unknown argument '$1'" >&2
      echo "Usage: $0 --profile <local_dev_8gb|prod_ag2_fixed>" >&2
      exit 1
      ;;
  esac
done

if [[ -z "${PROFILE}" ]]; then
  echo "Error: Missing required flag --profile (local_dev_8gb | prod_ag2_fixed)" >&2
  exit 1
fi

case "${PROFILE}" in
  local_dev_8gb)
    echo "[AG2] Starting vLLM (local_dev_8gb): Qwen/Qwen2.5-7B-Instruct-AWQ on port 8000"
    exec python3 -m vllm.entrypoints.openai.api_server \
      --model Qwen/Qwen2.5-7B-Instruct-AWQ \
      --quantization awq_marlin \
      --max-model-len 8192 \
      --gpu-memory-utilization 0.85 \
      --port 8000 \
      --enable-auto-tool-choice \
      --tool-call-parser hermes
    ;;
  prod_ag2_fixed)
    echo "[AG2] Starting vLLM (prod_ag2_fixed): BF16 7B agent (port 8000) + BF16 14B user sim (port 8001)"
    mkdir -p logs
    python3 -m vllm.entrypoints.openai.api_server \
      --model Qwen/Qwen2.5-7B-Instruct \
      --dtype bfloat16 \
      --max-model-len 32768 \
      --gpu-memory-utilization 0.45 \
      --port 8000 \
      --enable-auto-tool-choice \
      --tool-call-parser hermes \
      > logs/vllm_agent_7b.log 2>&1 &
    AGENT_PID=$!

    python3 -m vllm.entrypoints.openai.api_server \
      --model Qwen/Qwen2.5-14B-Instruct \
      --dtype bfloat16 \
      --max-model-len 16384 \
      --gpu-memory-utilization 0.45 \
      --port 8001 \
      > logs/vllm_user_14b.log 2>&1 &
    USER_PID=$!

    echo "[AG2] Launched AGENT_PID=${AGENT_PID} (port 8000), USER_PID=${USER_PID} (port 8001)"
    echo "[AG2] Logs: logs/vllm_agent_7b.log, logs/vllm_user_14b.log"
    trap 'kill "${AGENT_PID}" "${USER_PID}" 2>/dev/null || true' INT TERM EXIT
    wait "${AGENT_PID}" "${USER_PID}"
    ;;
  *)
    echo "Error: Unsupported profile '${PROFILE}'. Choose 'local_dev_8gb' or 'prod_ag2_fixed'." >&2
    exit 1
    ;;
esac
