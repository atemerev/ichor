#!/usr/bin/env bash
# Production launcher for Abliterated + De-CCP Qwen4-35B-A3B (NVFP4 + FP8-PLE) on 4x RTX 4090 (sm_89)
#
# Modes (pass via QWEN4_MODE or --mode <mode>):
#   balanced (default): TP4 + DFlash2 (block_size=4) + FP8-PLE pinned RAM + 446K KV cache
#                       -> 254 tok/s @ c=1 | 1,019 tok/s (193/agent) @ c=8 | 1,988 tok/s (93/agent) @ c=30
#   max-c1:             TP4 + DFlash2 (block_size=8) + FP8-PLE pinned RAM + 296K KV cache
#                       -> 454 tok/s @ c=1 (ITL 2.20ms) | 1,568 tok/s @ c=30
#   max-ctx:            TP4 (no spec) + FP8-PLE pinned RAM + 999K KV cache (~1M context pool)
#                       -> 184 tok/s @ c=1 | 2,068 tok/s @ c=30
#
# Usage:
#   /opt/llms/serve-qwen4.sh [--mode balanced|max-c1|max-ctx] [--port 30000] [--bg]
set -euo pipefail

MODE="${QWEN4_MODE:-balanced}"
PORT="${QWEN4_PORT:-30000}"
HOST="${QWEN4_HOST:-127.0.0.1}"
BACKGROUND=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --bg) BACKGROUND=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-15"
export CXX=/usr/bin/g++-15
export CC=/usr/bin/gcc-15
export PATH="/opt/llms/qwen4-venv/bin:/usr/local/cuda-13.2/bin:$HOME/.cargo/bin:$PATH"
export NCCL_P2P_LEVEL=SYS
export SGLANG_SM89_FUSED_HC_COMBINE_NORM=1
export SGLANG_DFLASH_REPLICATE_MLP=1

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_PATH="${MODEL_PATH:-./models/Qwen4-35B-A3B-Uncensored-DeCCP-NVFP4}"
DFLASH_PATH="${DFLASH_PATH:-./models/Qwen4-35B-A3B-Dflash2}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b-uncensored-deccp}"
LOG_FILE="${LOG_FILE:-./logs/qwen4-server.log}"
PID_FILE="${PID_FILE:-./logs/qwen4-server.pid}"

ARGS=(
  -m sglang.launch_server
  --model-path "$MODEL_PATH"
  --served-model-name "$SERVED_NAME"
  --tp 4
  --host "$HOST"
  --port "$PORT"
  --trust-remote-code
  --ple-offload-embedding
  --qsa-indexer-dtype fp8_e4m3
  --mamba-ssm-dtype bfloat16
  --disable-prefill-cuda-graph
  --scheduler-recv-interval 4
  --reasoning-parser qwen4
  --tool-call-parser qwen4
)

case "$MODE" in
  balanced)
    ARGS+=(
      --mem-fraction-static 0.72
      --max-running-requests 40
      --max-mamba-cache-size 224
      --cuda-graph-max-bs-decode 36
      --speculative-algorithm DFLASH
      --speculative-draft-model-path "$DFLASH_PATH"
      --speculative-dflash-block-size 4
      --speculative-draft-kv-cache-dtype fp8_e4m3
      --speculative-use-block-verification
    )
    ;;
  max-c1)
    ARGS+=(
      --mem-fraction-static 0.68
      --max-running-requests 36
      --max-mamba-cache-size 192
      --cuda-graph-max-bs-decode 32
      --speculative-algorithm DFLASH
      --speculative-draft-model-path "$DFLASH_PATH"
      --speculative-dflash-block-size 8
      --speculative-draft-kv-cache-dtype fp8_e4m3
      --speculative-use-block-verification
    )
    ;;
  max-ctx)
    ARGS+=(
      --mem-fraction-static 0.85
      --max-running-requests 48
      --max-mamba-cache-size 256
      --cuda-graph-max-bs-decode 48
    )
    ;;
  *)
    echo "Invalid mode: $MODE (expected balanced | max-c1 | max-ctx)" >&2
    exit 1
    ;;
esac

if [[ "$BACKGROUND" == "1" ]]; then
  echo "[serve-qwen4] Starting mode=$MODE on http://${HOST}:${PORT} (log: ${LOG_FILE})..."
  nohup setsid "$PYTHON_BIN" "${ARGS[@]}" >"$LOG_FILE" 2>&1 < /dev/null &
  PID=$!
  echo "$PID" > "$PID_FILE"
  for i in $(seq 1 90); do
    if curl -sf "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
      echo "[serve-qwen4] Ready (PID $PID) in $((i*2))s -> http://${HOST}:${PORT}/v1"
      exit 0
    fi
    if ! kill -0 "$PID" 2>/dev/null; then
      echo "[serve-qwen4] FAILED (PID $PID exited). Tail of log:"
      tail -n 40 "$LOG_FILE"
      exit 1
    fi
    sleep 2
  done
  echo "[serve-qwen4] Timed out waiting for /health"
  exit 1
else
  exec "$PYTHON_BIN" "${ARGS[@]}"
fi
