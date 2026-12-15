#!/usr/bin/env bash
set -e

echo "======================================================="
echo "  cluster: Single Cloud GPU Host (Alpaca Engine)"
echo "  Powered by https://github.com/Chintanpatel24/Alpaca"
echo "======================================================="

PORT=8080
MODEL=""
CUSTOM_CTX=""
TOKEN=""
DRY_RUN=0

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --port|-p) PORT="$2"; shift ;;
        --model|-m) MODEL="$2"; shift ;;
        --ctx-size|-c) CUSTOM_CTX="$2"; shift ;;
        --token|-t) TOKEN="$2"; shift ;;
        --dry-run) DRY_RUN=1 ;;
        *) echo "[WARN] Unknown parameter: $1" ;;
    esac
    shift
done

# 1. GPU Detection
GPU_COUNT=1
TOTAL_VRAM_MB=16384
GPU_NAME="Tesla T4"

if command -v nvidia-smi &> /dev/null; then
    DETECTED_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)
    DETECTED_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
    DETECTED_VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END {print s}')
    if [ -n "$DETECTED_NAME" ]; then GPU_NAME="$DETECTED_NAME"; fi
    if [ "$DETECTED_COUNT" -gt 0 ] 2>/dev/null; then GPU_COUNT="$DETECTED_COUNT"; fi
    if [ -n "$DETECTED_VRAM" ] && [ "$DETECTED_VRAM" -gt 0 ] 2>/dev/null; then TOTAL_VRAM_MB="$DETECTED_VRAM"; fi
fi

TOTAL_VRAM_GB=$((TOTAL_VRAM_MB / 1024))
echo "[GPU] Detected: ${GPU_COUNT}x ${GPU_NAME} (Total VRAM: ${TOTAL_VRAM_GB} GB / ${TOTAL_VRAM_MB} MB)"

if [ -n "$CUSTOM_CTX" ]; then
    CTX_SIZE="$CUSTOM_CTX"
elif [ "$TOTAL_VRAM_MB" -le 16384 ]; then
    CTX_SIZE=16384
else
    CTX_SIZE=32768
fi
echo "[CONFIG] Engine: alpaca | Mode: single | Context: ${CTX_SIZE} | Port: ${PORT}"

if [ "$DRY_RUN" -eq 1 ]; then
    echo "[DRY-RUN] Alpaca single-notebook host verification complete."
    exit 0
fi

export CLUSTER_MODE="single"
export CLUSTER_ENGINE="alpaca"
export ALPACA_CTX="$CTX_SIZE"
if [ -n "$MODEL" ]; then export ALPACA_MODEL="$MODEL"; fi
if [ -n "$TOKEN" ]; then export CLUSTER_TOKEN="$TOKEN"; fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd || pwd)"
if [ -f "${SCRIPT_DIR}/remote/server.py" ]; then
    exec python3 "${SCRIPT_DIR}/remote/server.py" --mode single --engine alpaca ${MODEL:+--model "$MODEL"}
fi

SERVER_URL="${CLUSTER_SERVER_URL:-https://raw.githubusercontent.com/Chintanpatel24/cluster/main/remote/server.py}"
echo "[SETUP] Fetching remote Alpaca supervisor..."
curl -fsSL "$SERVER_URL" -o /tmp/cluster_server.py
exec python3 /tmp/cluster_server.py --mode single --engine alpaca ${MODEL:+--model "$MODEL"}
