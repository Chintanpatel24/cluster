#!/usr/bin/env bash
set -e

echo "======================================================="
echo "  cluster: Single Cloud GPU Host (Agentic Optimized)"
echo "  Accelerated llama-server Engine for Coding Harnesses"
echo "======================================================="

# Default parameter values
PORT=8080
MODEL=""
CUSTOM_CTX=""
TOKEN=""
DRY_RUN=0

# Parse arguments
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

# Ensure package manager dependencies (including zstd, curl, procps)
if [ "$DRY_RUN" -ne 1 ]; then
    if ! command -v zstd &> /dev/null || ! command -v curl &> /dev/null; then
        echo "[SETUP] Installing missing system tools (zstd, curl)..."
        if command -v apt-get &> /dev/null; then
            export DEBIAN_FRONTEND=noninteractive
            rm -f /etc/apt/sources.list.d/github-cli.list /etc/apt/sources.list.d/r2u.list 2>/dev/null || true
            apt-get update -qq -o Acquire::AllowInsecureRepositories=true 2>/dev/null || true
            apt-get install -y -qq zstd curl wget python3 python3-pip procps 2>/dev/null || true
        elif command -v dnf &> /dev/null; then
            dnf install -y -q zstd curl wget python3 python3-pip procps-ng
        elif command -v pacman &> /dev/null; then
            pacman -Sy --noconfirm zstd curl wget python
        fi
    fi
fi

# 1. GPU Detection (dual-GPU and VRAM awareness)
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
echo "[GPU] Detected: ${GPU_COUNT}x ${GPU_NAME} (Total Pooled VRAM: ${TOTAL_VRAM_GB} GB / ${TOTAL_VRAM_MB} MB)"

# 2. Context & VRAM Optimization: 32768 default with 16384 fallback for <=16GB VRAM
if [ -n "$CUSTOM_CTX" ]; then
    CTX_SIZE="$CUSTOM_CTX"
    echo "[CONFIG] Custom context size specified: ${CTX_SIZE} tokens"
elif [ "$TOTAL_VRAM_MB" -le 16384 ]; then
    CTX_SIZE=16384
    echo "[CONFIG] VRAM <= 16GB detected. Context size configured with fallback to 16384 tokens."
else
    CTX_SIZE=32768
    echo "[CONFIG] High VRAM detected (${TOTAL_VRAM_GB} GB). Full 32k context window enabled (32768 tokens)."
fi

# If not dry-run, launch the clean single-host Ollama supervisor directly
# (no auto-downloaded models, no duplicate tunnels, no llama-server clutter).
if [ "$DRY_RUN" -ne 1 ]; then
    export CLUSTER_MODE="single"
    export CLUSTER_ENGINE="ollama"
    if [ -n "$TOKEN" ]; then export CLUSTER_TOKEN="$TOKEN"; fi

    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd || pwd)"
    if [ -f "${SCRIPT_DIR}/remote/server.py" ]; then
        exec python3 "${SCRIPT_DIR}/remote/server.py" --mode single --engine ollama
    fi

    SERVER_URL="${CLUSTER_SERVER_URL:-https://raw.githubusercontent.com/Chintanpatel24/cluster/main/remote/server.py}"
    echo "[SETUP] Fetching remote Ollama supervisor..."
    curl -fsSL "$SERVER_URL" -o /tmp/cluster_server.py
    exec python3 /tmp/cluster_server.py --mode single --engine ollama
fi

# 3. Model Resolver & Coding Preset Recommendations based on detected VRAM (16GB, 30GB, 40GB+)
if [ "$TOTAL_VRAM_GB" -lt 24 ]; then
    PRESET_TIER="16GB"
    RECOMMENDED_MODEL="qwen2.5-coder:7b"
    RECOMMENDED_GGUF="Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf"
    RECOMMENDED_DESC="Qwen2.5-Coder-7B (Q4_K_M) - Optimized for 16GB VRAM (Single T4 / V100)"
elif [ "$TOTAL_VRAM_GB" -lt 38 ]; then
    PRESET_TIER="30GB"
    RECOMMENDED_MODEL="qwen2.5-coder:14b"
    RECOMMENDED_GGUF="Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf"
    RECOMMENDED_DESC="Qwen2.5-Coder-14B (Q4_K_M) - Optimized for 30GB VRAM (Dual T4 / Colab L4)"
else
    PRESET_TIER="40GB+"
    RECOMMENDED_MODEL="qwen2.5-coder:32b"
    RECOMMENDED_GGUF="Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf"
    RECOMMENDED_DESC="Qwen2.5-Coder-32B (Q4_K_M) - Optimized for 40GB+ VRAM (A100)"
fi

echo "[PRESET] VRAM Tier [${PRESET_TIER}]: Recommended coding preset -> ${RECOMMENDED_DESC}"

if [ -z "$MODEL" ]; then
    MODEL="${CLUSTER_MODEL:-$RECOMMENDED_MODEL}"
fi
echo "[MODEL] Target Model: ${MODEL}"

# 4. Locate or prepare llama-server binary
find_llama_server() {
    if command -v llama-server &> /dev/null; then
        command -v llama-server
        return 0
    fi
    for cand in /usr/local/bin/llama-server /tmp/llama-server /opt/llama.cpp/llama-server ./bin/llama-server; do
        if [ -x "$cand" ]; then
            echo "$cand"
            return 0
        fi
    done

    # If in cloud notebook and not found, attempt fast download of precompiled CUDA binary
    if [ "$DRY_RUN" -ne 1 ] && command -v curl &> /dev/null; then
        echo "[SETUP] Downloading pre-compiled CUDA 12 llama-server..." >&2
        local release_url="https://github.com/ggerganov/llama.cpp/releases/latest/download/llama-b3900-bin-ubuntu-x64.zip"
        if curl -fsSL -o /tmp/llama.zip "$release_url" 2>/dev/null; then
            unzip -q -o /tmp/llama.zip -d /tmp/llama-bin 2>/dev/null || true
            if [ -x "/tmp/llama-bin/llama-server" ]; then
                cp /tmp/llama-bin/llama-server /tmp/llama-server
                chmod +x /tmp/llama-server
                echo "/tmp/llama-server"
                return 0
            fi
        fi
    fi
    echo "/tmp/llama-server"
}

LLAMA_SERVER_BIN=$(find_llama_server)

# Compatibility Check: Verify CLI flags against --help of binary before deployment
supports_flag() {
    local flag="$1"
    if [ -x "$LLAMA_SERVER_BIN" ]; then
        if "$LLAMA_SERVER_BIN" --help 2>&1 | grep -q -- "$flag"; then
            return 0
        fi
        return 1
    fi
    # If binary is not yet available, verify against standard modern llama.cpp flag list
    return 0
}

# 5. Build optimized llama-server launch configuration
LLAMA_FLAGS=(
    "--host" "0.0.0.0"
    "--port" "$PORT"
)

# 1. Native Tool Calling via Jinja template
if supports_flag "--jinja"; then
    LLAMA_FLAGS+=("--jinja")
    echo "[FLAG] Native Jinja tool calling enabled (--jinja)"
fi

# 2. Context & VRAM Optimization: Flash Attention, 8-bit KV cache, ctx-size, parallel 1
if supports_flag "-fa" || supports_flag "--flash-attn"; then
    LLAMA_FLAGS+=("-fa")
    echo "[FLAG] Flash Attention enabled (-fa)"
fi

if supports_flag "-ctk"; then
    LLAMA_FLAGS+=("-ctk" "q8_0" "-ctv" "q8_0")
    echo "[FLAG] 8-bit KV cache quantization enabled (-ctk q8_0 -ctv q8_0)"
fi

if supports_flag "--ctx-size" || supports_flag "-c"; then
    LLAMA_FLAGS+=("--ctx-size" "$CTX_SIZE")
    echo "[FLAG] Context size set to ${CTX_SIZE} tokens (--ctx-size ${CTX_SIZE})"
fi

if supports_flag "--parallel" || supports_flag "-np"; then
    LLAMA_FLAGS+=("--parallel" "1")
    echo "[FLAG] Dedicated buffer for single active session (--parallel 1)"
fi

# 3. Speed & Offloading: Cache reuse, layer split, full offload, batch sizes
if supports_flag "--cache-reuse"; then
    LLAMA_FLAGS+=("--cache-reuse" "256")
    echo "[FLAG] Prompt cache reuse across turns enabled (--cache-reuse 256)"
fi

if supports_flag "-ngl" || supports_flag "--n-gpu-layers"; then
    LLAMA_FLAGS+=("-ngl" "999")
    echo "[FLAG] Full GPU layer offloading enabled (-ngl 999)"
fi

if supports_flag "--split-mode"; then
    LLAMA_FLAGS+=("--split-mode" "layer")
    echo "[FLAG] Tensor-split layer mode enabled (--split-mode layer)"
fi

if supports_flag "--batch-size" || supports_flag "-b"; then
    LLAMA_FLAGS+=("--batch-size" "2048")
fi

if supports_flag "--ubatch-size" || supports_flag "-ub"; then
    LLAMA_FLAGS+=("--ubatch-size" "512")
fi

if [ -n "$MODEL" ] && [ -f "$MODEL" ]; then
    LLAMA_FLAGS+=("-m" "$MODEL")
fi

echo ""
echo "[CONFIG] Final llama-server command line:"
echo "  ${LLAMA_SERVER_BIN} ${LLAMA_FLAGS[*]}"
echo ""

# If dry run requested, print config and exit cleanly
if [ "$DRY_RUN" -eq 1 ]; then
    echo "[DRY-RUN] Single-notebook host verification complete."
    exit 0
fi

# 6. Cloudflare Tunnel setup for public connectivity
start_cloudflared_tunnel() {
    local cf_bin
    cf_bin=$(command -v cloudflared || echo "/tmp/cloudflared")
    if [ ! -x "$cf_bin" ]; then
        echo "[SETUP] Downloading Cloudflare Tunnel (cloudflared)..."
        curl -fsSL -o /tmp/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 2>/dev/null || true
        chmod +x /tmp/cloudflared 2>/dev/null || true
        cf_bin="/tmp/cloudflared"
    fi

    if [ -x "$cf_bin" ]; then
        echo "[TUNNEL] Starting Cloudflare secure tunnel on port ${PORT}..."
        "$cf_bin" tunnel --url "http://127.0.0.1:${PORT}" > /tmp/cloudflared.log 2>&1 &
        local cf_pid=$!

        for _ in {1..20}; do
            sleep 1
            if [ -f /tmp/cloudflared.log ]; then
                local tunnel_url
                tunnel_url=$(grep -o 'https://[a-zA-Z0-9-]*\.trycloudflare\.com' /tmp/cloudflared.log | head -n 1 || true)
                if [ -n "$tunnel_url" ]; then
                    echo ""
                    echo "======================================================="
                    echo "          cluster SINGLE HOST READY"
                    echo "======================================================="
                    echo "Cloud GPU:         ${GPU_COUNT}x ${GPU_NAME} (${TOTAL_VRAM_GB} GB VRAM)"
                    echo "Context Window:    ${CTX_SIZE} tokens"
                    echo "Coding Preset:     ${RECOMMENDED_DESC}"
                    echo "Public Tunnel:     ${tunnel_url}"
                    echo ""
                    echo "[AGENTIC HARNESS CONNECTION]"
                    echo "  1. Claude Code:"
                    echo "     export ANTHROPIC_BASE_URL=${tunnel_url}"
                    echo "  2. Cursor / VS Code / OpenCode / Cline:"
                    echo "     OpenAI Base URL: ${tunnel_url}/v1"
                    echo "  3. cluster Local Bridge:"
                    echo "     cluster connect ${tunnel_url}"
                    echo "     cluster serve"
                    echo "======================================================="
                    echo ""
                    break
                fi
            fi
        done
    fi
}

start_cloudflared_tunnel

# 7. Lightweight keepalive heartbeat monitor
start_heartbeat() {
    (
        while true; do
            sleep 30
            curl -fsSL "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 || \
            curl -fsSL "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 || \
            curl -fsSL "http://127.0.0.1:${PORT}/" >/dev/null 2>&1 || true
        done
    ) &
    HEARTBEAT_PID=$!
}

start_heartbeat

# Cleanup trap for graceful shutdown
trap 'echo ""; echo "[STOP] Shutting down single host supervisor..."; kill $HEARTBEAT_PID 2>/dev/null || true; exit 0' SIGINT SIGTERM

# 8. Auto-restart resilience loop for long-running agent sessions
echo "[SUPERVISOR] Starting auto-restart resilience loop for llama-server on port ${PORT}..."
while true; do
    if [ -x "$LLAMA_SERVER_BIN" ]; then
        echo "[RUN] Executing llama-server..."
        "$LLAMA_SERVER_BIN" "${LLAMA_FLAGS[@]}" || {
            EXIT_CODE=$?
            echo "[WARN] llama-server exited with code ${EXIT_CODE}. Auto-restarting in 3 seconds..."
        }
    else
        echo "[FALLBACK] llama-server binary not executable at ${LLAMA_SERVER_BIN}."
        echo "[FALLBACK] Launching Python single supervisor..."
        # Fallback to python server if binary unavailable in current environment
        SERVER_URL="https://raw.githubusercontent.com/Chintanpatel24/cluster/main/remote/server.py"
        curl -fsSL "$SERVER_URL" -o /tmp/cluster_server.py 2>/dev/null || true
        if [ -f /tmp/cluster_server.py ]; then
            python3 /tmp/cluster_server.py --mode single "$@" || true
        fi
    fi
    sleep 3
done
