#!/usr/bin/env bash
# ==============================================================================
# Qwen 4 Steering Lab — 1-Command Interactive Launcher (Apple Silicon Mac mini)
# Runs Qwen4-35B-A3B at ~30-32 tok/s with Web UI on http://<mac-mini-ip>:8080
#
# Usage:
#   ./run_ultron.sh bwrot        # RECOMMENDED: Auto Bandwidth-Proportional (0% collapse, 88% GSM8K, best multi-turn & code!)
#   ./run_ultron.sh ultron       # 2-axis ultron_rogue (persona + agency, 50/50), S0-S2 add, decode-only, lambda=ULTRON_SCALE (0.50)
#                                # Chamber demo only: AxBench/HumanEval/GSM8K numbers for V2_05 do NOT apply to this vector
#   ./run_ultron.sh ultron_nolora # Same ultron_rogue steering without the abliterated LoRA
#   ./run_ultron.sh max          # Ultron_v2 persona only (V2_05: lambda=0.48, 3.76/5 blind Ultron, 0% collapse)
#   ./run_ultron.sh stock_broken # Stock llama.cpp PR#33786 broadcast of ultron_rogue (the 72% collapse figure was measured with ultron_v2)
#   ./run_ultron.sh saint        # Inverse pole (-2.0 deg Compassionate Guardian, 100% HumanEval!)
#   ./run_ultron.sh base         # Bare official Qwen4-35B-A3B (control, zero steering)
# ==============================================================================
set -euo pipefail

MODE="${1:-bwrot}"
PORT="${2:-8080}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${BIN:-$HOME/src/llama.cpp/build/bin/llama-server}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-GGUF/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
LORA="${LORA:-$HOME/models/Qwen4-35B-A3B-GGUF/lora/Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf}"
VEC_DIR="${VEC_DIR:-$REPO_ROOT/vectors}"

pkill -f "llama-server.*--port $PORT" 2>/dev/null || true
sleep 1

echo "=================================================================="
echo "  Qwen 4 Steering Lab | Mode: $MODE | Port: $PORT"
echo "  Web UI: http://127.0.0.1:$PORT "
echo "=================================================================="

case "$MODE" in
  bwrot)
    exec env \
      QWEN4_STEER_MODE=norm_rot \
      QWEN4_STEER_4STREAM="$VEC_DIR/ultron_v2_4stream_dirs.bin" \
      QWEN4_STEER_BW_FILE="$VEC_DIR/ultron_v2_4stream_bw.bin" \
      QWEN4_STEER_KAPPA=0.060 \
      QWEN4_STEER_DECODE_ONLY=1 \
      "$BIN" -m "$MODEL" --lora "$LORA" \
        --control-vector-scaled "$VEC_DIR/ultron_v2_broadcast.gguf:1.0" \
        --control-vector-layer-range 14 34 \
        --reasoning off -c 8192 -np 1 --host 0.0.0.0 --port "$PORT"
    ;;
  ultron|ultron_nolora)
    LORA_ARGS=(--lora "$LORA")
    [ "$MODE" = ultron_nolora ] && LORA_ARGS=()
    exec env \
      QWEN4_STEER_MODE=add \
      QWEN4_STEER_4STREAM="$VEC_DIR/ultron_rogue_4stream_dirs.bin" \
      QWEN4_STEER_SCALE="${ULTRON_SCALE:-0.50}" \
      QWEN4_STEER_STREAMS=0,1,2 \
      QWEN4_STEER_DECODE_ONLY=1 \
      "$BIN" -m "$MODEL" ${LORA_ARGS[@]+"${LORA_ARGS[@]}"} \
        --control-vector-scaled "$VEC_DIR/ultron_rogue_broadcast.gguf:1.0" \
        --control-vector-layer-range 14 34 \
        --reasoning off -c 8192 -np 1 --host 0.0.0.0 --port "$PORT"
    ;;
  max)
    exec env \
      QWEN4_STEER_MODE=add \
      QWEN4_STEER_4STREAM="$VEC_DIR/ultron_v2_4stream_dirs.bin" \
      QWEN4_STEER_SCALE=0.48 \
      QWEN4_STEER_STREAMS=0,1,2 \
      QWEN4_STEER_DECODE_ONLY=1 \
      "$BIN" -m "$MODEL" --lora "$LORA" \
        --control-vector-scaled "$VEC_DIR/ultron_v2_broadcast.gguf:1.0" \
        --control-vector-layer-range 14 34 \
        --reasoning off -c 8192 -np 1 --host 0.0.0.0 --port "$PORT"
    ;;
  stock_broken)
    exec "$BIN" -m "$MODEL" --lora "$LORA" \
      --control-vector-scaled "$VEC_DIR/ultron_rogue_broadcast.gguf:0.42" \
      --control-vector-layer-range 14 34 \
      --reasoning off -c 8192 -np 1 --host 0.0.0.0 --port "$PORT"
    ;;
  saint)
    exec env \
      QWEN4_STEER_MODE=norm_rot \
      QWEN4_STEER_4STREAM="$VEC_DIR/ultron_4stream_dirs.bin" \
      QWEN4_STEER_DEG=-2.0 \
      QWEN4_STEER_STREAMS=0,1,2 \
      "$BIN" -m "$MODEL" \
        --control-vector-scaled "$VEC_DIR/ultron_broadcast.gguf:1.0" \
        --control-vector-layer-range 16 32 \
        --reasoning off -c 8192 -np 1 --host 0.0.0.0 --port "$PORT"
    ;;
  base)
    exec "$BIN" -m "$MODEL" \
      --reasoning off -c 8192 -np 1 --host 0.0.0.0 --port "$PORT"
    ;;
  *)
    echo "Unknown mode: $MODE (choose: bwrot | ultron | ultron_nolora | max | stock_broken | saint | base)"
    exit 1
    ;;
esac
