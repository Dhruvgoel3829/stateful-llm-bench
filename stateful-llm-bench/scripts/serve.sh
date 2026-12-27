#!/usr/bin/env bash
# Start llama-server for benchmarking.
#   NGL=99      offload all layers to the GPU (set NGL=0 for a CPU-only reference run)
#   DEVICE=...  pick a device by the name shown in `llama-server --list-devices`
#               (on iGPU+dGPU laptops the iGPU can be device 0 - set this to your NVIDIA card)
# Fixed flags for a fair comparison:  -np 1 (one slot), -c 8192 (>= longest convo ~5.8k tok + generation).
# Use IDENTICAL flags for every run you intend to compare.
cd "$(dirname "$0")/.."
BUILD="$(cat third_party/.build_dir 2>/dev/null || echo third_party/llama.cpp/build)"
MODEL="${1:-models/qwen/qwen2.5-1.5b-instruct-q4_k_m.gguf}"
ARGS=(-m "$MODEL" -c 8192 -np 1 --port 8080 --no-webui -ngl "${NGL:-99}")
[ -n "${DEVICE:-}" ] && ARGS+=(-dev "$DEVICE")
echo ">> $BUILD/bin/llama-server ${ARGS[*]}"
echo ">> WATCH THE LOG for: a GPU device line and 'offloaded N/N layers to GPU'. No such line = CPU only."
exec "$BUILD/bin/llama-server" "${ARGS[@]}"
