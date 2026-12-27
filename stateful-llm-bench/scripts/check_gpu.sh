#!/usr/bin/env bash
# Diagnose why llama.cpp isn't using the dGPU. Paste the full output back if it's still CPU-only.
cd "$(dirname "$0")/.."
echo "== GPUs on the PCI bus";        lspci | grep -i -E "vga|3d|display"
echo; echo "== NVIDIA driver";         nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>&1 | head -3 \
                                         || echo "nvidia-smi failed -> driver not loaded (Secure Boot? akmods not built?)"
echo; echo "== Vulkan devices";        vulkaninfo --summary 2>/dev/null | grep -E "deviceName|deviceType" || echo "vulkaninfo missing or no Vulkan device"
echo; echo "== CUDA toolkit on host";  (command -v nvcc >/dev/null && nvcc --version | tail -1) || echo "no nvcc (fine if using Vulkan)"
BUILD="$(cat third_party/.build_dir 2>/dev/null || echo third_party/llama.cpp/build)"
echo; echo "== Which backend your llama-server was BUILT with: $BUILD"
echo; echo "== Devices llama-server can see (need your NVIDIA card here, and not only 'CPU')"
"$BUILD/bin/llama-server" --list-devices 2>&1 | head -12
echo; echo "== Is llama-server running, and is it on the GPU?"
nvidia-smi 2>/dev/null | grep -i llama || echo "llama-server not listed by nvidia-smi (not running, or running on CPU/iGPU)"
