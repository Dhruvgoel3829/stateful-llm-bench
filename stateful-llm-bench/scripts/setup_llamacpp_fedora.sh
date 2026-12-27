#!/usr/bin/env bash
# One-time setup on Fedora: python env, llama.cpp, Qwen GGUF.
#
#   GPU=auto   (default) vulkan if an NVIDIA/Vulkan stack is present, else cpu. NEVER auto-picks cuda:
#              nvcc is very often incompatible with Fedora's (newer) gcc, so CUDA is opt-in only.
#   GPU=vulkan  works on the host with the NVIDIA proprietary driver; no CUDA toolkit needed (recommended)
#   GPU=cuda    fastest, but needs a CUDA toolkit whose max supported gcc >= Fedora's gcc. If cmake fails in
#               CMakeCUDACompilerId.cu, see the hint printed below. Optional overrides:
#                 CUDA_EXTRA_FLAGS=-allow-unsupported-compiler   (skip nvcc's gcc version check; may or may not work)
#                 CUDA_HOST_CC=/usr/bin/gcc-14                   (use an older, nvcc-compatible gcc if installed)
#               Upstream recommends a toolbox container: third_party/llama.cpp/docs/backend/CUDA-FEDORA.md
#   GPU=cpu     what the first version of this script silently did (cause of "not using my dGPU")
#
# Usage:  GPU=vulkan scripts/setup_llamacpp_fedora.sh
# Package/repo names below could not be verified from the dev sandbox; adjust if dnf/hf complain.
set -euo pipefail
cd "$(dirname "$0")/.."

GPU="${GPU:-auto}"
if [ "$GPU" = auto ]; then
  if command -v nvidia-smi >/dev/null 2>&1 || command -v vulkaninfo >/dev/null 2>&1; then GPU=vulkan
  else GPU=cpu; fi
fi
echo ">> llama.cpp backend: $GPU"

sudo dnf install -y --setopt=strict=0 git cmake gcc-c++ python3 python3-pip pciutils
case "$GPU" in
  cuda)   FLAGS="-DGGML_CUDA=ON"
          [ -n "${CUDA_HOST_CC:-}" ]     && FLAGS="$FLAGS -DCMAKE_CUDA_HOST_COMPILER=$CUDA_HOST_CC"
          [ -n "${CUDA_EXTRA_FLAGS:-}" ] && FLAGS="$FLAGS -DCMAKE_CUDA_FLAGS=$CUDA_EXTRA_FLAGS" ;;
  vulkan) FLAGS="-DGGML_VULKAN=ON"
          sudo dnf install -y --setopt=strict=0 vulkan-headers vulkan-loader-devel vulkan-tools glslc spirv-headers-devel ;;
  cpu)    FLAGS="" ;;
  *) echo "GPU must be auto|cuda|vulkan|cpu"; exit 1 ;;
esac

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt "huggingface_hub[cli]"

mkdir -p third_party models/qwen
[ -d third_party/llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp third_party/llama.cpp
BUILD="third_party/llama.cpp/build-$GPU"
if ! cmake -S third_party/llama.cpp -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF $FLAGS; then
  echo
  echo "!! cmake configure failed for GPU=$GPU."
  if [ "$GPU" = cuda ]; then
    echo "!! Find the REAL error (it is above 'N errors detected in the compilation of CMakeCUDACompilerId.cu'):"
    echo "!!   gcc --version | head -1; nvcc --version | tail -2"
    echo "!!   look for: 'unsupported GNU version' (gcc too new), 'Unsupported gpu architecture' (CUDA too old for your GPU),"
    echo "!!   or glibc math 'exception specification' errors."
    echo "!! CMake caches the failed compiler check: rm -rf $BUILD before retrying."
    echo "!! Or skip CUDA: GPU=vulkan $0"
  fi
  exit 1
fi
cmake --build "$BUILD" -j"$(nproc)" --target llama-server
echo "$BUILD" > third_party/.build_dir

# Default model: Qwen2.5-1.5B-Instruct, Q4_K_M (assumption - keep it fixed across all runs)
[ -f models/qwen/qwen2.5-1.5b-instruct-q4_k_m.gguf ] || \
  hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf --local-dir models/qwen

echo "Done. Next: scripts/check_gpu.sh  then  scripts/serve.sh"
