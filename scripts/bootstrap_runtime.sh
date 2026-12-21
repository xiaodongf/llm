#!/usr/bin/env bash
# Zero-sudo bootstrap for Qwen4-35B-A3B Local Lab & Deep Inspection Workbench.
# Builds llama.cpp b13559 natively against Ubuntu 22.04 GLIBC 2.35 using a zero-sudo
# micromamba CUDA 12.8 + CMake + Ninja toolchain targeting Ada Lovelace (sm_89).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VAULT_ROOT="/mnt/data2/llm-store"
BIN_DIR="${VAULT_ROOT}/bin"
LLAMA_DIR="${BIN_DIR}/llama-cpp"
CUDART_DIR="${BIN_DIR}/cudart"
TOOLCHAIN_DIR="${VAULT_ROOT}/toolchain"
MAMBA_ENV="${TOOLCHAIN_DIR}/cuda128"

LLAMA_TAG="b13559"
SWAP_TAG="v285"
SWAP_URL="https://github.com/mostlygeek/llama-swap/releases/download/${SWAP_TAG}/llama-swap_285_linux_amd64.tar.gz"

echo "=== [1/7] Creating NVMe vault directories under ${VAULT_ROOT} ==="
mkdir -p \
  "${BIN_DIR}" \
  "${LLAMA_DIR}" \
  "${CUDART_DIR}" \
  "${TOOLCHAIN_DIR}" \
  "${VAULT_ROOT}/gguf/qwen4-35b-a3b" \
  "${VAULT_ROOT}/hf_cache" \
  "${VAULT_ROOT}/activations/llama_slots" \
  "${VAULT_ROOT}/eval_logs" \
  "${VAULT_ROOT}/open-webui" \
  "${VAULT_ROOT}/tmp"

if [ ! -f "${REPO_ROOT}/.env" ]; then
  cp "${REPO_ROOT}/.env.example" "${REPO_ROOT}/.env"
  echo "Created ${REPO_ROOT}/.env from .env.example"
fi

echo "=== [2/7] Installing uv (zero-sudo into ~/.local/bin) ==="
export PATH="${HOME}/.local/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

echo "=== [3/7] Ensuring standalone Python 3.12 via uv ==="
uv python install 3.12

echo "=== [4/7] Building llama.cpp ${LLAMA_TAG} natively (zero-sudo CUDA 12.8, sm_89) ==="
if [ ! -f "${LLAMA_DIR}/.version_${LLAMA_TAG}_native_sm89" ]; then
  if [ ! -x "${BIN_DIR}/micromamba" ]; then
    echo "Installing micromamba into ${BIN_DIR}..."
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
      | tar -xvj -C "${BIN_DIR}" --strip-components=1 bin/micromamba
    chmod +x "${BIN_DIR}/micromamba"
  fi

  if [ ! -x "${MAMBA_ENV}/bin/nvcc" ] || [ ! -f "${MAMBA_ENV}/targets/x86_64-linux/include/nvml.h" ]; then
    echo "Installing/updating zero-sudo CUDA 12.8 build toolchain at ${MAMBA_ENV}..."
    "${BIN_DIR}/micromamba" install -y -p "${MAMBA_ENV}" \
      -c nvidia/label/cuda-12.8.1 -c conda-forge \
      cuda-nvcc cuda-cudart-dev libcublas-dev cuda-cccl cuda-nvml-dev cmake ninja pkg-config \
      || "${BIN_DIR}/micromamba" create -y -p "${MAMBA_ENV}" \
      -c nvidia/label/cuda-12.8.1 -c conda-forge \
      cuda-nvcc cuda-cudart-dev libcublas-dev cuda-cccl cuda-nvml-dev cmake ninja pkg-config
  fi

  SRC_DIR="${VAULT_ROOT}/tmp/llama.cpp-${LLAMA_TAG}"
  if [ ! -d "${SRC_DIR}/.git" ]; then
    rm -rf "${SRC_DIR}"
    git clone --depth 1 --branch "${LLAMA_TAG}" https://github.com/ggml-org/llama.cpp.git "${SRC_DIR}"
  fi

  BUILD_DIR="${SRC_DIR}/build"
  export PATH="${MAMBA_ENV}/bin:${PATH}"
  export CUDA_HOME="${MAMBA_ENV}"
  export CUDAToolkit_ROOT="${MAMBA_ENV}"

  cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DGGML_NATIVE=ON \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DCUDAToolkit_ROOT="${MAMBA_ENV}"

  cmake --build "${BUILD_DIR}" --target llama-server llama-cli llama-perplexity llama-bench -j 22

  rm -rf "${LLAMA_DIR:?}"/* "${CUDART_DIR:?}"/*
  cp -a "${BUILD_DIR}/bin/"* "${LLAMA_DIR}/"
  # Copy shared CUDA runtime libs needed at runtime so LD_LIBRARY_PATH is self-contained
  find "${MAMBA_ENV}/lib" "${MAMBA_ENV}/targets/x86_64-linux/lib" -maxdepth 2 \
    \( -name 'libcudart.so*' -o -name 'libcublas*.so*' -o -name 'libcublasLt*.so*' \) \
    -exec cp -a {} "${CUDART_DIR}/" \; 2>/dev/null || true

  rm -rf "${SRC_DIR}"
  touch "${LLAMA_DIR}/.version_${LLAMA_TAG}_native_sm89"
else
  echo "llama.cpp ${LLAMA_TAG} (native sm_89) already built at ${LLAMA_DIR}"
fi

echo "=== [5/7] Installing llama-swap ${SWAP_TAG} ==="
if [ ! -f "${BIN_DIR}/.llama_swap_${SWAP_TAG}" ]; then
  TMP_SWAP="${VAULT_ROOT}/tmp/llama-swap.tar.gz"
  curl -fL --retry 3 "${SWAP_URL}" -o "${TMP_SWAP}"
  tar -xzf "${TMP_SWAP}" -C "${BIN_DIR}" llama-swap
  chmod +x "${BIN_DIR}/llama-swap"
  rm -f "${TMP_SWAP}"
  touch "${BIN_DIR}/.llama_swap_${SWAP_TAG}"
else
  echo "llama-swap ${SWAP_TAG} already installed at ${BIN_DIR}/llama-swap"
fi

echo "=== [6/7] Syncing isolated Python 3.12 environments (.venv + .venv-sae) ==="
export UV_CACHE_DIR="${VAULT_ROOT}/tmp/uv-cache"
cd "${REPO_ROOT}"
uv sync --python 3.12
uv run python -m ipykernel install --user --name qwen4-lab --display-name "Python 3.12 (Qwen4 Lab)"

cd "${REPO_ROOT}/inspection/sae_sidecar"
uv sync --python 3.12
uv run python -m ipykernel install --user --name sae-sidecar --display-name "Python 3.12 (Gemma SAE Sidecar)"

echo "=== [7/7] Running Phase 0 Verification Gates ==="
cd "${REPO_ROOT}"
LD_LIBRARY_PATH="${LLAMA_DIR}:${CUDART_DIR}" "${LLAMA_DIR}/llama-server" --version | head -n 5
LD_LIBRARY_PATH="${LLAMA_DIR}:${CUDART_DIR}" "${LLAMA_DIR}/llama-server" --list-devices
LD_LIBRARY_PATH="${LLAMA_DIR}:${CUDART_DIR}" "${LLAMA_DIR}/llama-server" --help | grep -E -- '--ple|--spec-type' | head -n 6
LD_LIBRARY_PATH="${LLAMA_DIR}:${CUDART_DIR}" "${LLAMA_DIR}/llama-perplexity" --help | grep -E -- '--kl-divergence' | head -n 4
"${BIN_DIR}/llama-swap" --version

uv run python - << 'PY'
import torch, transformers, huggingface_hub, inspect_ai, nnsight, hf_xet
from transformers import Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration
print(f"[qwen4-lab] torch={torch.__version__} cuda={torch.cuda.is_available()} gpu={torch.cuda.get_device_name(0)}")
print(f"[qwen4-lab] transformers={transformers.__version__} huggingface_hub={huggingface_hub.__version__}")
print(f"[qwen4-lab] nnsight={nnsight.__version__} inspect_ai={inspect_ai.__version__} hf_xet=ok")
print(f"[qwen4-lab] Qwen4 classes OK: {Qwen4MoeForCausalLM.__name__}, {Qwen4MoeForConditionalGeneration.__name__}")
PY

cd "${REPO_ROOT}/inspection/sae_sidecar"
uv run python - << 'PY'
import torch, transformers, transformer_lens, sae_lens, circuit_tracer
print(f"[sae-sidecar] torch={torch.__version__} cuda={torch.cuda.is_available()} transformers={transformers.__version__}")
print(f"[sae-sidecar] sae_lens={sae_lens.__version__} transformer_lens & circuit_tracer imports OK")
PY

echo "=== Phase 0 Bootstrap Complete! ==="
