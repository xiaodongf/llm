#!/usr/bin/env bash
# Zero-sudo Open WebUI launcher bound to localhost:3000 -> llama-swap (127.0.0.1:8080/v1).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "${REPO_ROOT}/.env" ]; then
  set -a
  source "${REPO_ROOT}/.env"
  set +a
fi

export PATH="${HOME}/.local/bin:${PATH}"
export DATA_DIR="${OPEN_WEBUI_DATA_DIR:-/mnt/data2/llm-store/open-webui}"
export UV_CACHE_DIR="${MODEL_VAULT:-/mnt/data2/llm-store}/tmp/uv-cache"
export OPENAI_API_BASE_URL="${QWEN4_API_BASE:-http://127.0.0.1:8080/v1}"
export OPENAI_API_KEY="${QWEN4_API_KEY:-local-qwen4}"
export ENABLE_OLLAMA_API="false"
export WEBUI_AUTH="false"

HOST="${OPEN_WEBUI_HOST:-127.0.0.1}"
PORT="${OPEN_WEBUI_PORT:-3000}"

mkdir -p "${DATA_DIR}"
cd "${DATA_DIR}"
echo "Starting Open WebUI on http://${HOST}:${PORT} (backend: ${OPENAI_API_BASE_URL}, data: ${DATA_DIR})"
exec uvx --python 3.12 open-webui serve --host "${HOST}" --port "${PORT}"
