# Local Open-Source LLM Coding Lab & Deep Inspection Workbench

Focused on **`Qwen/Qwen4-35B-A3B`** (released Dec 3, 2026 · Apache 2.0 · Hybrid Gated DeltaNet + Qwen Sparse Attention + 256-expert MoE + Layer-1 N-gram Engram + 4-Stream Hyper-Connections + 2B MTP + Native Vision) paired with a **`google/gemma-3-4b-it` + `Gemma Scope 2`** Layer-4 SAE / Anthropic `circuit-tracer` sidecar.

## Hardware Target (`xiaodong-ThinkStation-P5`)
- **GPU:** NVIDIA RTX 5000 Ada Generation (`32 GiB` GDDR6, `576 GB/s`, Driver `580.196` / CUDA 13.0 max)
- **CPU / RAM:** Intel Xeon w7-2575X (`22C/44T`), `125 GiB` Quad-Channel DDR5
- **Model Vault:** `/mnt/data2/llm-store` (`1.8 TB` NVMe — strictly isolated from `~/.cache/huggingface/hub`)

## Quickstart (Strictly Zero-`sudo`)
```bash
# 1. Bootstrap uv, Python 3.12, isolated envs (.venv + .venv-sae), llama.cpp b13559 (CUDA 12.8), llama-swap v285
make bootstrap

# 2. Pre-fetch pinned offline bundles (~202 GB) into /mnt/data2/llm-store
make download-all

# 3. Start local OpenAI-compatible serving gateway (127.0.0.1:8080: qwen4-daily, qwen4-vision, qwen4-max)
make serve

# 4. (Optional, in another terminal) Start Open WebUI visual playground (127.0.0.1:3000)
make ui

# 5. Run coding agent CLI against any local workspace (read-only by default; add --allow-write --allow-exec to edit/test)
make agent TASK="Explain how gpu_guard.py protects VRAM and host swap."

# 6. Run offline unit tests & live Phase 4 end-to-end integration tests
make test-unit
make test-integration

# 7. Switch cleanly from serving to PyTorch white-box inspection
make gpu-inspect
make inspect-p3
make inspect-sae
```

## Reusable Local Python SDK (`integration/qwen4_client/`)
```python
from integration.qwen4_client import Qwen4Client

client = Qwen4Client()  # connects to http://127.0.0.1:8080/v1 (qwen4-daily)
resp = client.chat(
    [{"role": "user", "content": "Refactor this SQL query to avoid a full table scan."}],
    preset="deterministic_coding",
    reasoning_effort="high",
)
print(resp.content)
print(resp.telemetry)  # tokens, latency_s, prompt_tok_per_s, decode_tok_per_s
```

## Project Reports & Interactive Artifacts
- **Phase 1 — Hardware & Serving Benchmarks:** [`reports/phase1_benchmarks.md`](reports/phase1_benchmarks.md) (`173.4 tok/s` built-in MTP, `4,626 tok/s` 58K prefill, FP16 KV + Vision + Open WebUI)
- **Phase 2 — Behavioral, Engram KL & MTP Profiling:** [`reports/phase2_behavioral.md`](reports/phase2_behavioral.md) · [`notebooks/phase2_behavioral_inspection.ipynb`](notebooks/phase2_behavioral_inspection.ipynb)
- **Phase 3 — White-Box Qwen4 FP8 Dissection + Layer-4 Gemma Scope 2 / `circuit-tracer`:** [`reports/phase3_whitebox.md`](reports/phase3_whitebox.md) · [`notebooks/phase3_whitebox_inspection.ipynb`](notebooks/phase3_whitebox_inspection.ipynb)
- **Phase 4 — Local Coding Assistant SDK & Integration Verification:** [`reports/phase4_integration.md`](reports/phase4_integration.md)

## Isolated Python 3.12 Environments
- **`.venv` (`qwen4-lab` kernel):** `transformers >= 5.27.1`, `torch` (cu128), `accelerate`, `nnsight`, `inspect-ai`, `openai`, `pydantic`, `plotly`, `jupyterlab`, `pytest`, `ruff`.
- **`inspection/sae_sidecar/.venv` (`sae-sidecar` kernel):** `transformers < 5.24`, `transformer-lens < 4`, `sae-lens`, `circuit-tracer` (isolated so `transformer-lens` constraints never clash with Qwen4's `transformers 5.27+`).
- **Open WebUI:** Executed cleanly via `uvx --python 3.12 open-webui serve` with state under `/mnt/data2/llm-store/open-webui`.
