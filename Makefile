.PHONY: help bootstrap download-all download-p1 download-gemma gpu-status gpu-inspect serve stop ui bench inspect-p2 inspect-view lab

SHELL := /bin/bash
UV := $(HOME)/.local/bin/uv
LLAMA_SWAP := /mnt/data2/llm-store/bin/llama-swap

help:
	@echo "Qwen4-35B-A3B Local Lab & Deep Inspection Workbench"
	@echo ""
	@echo "  make bootstrap     Zero-sudo setup: uv, Python 3.12, .venv, .venv-sae, llama.cpp b13559, llama-swap"
	@echo "  make download-all  Pre-fetch all pinned offline bundles (~202 GB) into /mnt/data2/llm-store"
	@echo "  make download-p1   Download only Phase 1 lean serving bundle (~45 GB)"
	@echo "  make download-gemma Download gated google/gemma-3-4b-it after accepting HF license"
	@echo "  make gpu-status    Show GPU VRAM, host RAM, swap pressure, and active serving processes"
	@echo "  make gpu-inspect   Stop llama-swap/llama-server and verify VRAM/RAM readiness for PyTorch inspection"
	@echo "  make serve         Start llama-swap on 127.0.0.1:8080 (OpenAI-compatible endpoint)"
	@echo "  make stop          Stop running llama-swap, llama-server, and Open WebUI processes"
	@echo "  make ui            Start Open WebUI on 127.0.0.1:3000 (zero-sudo via uvx)"
	@echo "  make bench         Run Phase 1 Qwen4 hardware & feature benchmarks -> reports/phase1_benchmarks.md"
	@echo "  make inspect-p2    Run Phase 2 behavioral suite (Exp 2.1 Engram KL, Exp 2.2 Inspect AI, Exp 2.3 MTP)"
	@echo "  make inspect-view  Open Inspect AI web viewer on /mnt/data2/llm-store/eval_logs/inspect_effort"
	@echo "  make lab           Launch JupyterLab with qwen4-lab & sae-sidecar kernels"

bootstrap:
	bash scripts/bootstrap_runtime.sh

download-all:
	$(UV) run python scripts/download_all.py --bundle all

download-p1:
	$(UV) run python scripts/download_all.py --bundle phase1

download-gemma:
	$(UV) run python scripts/download_all.py --bundle gemma

gpu-status:
	$(UV) run python scripts/gpu_guard.py --mode status

gpu-inspect:
	$(UV) run python scripts/gpu_guard.py --mode inspect --stop-serving

serve:
	$(UV) run python scripts/gpu_guard.py --mode serve
	$(LLAMA_SWAP) -config configs/llama-swap.yaml -listen 127.0.0.1:8080

stop:
	$(UV) run python scripts/gpu_guard.py --mode stop

ui:
	bash scripts/start_webui.sh

bench:
	$(UV) run python scripts/benchmark_qwen4.py

inspect-p2:
	$(UV) run python inspection/phase2_behavioral/engram_kl_ablation.py
	$(UV) run python inspection/phase2_behavioral/reasoning_effort_eval.py
	$(UV) run python inspection/phase2_behavioral/mtp_acceptance_profiler.py
	$(UV) run python inspection/phase2_behavioral/build_phase2_report.py

inspect-view:
	$(UV) run inspect view --log-dir /mnt/data2/llm-store/eval_logs/inspect_effort --host 127.0.0.1 --port 7575

lab:
	$(UV) run jupyter lab --ip=127.0.0.1 --port=8888 --no-browser
