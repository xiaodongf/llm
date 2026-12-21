.PHONY: help bootstrap download-all download-p1 download-gemma gpu-status gpu-inspect serve stop ui dashboard dashboard-build bench inspect-p2 inspect-p3 inspect-sae inspect-view test-unit test-integration agent lab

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
	@echo "  make dashboard     Start unified Qwen4 Workbench Dashboard on http://127.0.0.1:8500"
	@echo "  make dashboard-build Build React/TS frontend bundle into dashboard/frontend/dist"
	@echo "  make bench         Run Phase 1 Qwen4 hardware & feature benchmarks -> reports/phase1_benchmarks.md"
	@echo "  make inspect-p2    Run Phase 2 behavioral suite (Exp 2.1 Engram KL, Exp 2.2 Inspect AI, Exp 2.3 MTP)"
	@echo "  make inspect-p3    Run Phase 3 white-box Qwen4 FP8 suite (Exp 3.1..3.5 + report)"
	@echo "  make inspect-sae   Run Phase 3.6 Layer-4 Gemma Scope 2 SAE & circuit-tracer sidecar (.venv-sae)"
	@echo "  make inspect-view  Open Inspect AI web viewer on /mnt/data2/llm-store/eval_logs/inspect_effort"
	@echo "  make test-unit     Run fast offline unit tests for integration/qwen4_client and agent tools"
	@echo "  make test-integration Run live Phase 4 integration & tool-call stress suite -> reports/phase4_integration.md"
	@echo "  make agent TASK='...' Run local Qwen4 coding agent CLI against this repo (read-only by default)"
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

dashboard-build:
	cd dashboard/frontend && npm install --no-audit --no-fund && npm run build

dashboard:
	@test -f dashboard/frontend/dist/index.html || $(MAKE) dashboard-build
	$(UV) run uvicorn dashboard.server:app --host 127.0.0.1 --port 8500

bench:
	$(UV) run python scripts/benchmark_qwen4.py

inspect-p2:
	$(UV) run python inspection/phase2_behavioral/engram_kl_ablation.py
	$(UV) run python inspection/phase2_behavioral/reasoning_effort_eval.py
	$(UV) run python inspection/phase2_behavioral/mtp_acceptance_profiler.py
	$(UV) run python inspection/phase2_behavioral/build_phase2_report.py

inspect-p3:
	$(UV) run python inspection/phase3_whitebox/run_phase3_all.py
	(cd inspection/sae_sidecar && $(UV) run python gemma_sae_explorer.py --offline-verify)
	$(UV) run python inspection/phase3_whitebox/build_phase3_report.py

inspect-sae:
	$(UV) run python scripts/gpu_guard.py --mode inspect-sae --stop-serving
	(cd inspection/sae_sidecar && $(UV) run python gemma_sae_explorer.py && $(UV) run python circuit_tracer_lab.py)
	$(UV) run python inspection/phase3_whitebox/build_phase3_report.py

inspect-view:
	$(UV) run inspect view --log-dir /mnt/data2/llm-store/eval_logs/inspect_effort --host 127.0.0.1 --port 7575

test-unit:
	$(UV) run pytest -q tests/

test-integration:
	$(UV) run python integration/examples/tool_call_stress_test.py --auto-serve

agent:
	$(UV) run python integration/examples/coding_agent_cli.py --workspace . --task "$(TASK)"

lab:
	$(UV) run jupyter lab --ip=127.0.0.1 --port=8888 --no-browser
