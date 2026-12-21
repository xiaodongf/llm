# Phase 4 Local Coding Assistant Integration & Verification Report — `Qwen/Qwen4-35B-A3B`

- **Timestamp:** 2026-12-21 18:23 UTC
- **Gateway Endpoint:** `http://127.0.0.1:8080/v1` (`llama-swap v285` + `llama.cpp b13559` native CUDA 12.8)
- **SDK Package:** [`integration/qwen4_client/`](../integration/qwen4_client/__init__.py) · Official Qwen4 presets (`configs/sampling.yaml`), `preserve_thinking` multi-turn support, GBNF Pydantic structured outputs, streaming TTFT, and native vision.
- **Examples:** [`coding_agent_cli.py`](../integration/examples/coding_agent_cli.py) · [`repo_qa_refactor.py`](../integration/examples/repo_qa_refactor.py) · [`tool_call_stress_test.py`](../integration/examples/tool_call_stress_test.py)

---

## 1. Overall Verification Summary

| Suite | Check | Status | Key Metric |
| :--- | :--- | :---: | :--- |
| **Suite A** | 10-Case Coding Tool-Call Stress Test | **PASS** (10/10) | JSON Parse: **100.0%** · Schema Adherence: **100.0%** · Mean Decode: `148.08 tok/s` |
| **Suite B1** | Live Coding Agent — Real Repo Audit | **PASS** | `6` tool calls · `2` preserved-thinking turns · `6.238s` (`150.59 tok/s`) |
| **Suite B2** | Live Coding Agent — Sandbox Bugfix + `pytest` | **PASS** | `6` tool calls (`edit_file` + `run_pytest`) · Independent `pytest` exit 0: **`True`** · `3.703s` |
| **Suite C1** | Multi-File Repo Q&A (`repo_qa_refactor.py`) | **PASS** | Packed `3` files (~`3246` tok) · `10.868s` (`136.41 tok/s`) |
| **Suite C2** | Strict Pydantic `RefactorPlan` + Diff Apply | **PASS** | `1` edit(s) · Compiles: `True` · Behavior Verified: `True` · `3.956s` |
| **Suite D1** | Streaming Chat + Reasoning Deltas | **PASS** | TTFT: **`0.165s`** · Decode: **`128.78 tok/s`** (`7` think + `43` content chunks) |
| **Suite D2** | Hot-Swapped Multimodal Vision (`qwen4-vision`) | **PASS** | Latency (incl. swap): `6.618s` · Decode: **`114.94 tok/s`** |

---

## 2. Suite A — Tool-Calling Schema Adherence Breakdown

| Case | Expected Tool Behavior | Calls Emitted | Result | Latency (s) | Decode (tok/s) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `A01_read_range` | `read_file` | `['read_file']` | **PASS** | 6.13 | 141.69 |
| `A02_grep_scoped` | `grep_search` | `['grep_search']` | **PASS** | 0.66 | 148.58 |
| `A03_edit_exact` | `edit_file` | `['edit_file']` | **PASS** | 0.60 | 151.59 |
| `A04_run_tests_typed` | `run_tests` | `['run_tests']` | **PASS** | 0.66 | 143.15 |
| `A05_git_diff_enum` | `git_diff` | `['git_diff']` | **PASS** | 0.46 | 154.42 |
| `A06_parallel_reads` | `read_file (x2)` | `['read_file', 'read_file']` | **PASS** | 0.88 | 157.76 |
| `A07_no_tool_conceptual` | `NONE` | `[]` | **PASS** | 0.47 | 140.8 |
| `A08_no_tool_math` | `NONE` | `[]` | **PASS** | 0.16 | 150.86 |
| `A09_multiturn_preserve` | `read_file -> synth` | `['read_file']` | **PASS** | 1.82 | 146.57 |
| `A10_error_retry_recovery` | `retry->sampling.yaml` | `['read_file']` | **PASS** | 1.79 | 135.08 |

---

## 3. Suite B — Live Coding Agent Execution Traces

### B1. Real-Repository Audit (`workspace = /home/xiaodong/workspace/llm`, read-only)
- **Tools Invoked:** `['grep_search', 'grep_search', 'read_file', 'grep_search', 'grep_search', 'grep_search']`
- **Preserved-Thinking Turns:** `2`
- **Answer Excerpt:** Both answers found:  **1. `make serve` port: 8080 (bound to 127.0.0.1)** - `Makefile:49` — the `serve` target runs: `$(LLAMA_SWAP) -config configs/llama-swap.yaml -listen 127.0.0.1:8080` - Also documented at `Makefile:16` ("Start llama-swap on 127.0.0.1:8080") and corroborated by `configs/llama-swap.yaml:2` and `.env:12` (`QWEN4_API_BASE=http://127.0.0.1:8080/v1`).  **2. Minimum VRAM threshold for

### B2. Isolated Sandbox Bugfix (`allow_write=True`, `allow_exec=True`)
- **Tools Invoked:** `['run_pytest', 'list_files', 'read_file', 'read_file', 'edit_file', 'run_pytest']`
- **Independent `pytest` Verification:** `PASS (exit 0)`
- **Answer Excerpt:** Done. All 3 tests pass.  **Bug:** In `metrics.py:12`, the drawdown was computed as `(peak - val) / val` — dividing by the trough value instead of the peak. For `[100.0, 120.0, 60.0, 90.0]`, this gave `(120 - 60) / 60 = 1.0` instead of the correct `(120 - 60) / 120 = 0.5`.  **Fix:** Changed the denominator from `val` to `peak`: ```python dd = (peak - val) / peak if peak > 0 else 0.0 ```  **Verifica

---

## 4. Suite C & D — Structured Refactoring & Vision Verification

- **C2 Pydantic Refactor Summary:** Hash the prompt with SHA-256 (first 16 hex chars) in make_cache_key and add the required hashlib import.
- **D2 `qwen4-vision` OCR/Telemetry Extraction:** Based on the information provided in the image, here are the details for the requested fields:  -   **GPU**: The value listed for the GPU is `RTX 5000 Ada`. -   **MTP SPEED**: The MTP SPEED is indicated as `173.4 tok/s`. -   **STATUS**: The current status of the system is `HEALTHY`.
