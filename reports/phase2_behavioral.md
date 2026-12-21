# Phase 2 Behavioral, Engram Ablation & MTP Inspection Report — `Qwen/Qwen4-35B-A3B`

- **Timestamp:** 2026-12-21 06:49 UTC
- **Runtime:** `llama.cpp b13559` (native Ubuntu 22.04 CUDA 12.8 `sm_89`) · `inspect-ai`
- **Pinned GGUF Revision:** `unsloth/Qwen4-35B-A3B-GGUF@3260a77d6f04ad2a5b227b1915b6a1d148140fad` (fixed core: `UD-IQ4_XS`)
- **Interactive Charts:** [phase2_engram_kl.html](phase2_engram_kl.html) · [phase2_effort_pareto.html](phase2_effort_pareto.html) · [phase2_mtp_entropy.html](phase2_mtp_entropy.html)
- **Companion Notebook:** [notebooks/phase2_behavioral_inspection.ipynb](../notebooks/phase2_behavioral_inspection.ipynb)

---

## 1. Experiment 2.1 — Exact Full-Vocab Engram Precision & Ablation Study

Core 35B MoE weights are held strictly constant (`UD-IQ4_XS`) while swapping only the 20.5B Layer-1 (`layers.1.ple`) n-gram Engram table via `llama-perplexity --ple --kl-divergence-base / --kl-divergence` against lossless **`engram-BF16`** (`0.0000` RMSE).

> **Methodological Note on `engram-ZERO`:** Zeroing the entire n-gram embedding table is an extreme lower-bound stress test that drives activations out-of-distribution (OOD). Clean in-distribution **mean-ablation** in PyTorch follows in Phase 3 (`inspection/phase3_whitebox/ple_engram_causal.py`).

### 1A. Full-Vocabulary Perplexity & KL Divergence by Domain

| Domain | Engram Table | PPL | ΔPPL vs. BF16 | Mean KLD (nats) | Max KLD | Same Top-p (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `python_cpp_code` | `engram-BF16` *(ref)* | 1.315 | 0.000 | 0.0000 | 0.000 | 100.0% |
| `python_cpp_code` | `engram-Q8_0` | 1.311 | -0.004 | 0.00323 | 0.148 | 99.02% |
| `python_cpp_code` | `engram-IQ4_NL` | 1.312 | -0.004 | 0.00420 | 0.312 | 98.92% |
| `python_cpp_code` | `engram-ZERO` | 5.203 | +3.887 | 1.38340 | 14.686 | 67.35% |
| `factual_entities` | `engram-BF16` *(ref)* | 2.269 | 0.000 | 0.0000 | 0.000 | 100.0% |
| `factual_entities` | `engram-Q8_0` | 2.270 | +0.001 | 0.01425 | 0.494 | 96.08% |
| `factual_entities` | `engram-IQ4_NL` | 2.263 | -0.006 | 0.01662 | 0.520 | 97.06% |
| `factual_entities` | `engram-ZERO` | 23.056 | +20.787 | 2.42302 | 21.711 | 48.92% |
| `math_reasoning` | `engram-BF16` *(ref)* | 1.698 | 0.000 | 0.0000 | 0.000 | 100.0% |
| `math_reasoning` | `engram-Q8_0` | 1.693 | -0.005 | 0.00737 | 0.692 | 97.55% |
| `math_reasoning` | `engram-IQ4_NL` | 1.686 | -0.012 | 0.00938 | 0.938 | 96.96% |
| `math_reasoning` | `engram-ZERO` | 6.250 | +4.551 | 1.33664 | 12.956 | 62.65% |
| `natural_prose` | `engram-BF16` *(ref)* | 10.262 | 0.000 | 0.0000 | 0.000 | 100.0% |
| `natural_prose` | `engram-Q8_0` | 10.373 | +0.111 | 0.01951 | 0.740 | 92.55% |
| `natural_prose` | `engram-IQ4_NL` | 10.160 | -0.102 | 0.02544 | 0.824 | 90.39% |
| `natural_prose` | `engram-ZERO` | 130.310 | +120.048 | 2.86478 | 15.597 | 32.16% |

### 1B. Downstream 20-Item QA Probe (Factual, Code, Math, Idioms)

| Engram Table | Overall | Factual (8) | Code (6) | Math (4) | Idioms (2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `engram-BF16` | **20/20 (100%)** | 8/8 | 6/6 | 4/4 | 2/2 |
| `engram-Q8_0` | **20/20 (100%)** | 8/8 | 6/6 | 4/4 | 2/2 |
| `engram-IQ4_NL` | **20/20 (100%)** | 8/8 | 6/6 | 4/4 | 2/2 |
| `engram-ZERO` | **15/20 (75%)** | 5/8 | 4/6 | 4/4 | 2/2 |

---

## 2. Experiment 2.2 — `Inspect AI` Coding & Reasoning-Effort Pareto Frontier

16 coding-assistant tasks (4 algorithmic codegen + 4 subtle bug-fix/refactor executed in isolated Python subprocesses + 4 strict coding tool-call JSON schemas + 4 ~22K-token multi-file repo retrieval questions). Native `.eval` logs saved in `/mnt/data2/llm-store/eval_logs/inspect_effort` (`make inspect-view`).

| `reasoning_effort` | Overall Accuracy | Codegen (4) | Bugfix (4) | Tool JSON (4) | 22K Repo (4) | Mean Out Tokens | Wall Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `off` | **15/16 (93.8%)** | 75% | 100% | 100% | 100% | 169 | 59.9 |
| `low` | **15/16 (93.8%)** | 75% | 100% | 100% | 100% | 344 | 84.6 |
| `high` | **15/16 (93.8%)** | 100% | 75% | 100% | 100% | 899 | 160.9 |
| `xhigh` | **16/16 (100.0%)** | 100% | 100% | 100% | 100% | 1062 | 184.7 |

---

## 3. Experiment 2.3 — Built-in MTP (`n=3`) Draft Acceptance & Token-Entropy Profile

- **Entropy vs. MTP Acceptance Correlation (n=15):** Pearson $r = -0.935$ ($p = 3.29e-07$), Spearman $\rho = -0.943$ ($p = 1.42e-07$).
- **MTP Acceptance vs. Decode Speed Correlation:** Pearson $r = 0.962$.

| Regime | Effort | Mean Acceptance (%) | Mean Accepted Tokens / Step | Mean Decode (tok/s) | Mean Entropy (bits/tok) | Mean Top-1 Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `boilerplate_code` | `off` | **80.6%** | 3.42 | 115.6 | 0.172 | 0.955 |
| `strict_json_tools` | `off` | **86.2%** | 3.59 | 125.7 | 0.089 | 0.977 |
| `algorithmic_code` | `off` | **67.6%** | 3.03 | 105.8 | 0.411 | 0.897 |
| `math_cot_thinking` | `high` | **76.4%** | 3.29 | 117.6 | 0.366 | 0.907 |
| `creative_prose` | `off` | **29.6%** | 1.89 | 72.2 | 0.896 | 0.788 |
