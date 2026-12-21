# Phase 3 Deep White-Box Mechanistic Inspection Report — `Qwen/Qwen4-35B-A3B`

- **Timestamp:** 2026-12-21 17:34 UTC
- **Checkpoint:** `Qwen/Qwen4-35B-A3B-FP8@96ea0a8503cae69ab63ba4710bce595e50d2998e` via custom native-FP8 loader (`inspection/common/qwen4_loader.py`)
- **Precision Guarantee:** Every non-expert core module (`5.65 GB`: `embed_tokens`, `lm_head`, all 40 Hyper-Connections & `hyper_connection_mixer`, all 30 DeltaNet projections, all 10 QSA + sparse indexers, all 40 routers & shared experts, and `layers.1.ple.{conv1d, key_proj, value_proj}`) runs in **exact unquantized BF16**; only routed experts and `ple_embedding` use native block-128 FP8 (`~17 GB` VRAM + `~41 GiB` RAM, zero swap pressure).
- **Interactive Charts:** [phase3_structural_anatomy.html](phase3_structural_anatomy.html) · [phase3_moe_router_atlas.html](phase3_moe_router_atlas.html) · [phase3_engram_causal.html](phase3_engram_causal.html) · [phase3_hybrid_probe.html](phase3_hybrid_probe.html) · [phase3_logit_lens_steering.html](phase3_logit_lens_steering.html) · [phase3_sae_circuits.html](phase3_sae_circuits.html)
- **Companion Notebook:** [notebooks/phase3_whitebox_inspection.ipynb](../notebooks/phase3_whitebox_inspection.ipynb)

---

## 1. Experiment 3.1 — Streaming Structural Weight Anatomy

- **Attention Effective Rank (normalized `erank / min_dim`):** Gated DeltaNet `out_proj` mean = **`0.671`** · QSA `o_proj` mean = **`0.637`** · QSA Sparse Indexer `index_qk_proj` mean = **`0.420`**.
- **10,240 Routed Experts (`down_proj`, block-dequantized):** Mean Frobenius norm = **`27.73`** (min layer `26.42`, max layer `30.28`), mean intra-layer max/min expert norm ratio = **`1.23x`**.
- **Layer-1 PLE (`layers.1.ple`):** `key_proj` norm rank = `0.501`, `value_proj` norm rank = `0.457`, sampled 20K FP8 Engram rows RMS = `0.2466` (global `weight_scale = 0.00513`).

---

## 2. Experiment 3.2 — 40×256 MoE Expert Routing Atlas

- **Routing Entropy & Specialization (8 domains, `1458` tokens):** Mean normalized token routing entropy = **`0.971`** · Mean expert domain exclusivity = **`0.554`** (uniform baseline = `0.125`).
- **Shared-Expert Sigmoid Gate `σ(g)`:** Ranges from **`0.094`** to **`0.440`** across layers `0..39`.

### Top Domain-Specialist Experts Across 40 Layers

| Domain | Top Specialist (`L.E`) | Activation Prob in Domain | Exclusivity Share | Global Mean Prob |
| :--- | :---: | :---: | :---: | :---: |
| `python_code` | `L33.E168` | 0.983 | **64.3%** | 0.191 |
| `cpp_systems` | `L28.E064` | 0.979 | **98.5%** | 0.124 |
| `sql_queries` | `L02.E092` | 0.964 | **99.0%** | 0.122 |
| `tool_call_json` | `L02.E216` | 0.730 | **94.3%** | 0.097 |
| `math_proofs` | `L19.E092` | 0.906 | **98.2%** | 0.115 |
| `english_prose` | `L12.E190` | 0.889 | **66.6%** | 0.167 |
| `chinese_text` | `L05.E029` | 0.815 | **95.6%** | 0.107 |
| `thinking_cot` | `L20.E021` | 0.702 | **95.7%** | 0.092 |

---

## 3. Experiment 3.3 — Layer-1 (`layers.1.ple`) Engram Causal & Mean-Ablation

- **Per-Token Engram Injection Norm:** Content/entity/identifier tokens = **`1.14`** vs. syntax/stopwords = **`0.82`**.
- **4-Stream Injection Norms (factual entities):** `[0.25, 0.85, 0.34, 0.64]` (mean PLE-to-residual norm ratio = `0.319`).

### Full-Vocab KL Divergence: In-Distribution Mean-Ablation vs. Extreme Zero-Ablation

| Domain | Mean-Ablate All (KL / Top-1) | Zero-Ablate All (KL / Top-1) | Mean-Ablate Content-Only KL | Mean-Ablate Syntax-Only KL |
| :--- | :---: | :---: | :---: | :---: |
| `factual_entities` | **1.096** (65.6%) | 3.175 (34.1%) | 1.080 | 0.071 |
| `python_code` | **0.207** (90.5%) | 1.899 (61.3%) | 0.062 | 0.081 |
| `math_reasoning` | **0.250** (85.4%) | 2.035 (41.2%) | 0.169 | 0.060 |

### Targeted Next-Token Probability Shift (12 Factual / Code / Math Probes)

| Category | Intact PLE Mean $P(\text{target})$ | In-Dist Mean-Ablate $P$ | Zero-Ablate $P$ | Mean-Ablate Drop |
| :--- | :---: | :---: | :---: | :---: |
| `factual` | 0.624 | **0.569** | 0.451 | +0.055 |
| `code` | 0.727 | **0.665** | 0.465 | +0.063 |
| `math` | 0.476 | **0.394** | 0.188 | +0.082 |

---

## 4. Experiment 3.4 — Dynamic Hyper-Connections, QSA Sparse Indexer & DeltaNet Probe

### 4A. 4-Stream Hyper-Connection Pairwise Linear CKA Across Depth

| Layer | Mean Off-Diag 4-Stream CKA | Min Pairwise CKA | Mean Stream L2 Norms `[S0, S1, S2, S3]` |
| :---: | :---: | :---: | :--- |
| `L00` | **0.817** | 0.625 | `[0.3, 0.3, 0.3, 3.7]` |
| `L01` | **0.643** | 0.426 | `[0.5, 0.6, 0.4, 3.8]` |
| `L05` | **0.551** | 0.337 | `[2.8, 0.6, 0.6, 4.4]` |
| `L11` | **0.492** | 0.184 | `[3.3, 3.4, 1.4, 4.4]` |
| `L19` | **0.526** | 0.261 | `[5.8, 14.3, 4.6, 11.3]` |
| `L27` | **0.586** | 0.377 | `[11.9, 69.0, 21.9, 11.4]` |
| `L35` | **0.646** | 0.412 | `[34.8, 146.6, 49.5, 12.2]` |
| `L39` | **0.589** | 0.326 | `[57.7, 158.8, 136.0, 67.3]` |

### 4B. QSA 2048-Budget Sparse Indexer on 3505-Token Code Needle Prompt (Needle Span `1156..1194`)

- **Next Token Predicted After `Answer: `:** `1`

| QSA Layer | Selected / Total | Needle Retention | Sink (0..31) | Recent 256 | Middle Filler |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `L03` | 2049/3505 | **100.0%** | 100.0% | 84.8% | 55.4% |
| `L07` | 2049/3505 | **100.0%** | 100.0% | 62.9% | 57.2% |
| `L11` | 2049/3505 | **100.0%** | 100.0% | 25.4% | 60.2% |
| `L15` | 2049/3505 | **100.0%** | 100.0% | 16.0% | 61.0% |
| `L19` | 2049/3505 | **100.0%** | 100.0% | 28.5% | 59.9% |
| `L23` | 2049/3505 | **100.0%** | 100.0% | 27.0% | 60.1% |
| `L27` | 2049/3505 | **100.0%** | 100.0% | 59.8% | 57.4% |
| `L31` | 2049/3505 | **100.0%** | 100.0% | 53.5% | 57.9% |
| `L35` | 2049/3505 | **100.0%** | 100.0% | 30.1% | 59.8% |
| `L39` | 2049/3505 | **100.0%** | 100.0% | 55.1% | 57.8% |

### 4C. Gated DeltaNet (30 Linear Layers) Retention & Write-Gate Summary

- **State Retention $\alpha = \exp(g)$ Across 32 Value Heads:** Mean = **`0.826`**, P10 (fast local heads) = `0.503`, P90 (long-memory heads) = `0.995`.
- **Write Gate $\beta = \sigma(b)$:** Mean = **`0.541`**.

---

## 5. Experiment 3.5 — Exact 4-Stream Logit Lens & Live CAA Activation Steering

### 5A. Exact Logit Lens (`lm_head(hyper_connection_mixer(h_l))`)

| Case | Target Token | Crystallizes At | Final L39 $P(\text{target})$ | Final Top-1 | L39 Exactness Diff |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `factual_astana` | `' Ast'` | **L31** | 0.434 | `' Ast'` | `0.03125` |
| `code_sql_having` | `' H'` | **L36** | 0.320 | `' H'` | `0.03125` |
| `math_direct_off` | `' '` | **L37** | 0.213 | `'\n'` | `0.01562` |
| `math_after_think` | `'3'` | **L27** | 0.997 | `'3'` | `0.03125` |

### 5B. Live CAA Coding-Style Steering at Layer 20 (`+α` = Concise Code-Only, `-α` = Verbose Tutorial)

- Contrastive projection separation at L20: concise mean = `7.2` vs. verbose mean = `-6.8` (`||Δμ|| = 13.97`).

| Steering `α` | Prompt | Gen Tokens | Prose Chars | Code Chars | Valid `def` |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `-5.0` (verbose (-)) | Write a Python function `is_prime(n: int) -> boo... | 160 | **53** | 466 | YES |
| `+0.0` (baseline (0)) | Write a Python function `is_prime(n: int) -> boo... | 160 | **53** | 498 | YES |
| `+5.0` (concise (+)) | Write a Python function `is_prime(n: int) -> boo... | 160 | **77** | 415 | YES |
| `-5.0` (verbose (-)) | Write a Python function `two_sum(nums: list[int]... | 160 | **259** | 394 | YES |
| `+0.0` (baseline (0)) | Write a Python function `two_sum(nums: list[int]... | 160 | **433** | 174 | YES |
| `+5.0` (concise (+)) | Write a Python function `two_sum(nums: list[int]... | 160 | **14** | 557 | YES |

---

## 6. Experiment 3.6 — Layer-4 Gemma Scope 2 SAE & `circuit-tracer` Attribution Sidecar (`.venv-sae`)

- **Sidecar Status:** `COMPLETED_LIVE` — `4` `resid_post` 16k JumpReLU SAEs + `34` all-layer 16k affine transcoders.
- **Base Model (`google/gemma-3-4b-it`):** `VERIFIED_LIVE (Gemma-3-4B-IT@093f9f38 + 4 SAEs + L17 patch KL=0.451 nats)`.

### 6A. Gemma Scope 2 `resid_post` 16k JumpReLU SAE Fidelity Across Depth

- **Layer-17 Live SAE Reconstruction Causal Patch:** Mean full-vocab KL = **`0.451 nats`** · Next-token Top-1 agreement = **`82.5%`**.

| Layer | Mean Non-BOS `L0` | Explained Variance ($R^2$) | Cosine Fidelity | Top Domain-Selective Feature (`python` / `sql` / `json` / `factual`) |
| :---: | :---: | :---: | :---: | :--- |
| `L09` | **66.4** | **91.0%** | 0.9970 | `F7044` ('def', 94%) · `F3131` ('SELECT', 100%) · `F364` (' "', 100%) · `F211` ('1', 100%) |
| `L17` | **63.6** | **88.1%** | 0.9970 | `F398` ('            ', 85%) · `F7184` (' ROW', 100%) · `F458` ('":', 95%) · `F102` (' Os', 89%) |
| `L22` | **63.8** | **75.5%** | 0.9946 | `F1774` ('def', 98%) · `F3284` ('\n', 100%) · `F4021` ('/', 100%) · `F13027` (' the', 100%) |
| `L29` | **74.0** | **55.2%** | 0.9802 | `F913` ('(', 91%) · `F305` ('  ', 99%) · `F2060` (' true', 95%) · `F447` ('9', 99%) |

### 6B. Anthropic `circuit-tracer` Attribution Graphs & Live Causal Feature-Clamping Validation

| Prompt | Target | Active / Pruned (80% Inf) | Base $P$ | Ctrl Low-15 $P$ | Ablate Top-5 $P$ | Ablate Top-15 $P$ (ΔLogit) | Amplify Top-5 $P$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sql_having` | `'HAV'` | 14849 / **298** | 1.000 | 1.000 | **0.998** | **0.998** (`-5.50`) | **1.000** |
| `capital_astana` | `' Astana'` | 5717 / **205** | 0.580 | 0.502 | **0.017** | **0.003** (`-6.81`) | **0.615** |
| `python_except` | `'except'` | 15043 / **264** | 0.986 | 0.997 | **0.988** | **0.027** (`-5.00`) | **0.986** |
