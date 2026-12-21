# Phase 1 Hardware & Feature Benchmark Report — `Qwen/Qwen4-35B-A3B`

- **Timestamp:** 2026-12-21 05:41 UTC
- **Host:** `xiaodong-ThinkStation-P5` (RTX 5000 Ada 32 GiB · Xeon w7-2575X 22C/44T · 125 GiB DDR5)
- **Runtime:** `llama.cpp b13559` (Ubuntu CUDA 12.8) · `llama-swap v285`
- **Pinned GGUF Revision:** `unsloth/Qwen4-35B-A3B-GGUF@3260a77d6f04ad2a5b227b1915b6a1d148140fad`
- **Baseline Desktop VRAM:** `8951 MiB` used / `23276 MiB` (`24.4 GB`) free

## 1. MTP Speculative Decoding & RAM Engram Precision Matrix

| Configuration | Prefill (tok/s) | Decode (tok/s) | TTFT (s) | Draft Accepted | Peak VRAM (GB) | Model ΔVRAM (GB) | Server RSS (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| UD-IQ4_XS + Engram Q8_0 | MTP OFF | 325.0 | **98.3** | 0.21 | — | 29.98 | +20.59 | 1.5 |
| UD-IQ4_XS + Engram Q8_0 | Built-in MTP (n=3) | 361.9 | **173.4** | 0.19 | 224/285 | 30.71 | +21.33 | 1.7 |
| UD-IQ4_XS + Engram Q8_0 | mtp-Q8_0 (n=2) | 352.1 | **156.9** | 0.20 | 200/238 | 32.17 | +22.79 | 2.2 |
| UD-IQ4_XS + Engram Q8_0 | mtp-Q8_0 (n=3) | 304.4 | **167.4** | 0.23 | 226/279 | 32.18 | +22.80 | 2.2 |
| UD-IQ4_XS + Engram Q8_0 | mtp-Q8_0 (n=4) | 333.0 | **162.6** | 0.21 | 234/336 | 32.19 | +22.80 | 2.2 |
| UD-IQ4_XS + Engram BF16 (lossless) | mtp-Q8_0 (n=3) | 337.6 | **157.6** | 0.20 | 222/286 | 32.17 | +22.79 | 2.2 |

## 2. Context Scaling (Profile A, 64K Window) & FP16 vs. `q8_0` KV Cache

| KV Cache | Prompt Tokens | Prefill (tok/s) | Decode (tok/s) | TTFT (s) | Needle Exact Match | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| f16 (ctx=65536) | 4137 | 3443.6 | 103.7 | 1.21 | PASS | 32.03 |
| f16 (ctx=65536) | 16448 | 4788.0 | 154.9 | 3.51 | PASS | 32.03 |
| f16 (ctx=65536) | 32828 | 4770.0 | 148.3 | 7.05 | PASS | 32.03 |
| f16 (ctx=65536) | 58022 | 4626.4 | 146.8 | 12.87 | PASS | 32.03 |
| q8_0 (ctx=65536, exp) | 32841 | 4546.8 | 107.9 | 7.24 | PASS | 31.40 |

## 3. Adaptive Reasoning Effort (`off` / `low` / `high` / `xhigh`)

| `reasoning_effort` | Reasoning Chars | Answer Chars | Total Output Tokens | Decode (tok/s) | Wall Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `off` | 0 | 1850 | 646 | 157.7 | 4.45 |
| `low` | 629 | 2293 | 965 | 157.4 | 6.28 |
| `high` | 2625 | 550 | 1024 | 149.2 | 7.02 |
| `xhigh` | 2024 | 1185 | 1024 | 151.3 | 6.92 |

## 4. Coding Tool-Calling, Vision & Profile B Checks

- **Strict Coding Tool Call (`read_file`):** `PASS` — `read_file({'path': 'scripts/gpu_guard.py', 'start_line': 1, 'end_line': 50})`
- **MTP + `--mmproj` Combined:** COMBINED OK=True | text_decode=167.5 tok/s | draft_acc=111/142 | vision_reply='From left to right, there is a red square, a blue circle, and a green triangle.'
- **Standalone `--mmproj` (`qwen4-vision`):** STANDALONE OK=True | VRAM=31.18 GB | vision_reply='From left to right, there is a red square, a blue circle, and a green triangle.'
- **Profile B (`UD-Q4_K_XL` + lossless `engram-BF16`):** Skipped (desktop open; free VRAM < 29.5 GB — close heavy browser tabs to run Profile B).
