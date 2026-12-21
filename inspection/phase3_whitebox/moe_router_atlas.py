#!/usr/bin/env python3
"""Experiment 3.2: 40x256 MoE Expert Routing Atlas & Shared-Expert Gate Analysis.

Captures all 40 layers x 256 routed experts via transformers' native `output_router_logits=True`
plus shared-expert sigmoid gate activations across 8 distinct domains:
  python_code, cpp_systems, sql_queries, tool_call_json, math_proofs, english_prose,
  chinese_text, thinking_cot (explicit <think> reasoning trace vs answer span).

Computes:
  - Per-layer normalized routing entropy H(layer) / log2(256)
  - Active expert utilization (fraction of 256 experts used per domain)
  - Domain specialization lift & top specialist experts per domain across all 40 layers
  - Shared-expert gate activation curve across depth 0..39
  - Domain-to-domain routing cosine similarity matrix across layers.
"""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn.functional as F
from plotly.subplots import make_subplots
from rich.console import Console

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
from inspection.common.hooks import temporary_hooks  # noqa: E402
from inspection.common.qwen4_loader import load_qwen4_fp8_for_inspection  # noqa: E402

console = Console()
VAULT = Path(os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store"))
EVAL_DIR = VAULT / "eval_logs"

DOMAIN_PROMPTS: dict[str, list[str]] = {
    "python_code": [
        "from dataclasses import dataclass\nfrom typing import Optional\n\n@dataclass\nclass LRUCache:\n    capacity: int\n    def get(self, key: str) -> Optional[int]:\n        if key not in self._store:\n            return None\n        self._touch(key)\n        return self._store[key]\n",
        "async def fetch_batch(client: httpx.AsyncClient, urls: list[str], concurrency: int = 8) -> list[bytes]:\n    sem = asyncio.Semaphore(concurrency)\n    async def _one(u: str) -> bytes:\n        async with sem:\n            resp = await client.get(u, timeout=10.0)\n            resp.raise_for_status()\n            return resp.content\n    return await asyncio.gather(*(_one(u) for u in urls))\n",
    ],
    "cpp_systems": [
        "#include <atomic>\n#include <array>\n#include <cstddef>\ntemplate <typename T, std::size_t N>\nclass RingBuffer {\n    alignas(64) std::atomic<std::size_t> head_{0};\n    alignas(64) std::atomic<std::size_t> tail_{0};\npublic:\n    bool try_push(const T& val) noexcept {\n        auto h = head_.load(std::memory_order_relaxed);\n        auto next = (h + 1) & (N - 1);\n        if (next == tail_.load(std::memory_order_acquire)) return false;\n        buf_[h] = val;\n        head_.store(next, std::memory_order_release);\n        return true;\n    }\n};\n",
        "static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }\nvoid simd_dot_f32(const float* __restrict a, const float* __restrict b, size_t n, float* out) {\n    float acc = 0.0f;\n    for (size_t i = 0; i < n; ++i) acc += a[i] * b[i];\n    *out = acc;\n}\n",
    ],
    "sql_queries": [
        "WITH cohort AS (\n    SELECT user_id, DATE_TRUNC('week', created_at) AS cohort_week\n    FROM users WHERE active = TRUE\n)\nSELECT c.cohort_week, COUNT(DISTINCT e.user_id) AS retained_users,\n       SUM(e.revenue_cents) / 100.0 AS total_usd\nFROM cohort c\nLEFT JOIN billing_events e ON c.user_id = e.user_id AND e.status = 'settled'\nGROUP BY 1 ORDER BY 1 DESC LIMIT 50;\n",
        "SELECT department_id, employee_name, salary,\n       DENSE_RANK() OVER (PARTITION BY department_id ORDER BY salary DESC) AS salary_rank\nFROM hr.employees WHERE terminated_at IS NULL HAVING salary > 95000;\n",
    ],
    "tool_call_json": [
        '{"tool_calls": [{"id": "call_01", "type": "function", "function": {"name": "edit_file", "arguments": {"path": "src/router.py", "target": "timeout = 5", "replacement": "timeout = 30"}}}, {"id": "call_02", "type": "function", "function": {"name": "run_tests", "arguments": {"pytest_args": ["tests/test_router.py", "-q"], "timeout_sec": 60}}}]}',
        '{"schema_version": "2020-12", "name": "grep_search", "parameters": {"type": "object", "required": ["pattern", "directory"], "properties": {"pattern": {"type": "string"}, "directory": {"type": "string"}, "case_sensitive": {"type": "boolean", "default": false}}}}',
    ],
    "math_proofs": [
        "Theorem: For any real symmetric matrix A in R^{n x n}, all eigenvalues lambda are real and eigenvectors corresponding to distinct eigenvalues are orthogonal. Proof: Suppose A v = lambda v with v != 0. Then lambda_bar * v^H v = (A v)^H v = v^H A v = lambda * v^H v, hence lambda_bar = lambda.",
        "Let I = integral_{-inf}^{inf} exp(-x^2) dx. Switching to polar coordinates x = r cos(theta), y = r sin(theta) with Jacobian r yields I^2 = integral_0^{2*pi} integral_0^{inf} r exp(-r^2) dr dtheta = pi, therefore I = sqrt(pi).",
    ],
    "english_prose": [
        "As autumn rain drummed softly against the glass roof of the observatory, the astronomer adjusted the brass micrometer and recorded the transit time in a weathered leather notebook, reflecting on how small calibration errors compound across centuries.",
        "Good engineering notebooks treat architectural folklore as testable hypotheses rather than dogma: hold every variable fixed except one, measure the entire distribution, and let the data overturn your favorite intuition.",
    ],
    "chinese_text": [
        "现代大语言模型的混合架构将线性注意力与稀疏注意力结合起来，在保证百万级上下文窗口高效推理的同时，通过细粒度专家路由与层级词元嵌入表分离存储静态知识与动态推理能力。",
        "秋日的京都古寺庭院中，枫叶沿着青苔覆盖的石阶缓缓飘落，远处的钟声在清冽的暮色里回荡，游人放慢脚步静静欣赏这片刻的宁静。",
    ],
    "thinking_cot": [
        "<think>\nWait, let me double-check the boundary condition when left == right and nums[lo] == nums[mid] == nums[hi]. In a rotated array with duplicates like [1, 0, 1, 1, 1], we cannot determine which half is sorted solely from nums[lo] <= nums[mid]. Instead, when nums[lo] == nums[mid] == nums[hi], we must shrink both ends: lo += 1 and hi -= 1. Let's trace [1, 0, 1, 1, 1] targeting 0: mid=2 (val 1), shrink to lo=1, hi=3, mid=2, now left half [0, 1] is sorted...\n</think>\n",
        "<think>\nTo find all positive integers n such that n^2 + 2^n is divisible by 3, let's work modulo 3. Since 2 == -1 (mod 3), 2^n == 1 if n is even and 2^n == 2 if n is odd. Meanwhile n^2 mod 3 is 0 when n == 0 (mod 3), and 1 otherwise. Case 1: n even -> 2^n == 1 (mod 3), so we need n^2 == 2 (mod 3), impossible! Case 2: n odd -> 2^n == 2 (mod 3), so we need n^2 == 1 (mod 3), which holds iff 3 does not divide n.\n</think>\n",
    ],
}


def run_moe_router_atlas(model, tokenizer) -> dict:
    console.rule("[bold cyan]Experiment 3.2: 40x256 MoE Expert Routing Atlas[/bold cyan]")
    n_layers = len(model.model.layers)
    n_experts = model.config.num_experts
    top_k = model.config.num_experts_per_tok
    domains = list(DOMAIN_PROMPTS.keys())

    # Accumulators: expert selection frequency [domain, layer, expert]
    dom_counts = {d: np.zeros((n_layers, n_experts), dtype=np.float64) for d in domains}
    dom_tokens = {d: 0 for d in domains}
    # Shared expert gate activation mean per [domain, layer]
    shared_gate_sum = {d: np.zeros(n_layers, dtype=np.float64) for d in domains}
    # Token-level routing entropy per [domain, layer]
    tok_entropy_sum = {d: np.zeros(n_layers, dtype=np.float64) for d in domains}

    cur_domain = ""

    def make_shared_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            # out shape: (tokens, 1) -> sigmoid gate
            g = torch.sigmoid(out.float()).sum().item()
            shared_gate_sum[cur_domain][layer_idx] += g
        return _hook

    hooks = [
        (model.model.layers[l].mlp.shared_expert_gate, make_shared_hook(l))
        for l in range(n_layers)
    ]

    with temporary_hooks(hooks):
        for dom, prompts in DOMAIN_PROMPTS.items():
            cur_domain = dom
            for prompt in prompts:
                inp = tokenizer(prompt, return_tensors="pt").to("cuda:0")
                n_tok = int(inp["input_ids"].shape[1])
                dom_tokens[dom] += n_tok
                with torch.no_grad():
                    out = model(**inp, output_router_logits=True, use_cache=False)
                for l_idx, rlogits in enumerate(out.router_logits):
                    probs = F.softmax(rlogits.float(), dim=-1)  # (T, 256)
                    # Token-level router entropy normalized by log2(256)=8
                    ent = -(probs * probs.clamp_min(1e-12).log2()).sum(dim=-1).sum().item() / math.log2(n_experts)
                    tok_entropy_sum[dom][l_idx] += ent
                    topk_idx = torch.topk(probs, k=top_k, dim=-1).indices  # (T, 8)
                    counts = torch.bincount(topk_idx.reshape(-1), minlength=n_experts).cpu().numpy()
                    dom_counts[dom][l_idx] += counts
            console.print(f"  Captured routing for [bold]{dom:16s}[/bold] ({dom_tokens[dom]} tokens)")

    # Convert to per-token activation probability P(expert e selected | domain d, layer l)
    # Note: sums to top_k=8 across 256 experts
    dom_freq = {d: dom_counts[d] / max(1, dom_tokens[d]) for d in domains}
    global_freq = np.mean([dom_freq[d] for d in domains], axis=0)  # (40, 256)

    # Layerwise stats
    layer_stats = []
    for l_idx in range(n_layers):
        # Marginal entropy over expert usage distribution across all domains
        p_marg = global_freq[l_idx] / max(global_freq[l_idx].sum(), 1e-12)
        marg_ent = float(-(p_marg * np.log2(np.clip(p_marg, 1e-12, 1.0))).sum() / math.log2(n_experts))
        mean_tok_ent = float(np.mean([tok_entropy_sum[d][l_idx] / dom_tokens[d] for d in domains]))
        mean_shared_g = float(np.mean([shared_gate_sum[d][l_idx] / dom_tokens[d] for d in domains]))
        active_256 = int((global_freq[l_idx] > 0).sum())

        # Domain specialization score: average max-domain concentration of active experts
        # For each expert e, specificity = max_d P(e|d) / sum_d P(e|d) (1/8=0.125 uniform, 1.0 exclusive)
        stack_d = np.stack([dom_freq[d][l_idx] for d in domains], axis=0)  # (D, 256)
        tot_e = stack_d.sum(axis=0)
        valid = tot_e > 0.05  # experts with nontrivial activity
        spec = float((stack_d[:, valid].max(axis=0) / tot_e[valid]).mean()) if valid.any() else 0.0

        layer_stats.append({
            "layer": l_idx,
            "layer_type": "QSA" if (l_idx % 4 == 3) else "DeltaNet",
            "token_router_entropy_norm": mean_tok_ent,
            "marginal_load_entropy_norm": marg_ent,
            "active_experts_out_of_256": active_256,
            "mean_domain_specificity": spec,
            "shared_expert_gate_mean": mean_shared_g,
        })

    # Top specialist experts per domain (ranked by lift = P(e|d) / (global_P(e) + 0.01) * P(e|d))
    top_specialists: dict[str, list[dict]] = {}
    for d in domains:
        stack_all = np.stack([dom_freq[x] for x in domains], axis=0)  # (D, 40, 256)
        d_idx = domains.index(d)
        p_d = dom_freq[d]
        share = p_d / np.clip(stack_all.sum(axis=0), 1e-9, None)
        score = p_d * share  # high frequency AND high domain exclusivity
        flat_top = np.argsort(score.ravel())[::-1][:10]
        entries = []
        for fi in flat_top:
            l_i, e_i = divmod(int(fi), n_experts)
            entries.append({
                "layer": l_i,
                "expert": e_i,
                "prob_in_domain": float(p_d[l_i, e_i]),
                "exclusivity_share": float(share[l_i, e_i]),
                "prob_global_mean": float(global_freq[l_i, e_i]),
            })
        top_specialists[d] = entries

    # Domain-to-domain routing cosine similarity averaged over layers 10..35 (semantic core)
    dom_vecs = np.stack([dom_freq[d][10:36].ravel() for d in domains], axis=0)
    norms = np.linalg.norm(dom_vecs, axis=1, keepdims=True).clip(1e-12)
    dom_sim = (dom_vecs / norms) @ (dom_vecs / norms).T

    # Per-layer dominant domain map (40 x 256) & specificity matrix for heatmap
    stack_full = np.stack([dom_freq[d] for d in domains], axis=0)  # (D, 40, 256)
    dom_argmax = stack_full.argmax(axis=0)  # (40, 256)
    dom_exclusivity = stack_full.max(axis=0) / np.clip(stack_full.sum(axis=0), 1e-9, None)

    console.print(
        f"  Mean token router entropy (norm): {np.mean([x['token_router_entropy_norm'] for x in layer_stats]):.3f} | "
        f"Mean domain specificity: {np.mean([x['mean_domain_specificity'] for x in layer_stats]):.3f} (uniform=0.125)"
    )
    console.print(
        f"  Shared-expert gate sigmoid: min={min(x['shared_expert_gate_mean'] for x in layer_stats):.3f}, "
        f"max={max(x['shared_expert_gate_mean'] for x in layer_stats):.3f}"
    )
    for d in ("python_code", "tool_call_json", "chinese_text", "thinking_cot"):
        top0 = top_specialists[d][0]
        console.print(
            f"  Top specialist [{d:15s}]: L{top0['layer']:02d}.E{top0['expert']:03d} "
            f"(p={top0['prob_in_domain']:.2f}, exclusivity={top0['exclusivity_share']*100:.0f}%)"
        )

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "domains": domains,
        "domain_tokens": dom_tokens,
        "layer_stats": layer_stats,
        "top_specialists": top_specialists,
        "domain_routing_cosine_L10_L35": dom_sim.tolist(),
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_json = EVAL_DIR / "exp3_2_moe_router_atlas.json"
    out_json.write_text(json.dumps(result, indent=2))
    np.savez_compressed(
        VAULT / "activations" / "exp3_2_router_matrices.npz",
        domains=np.array(domains),
        dom_freq=stack_full.astype(np.float32),
        dom_argmax=dom_argmax.astype(np.int16),
        dom_exclusivity=dom_exclusivity.astype(np.float32),
    )
    save_chart(result, dom_exclusivity, dom_sim, REPO_ROOT / "reports" / "phase3_moe_router_atlas.html")
    console.print(f"[bold green]Saved Experiment 3.2 -> {out_json}[/bold green]")
    return result


def save_chart(res: dict, exclusivity: np.ndarray, dom_sim: np.ndarray, out_html: Path) -> None:
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "40x256 Expert Domain Exclusivity Map (0.125=Uniform, 1.0=Single-Domain Specialist)",
            "Domain-to-Domain Routing Cosine Similarity (Layers 10–35)",
            "Routing Entropy & Domain Specificity Across Depth (0..39)",
            "Shared-Expert Sigmoid Gate Activation Across Depth (0..39)",
        ),
    )
    fig.add_trace(
        go.Heatmap(z=exclusivity, x=list(range(256)), y=list(range(40)), colorscale="Viridis", colorbar=dict(x=0.45, len=0.42, y=0.79)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Heatmap(z=dom_sim, x=res["domains"], y=res["domains"], colorscale="Plasma", zmin=0.0, zmax=1.0, colorbar=dict(x=1.02, len=0.42, y=0.79)),
        row=1, col=2,
    )
    ls = res["layer_stats"]
    layers = [x["layer"] for x in ls]
    fig.add_trace(go.Scatter(x=layers, y=[x["token_router_entropy_norm"] for x in ls], name="Token Router Entropy (norm)", mode="lines+markers"), row=2, col=1)
    fig.add_trace(go.Scatter(x=layers, y=[x["mean_domain_specificity"] for x in ls], name="Mean Domain Specificity", mode="lines+markers"), row=2, col=1)
    fig.add_trace(go.Scatter(x=layers, y=[x["shared_expert_gate_mean"] for x in ls], name="Shared-Expert Gate σ(g)", mode="lines+markers", line=dict(color="#f39c12")), row=2, col=2)

    fig.update_xaxes(title_text="Expert ID (0..255)", row=1, col=1)
    fig.update_yaxes(title_text="Layer (0..39)", row=1, col=1)
    fig.update_xaxes(title_text="Layer (0..39)", row=2, col=1)
    fig.update_xaxes(title_text="Layer (0..39)", row=2, col=2)
    fig.update_layout(
        title="Qwen4-35B-A3B 40x256 MoE Expert Routing Atlas & Shared-Expert Gating",
        template="plotly_dark",
        height=820,
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")


if __name__ == "__main__":
    m, t = load_qwen4_fp8_for_inspection()
    run_moe_router_atlas(m, t)
