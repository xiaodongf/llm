#!/usr/bin/env python3
"""Build reports/phase3_whitebox.md and companion Jupyter notebook from Phase 3 JSON logs."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yaml
from rich.console import Console

console = Console()
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
VAULT = Path(os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store"))
EVAL_DIR = VAULT / "eval_logs"


def build_sae_circuits_chart(sae_live: dict | None, ct_live: dict | None, out_html: Path) -> bool:
    if not sae_live and not ct_live:
        return False

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Gemma Scope 2 16k JumpReLU SAE Fidelity Across Depth",
            "Layer-17 Monosemantic SAE Feature Domain Profile",
            "circuit-tracer Attributed Influence Across 34 Layers",
            "Live Causal Feature-Clamping Validation (P(target))",
        ),
        horizontal_spacing=0.12,
        vertical_spacing=0.16,
    )

    if sae_live:
        layers = [f"L{x['layer']}" for x in sae_live["layer_summary"]]
        r2s = [x["mean_r2"] * 100.0 for x in sae_live["layer_summary"]]
        l0s = [x["mean_l0"] for x in sae_live["layer_summary"]]
        fig.add_trace(go.Bar(x=layers, y=r2s, name="R² (%)", marker_color="#0ea5e9"), row=1, col=1)
        fig.add_trace(
            go.Scatter(
                x=layers,
                y=l0s,
                name="Mean L0",
                mode="lines+markers+text",
                text=[f"{v:.0f}" for v in l0s],
                textposition="top center",
                marker=dict(color="#f97316", size=9),
            ),
            row=1,
            col=1,
        )

        # Layer-17 top-2 domain features heatmap
        l17 = next((x for x in sae_live["layer_summary"] if x["layer"] == 17), sae_live["layer_summary"][0])
        domains = sae_live["domains"]
        y_labels, z_rows = [], []
        for dom in domains:
            for f in l17["top_domain_features"][dom][:2]:
                tok_hint = repr(f["top_tokens"][0][0]) if f["top_tokens"] else ""
                y_labels.append(f"F{f['feature_id']} ({dom[:4]}:{tok_hint})")
                z_rows.append([f["domain_profile"][d] for d in domains])
        fig.add_trace(
            go.Heatmap(
                z=z_rows,
                x=domains,
                y=y_labels,
                colorscale="Viridis",
                showscale=False,
            ),
            row=1,
            col=2,
        )

    if ct_live:
        colors = ["#6366f1", "#10b981", "#f43f5e", "#f59e0b"]
        for gi, g in enumerate(ct_live["graphs"]):
            fig.add_trace(
                go.Scatter(
                    x=list(range(len(g["layer_influence"]))),
                    y=g["layer_influence"],
                    name=f"Circuit: {g['name']}",
                    mode="lines+markers",
                    marker=dict(size=4, color=colors[gi % len(colors)]),
                ),
                row=2,
                col=1,
            )

        conds = [
            ("baseline", "Baseline", "#64748b"),
            ("control_low15", "Ctrl Low-15", "#0ea5e9"),
            ("ablate_top5", "Ablate Top-5", "#f59e0b"),
            ("ablate_top15", "Ablate Top-15", "#ef4444"),
            ("amplify_top5", "Amplify Top-5", "#10b981"),
        ]
        prompt_names = [f"{g['name']} ({g['target_token'].strip()})" for g in ct_live["graphs"]]
        for key, label, col in conds:
            ys = [g["causal_interventions"][key]["target_prob"] for g in ct_live["graphs"]]
            fig.add_trace(go.Bar(x=prompt_names, y=ys, name=label, marker_color=col), row=2, col=2)

    fig.update_layout(
        title="Experiment 3.6 — Layer-4 Gemma Scope 2 SAE & circuit-tracer Attribution Dashboard (Gemma-3-4B-IT)",
        template="plotly_dark",
        height=820,
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, x=0.0),
    )
    fig.update_yaxes(title_text="R² (%) / Mean L0", row=1, col=1)
    fig.update_xaxes(title_text="Gemma-3 Layer (0..33)", row=2, col=1)
    fig.update_yaxes(title_text="Attributed Influence", row=2, col=1)
    fig.update_yaxes(title_text="Target Token Prob", range=[0, 1.05], row=2, col=2)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")
    return True


def build_report(
    e1: dict,
    e2: dict,
    e3: dict,
    e4: dict,
    e5: dict,
    models_cfg: dict,
    sae_info: dict | None,
    sae_live: dict | None = None,
    ct_live: dict | None = None,
) -> str:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    fp8_sha = models_cfg["models"]["qwen4_fp8"]["revision"]

    dn_out = [x["normalized_rank"] for x in e1["layer_attn_stats"] if x["module"] == "linear_attn.out_proj"]
    qsa_out = [x["normalized_rank"] for x in e1["layer_attn_stats"] if x["module"] == "self_attn.o_proj"]
    qsa_idx = [x["normalized_rank"] for x in e1["layer_attn_stats"] if x["module"] == "self_attn.indexer.index_qk_proj"]
    exp_means = [x["down_norm_mean"] for x in e1["expert_layer_summary"]]
    exp_ratios = [x["down_norm_max_over_min"] for x in e1["expert_layer_summary"]]

    chart_links = (
        "[phase3_structural_anatomy.html](phase3_structural_anatomy.html) · "
        "[phase3_moe_router_atlas.html](phase3_moe_router_atlas.html) · "
        "[phase3_engram_causal.html](phase3_engram_causal.html) · "
        "[phase3_hybrid_probe.html](phase3_hybrid_probe.html) · "
        "[phase3_logit_lens_steering.html](phase3_logit_lens_steering.html)"
    )
    if sae_live or ct_live:
        chart_links += " · [phase3_sae_circuits.html](phase3_sae_circuits.html)"

    lines = [
        "# Phase 3 Deep White-Box Mechanistic Inspection Report — `Qwen/Qwen4-35B-A3B`",
        "",
        f"- **Timestamp:** {now_utc}",
        f"- **Checkpoint:** `Qwen/Qwen4-35B-A3B-FP8@{fp8_sha}` via custom native-FP8 loader (`inspection/common/qwen4_loader.py`)",
        "- **Precision Guarantee:** Every non-expert core module (`5.65 GB`: `embed_tokens`, `lm_head`, all 40 Hyper-Connections & `hyper_connection_mixer`, all 30 DeltaNet projections, all 10 QSA + sparse indexers, all 40 routers & shared experts, and `layers.1.ple.{conv1d, key_proj, value_proj}`) runs in **exact unquantized BF16**; only routed experts and `ple_embedding` use native block-128 FP8 (`~17 GB` VRAM + `~41 GiB` RAM, zero swap pressure).",
        f"- **Interactive Charts:** {chart_links}",
        "- **Companion Notebook:** [notebooks/phase3_whitebox_inspection.ipynb](../notebooks/phase3_whitebox_inspection.ipynb)",
        "",
        "---",
        "",
        "## 1. Experiment 3.1 — Streaming Structural Weight Anatomy",
        "",
        f"- **Attention Effective Rank (normalized `erank / min_dim`):** Gated DeltaNet `out_proj` mean = **`{np.mean(dn_out):.3f}`** · QSA `o_proj` mean = **`{np.mean(qsa_out):.3f}`** · QSA Sparse Indexer `index_qk_proj` mean = **`{np.mean(qsa_idx):.3f}`**.",
        f"- **10,240 Routed Experts (`down_proj`, block-dequantized):** Mean Frobenius norm = **`{np.mean(exp_means):.2f}`** (min layer `{min(exp_means):.2f}`, max layer `{max(exp_means):.2f}`), mean intra-layer max/min expert norm ratio = **`{np.mean(exp_ratios):.2f}x`**.",
        f"- **Layer-1 PLE (`layers.1.ple`):** `key_proj` norm rank = `{e1['ple_summary']['ple.key_proj']['normalized_rank']:.3f}`, `value_proj` norm rank = `{e1['ple_summary']['ple.value_proj']['normalized_rank']:.3f}`, sampled 20K FP8 Engram rows RMS = `{e1['ple_summary']['engram_sample_20k_rows']['rms']:.4f}` (global `weight_scale = {e1['ple_summary']['engram_sample_20k_rows']['weight_scale']:.5f}`).",
        "",
        "---",
        "",
        "## 2. Experiment 3.2 — 40×256 MoE Expert Routing Atlas",
        "",
        f"- **Routing Entropy & Specialization (8 domains, `{sum(e2['domain_tokens'].values())}` tokens):** Mean normalized token routing entropy = **`{np.mean([x['token_router_entropy_norm'] for x in e2['layer_stats']]):.3f}`** · Mean expert domain exclusivity = **`{np.mean([x['mean_domain_specificity'] for x in e2['layer_stats']]):.3f}`** (uniform baseline = `0.125`).",
        f"- **Shared-Expert Sigmoid Gate `σ(g)`:** Ranges from **`{min(x['shared_expert_gate_mean'] for x in e2['layer_stats']):.3f}`** to **`{max(x['shared_expert_gate_mean'] for x in e2['layer_stats']):.3f}`** across layers `0..39`.",
        "",
        "### Top Domain-Specialist Experts Across 40 Layers",
        "",
        "| Domain | Top Specialist (`L.E`) | Activation Prob in Domain | Exclusivity Share | Global Mean Prob |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for dom in e2["domains"]:
        top = e2["top_specialists"][dom][0]
        lines.append(
            f"| `{dom}` | `L{top['layer']:02d}.E{top['expert']:03d}` | {top['prob_in_domain']:.3f} | "
            f"**{top['exclusivity_share']*100:.1f}%** | {top['prob_global_mean']:.3f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Experiment 3.3 — Layer-1 (`layers.1.ple`) Engram Causal & Mean-Ablation",
        "",
        f"- **Per-Token Engram Injection Norm:** Content/entity/identifier tokens = **`{e3['content_vs_syntax_norm']['content_mean_norm']:.2f}`** vs. syntax/stopwords = **`{e3['content_vs_syntax_norm']['syntax_mean_norm']:.2f}`**.",
        f"- **4-Stream Injection Norms (factual entities):** `{[round(x, 2) for x in e3['stream_summary']['factual_entities']['stream_norms']]}` (mean PLE-to-residual norm ratio = `{e3['stream_summary']['factual_entities']['mean_ple_to_resid_ratio']:.3f}`).",
        "",
        "### Full-Vocab KL Divergence: In-Distribution Mean-Ablation vs. Extreme Zero-Ablation",
        "",
        "| Domain | Mean-Ablate All (KL / Top-1) | Zero-Ablate All (KL / Top-1) | Mean-Ablate Content-Only KL | Mean-Ablate Syntax-Only KL |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for dom, ab in e3["ablation_summary"].items():
        lines.append(
            f"| `{dom}` | **{ab['mean_ablate_all']['mean_kl_nats']:.3f}** ({ab['mean_ablate_all']['mean_top1_agree_pct']:.1f}%) | "
            f"{ab['zero_ablate_all']['mean_kl_nats']:.3f} ({ab['zero_ablate_all']['mean_top1_agree_pct']:.1f}%) | "
            f"{ab['mean_ablate_content_only']['mean_kl_nats']:.3f} | {ab['mean_ablate_syntax_only']['mean_kl_nats']:.3f} |"
        )

    lines += [
        "",
        "### Targeted Next-Token Probability Shift (12 Factual / Code / Math Probes)",
        "",
        "| Category | Intact PLE Mean $P(\\text{target})$ | In-Dist Mean-Ablate $P$ | Zero-Ablate $P$ | Mean-Ablate Drop |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for cat in ("factual", "code", "math"):
        sub = [r for r in e3["target_probes"] if r["category"] == cat]
        pb = np.mean([r["p_base"] for r in sub])
        pm = np.mean([r["p_mean_ablate"] for r in sub])
        pz = np.mean([r["p_zero_ablate"] for r in sub])
        lines.append(f"| `{cat}` | {pb:.3f} | **{pm:.3f}** | {pz:.3f} | {pb - pm:+.3f} |")

    lines += [
        "",
        "---",
        "",
        "## 4. Experiment 3.4 — Dynamic Hyper-Connections, QSA Sparse Indexer & DeltaNet Probe",
        "",
        "### 4A. 4-Stream Hyper-Connection Pairwise Linear CKA Across Depth",
        "",
        "| Layer | Mean Off-Diag 4-Stream CKA | Min Pairwise CKA | Mean Stream L2 Norms `[S0, S1, S2, S3]` |",
        "| :---: | :---: | :---: | :--- |",
    ]
    for lk, v in e4["hc_cka_summary"].items():
        lines.append(
            f"| `L{int(lk):02d}` | **{v['mean_off_diag_cka']:.3f}** | {v['min_off_diag_cka']:.3f} | "
            f"`{[round(x, 1) for x in v['stream_norms']]}` |"
        )

    qp = e4["qsa_probe"]
    lines += [
        "",
        f"### 4B. QSA 2048-Budget Sparse Indexer on {qp['actual_len']}-Token Code Needle Prompt (Needle Span `{qp['needle_span'][0]}..{qp['needle_span'][1]}`)",
        "",
        f"- **Next Token Predicted After `Answer: `:** `{qp['top_next_token']}`",
        "",
        "| QSA Layer | Selected / Total | Needle Retention | Sink (0..31) | Recent 256 | Middle Filler |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ql in qp["layers"]:
        lines.append(
            f"| `L{ql['layer']:02d}` | {ql['n_selected_unique']}/{qp['actual_len']} | "
            f"**{ql['needle_retention']*100:.1f}%** | {ql['sink_retention']*100:.1f}% | "
            f"{ql['recent_256_retention']*100:.1f}% | {ql['filler_retention']*100:.1f}% |"
        )

    dn = e4["deltanet_summary"]
    lines += [
        "",
        "### 4C. Gated DeltaNet (30 Linear Layers) Retention & Write-Gate Summary",
        "",
        f"- **State Retention $\\alpha = \\exp(g)$ Across 32 Value Heads:** Mean = **`{np.mean([x['alpha_mean'] for x in dn]):.3f}`**, P10 (fast local heads) = `{np.mean([x['alpha_p10'] for x in dn]):.3f}`, P90 (long-memory heads) = `{np.mean([x['alpha_p90'] for x in dn]):.3f}`.",
        f"- **Write Gate $\\beta = \\sigma(b)$:** Mean = **`{np.mean([x['beta_mean'] for x in dn]):.3f}`**.",
        "",
        "---",
        "",
        "## 5. Experiment 3.5 — Exact 4-Stream Logit Lens & Live CAA Activation Steering",
        "",
        "### 5A. Exact Logit Lens (`lm_head(hyper_connection_mixer(h_l))`)",
        "",
        "| Case | Target Token | Crystallizes At | Final L39 $P(\\text{target})$ | Final Top-1 | L39 Exactness Diff |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cname, info in e5["logit_lens"].items():
        cl = f"L{info['crystallize_layer']:02d}" if info["crystallize_layer"] is not None else "never"
        ttok = repr(info["target_token"])
        top1 = repr(info["final_top1"])
        lines.append(
            f"| `{cname}` | `{ttok}` | **{cl}** | {info['final_target_prob']:.3f} | "
            f"`{top1}` | `{info['l39_exact_diff']:.5f}` |"
        )

    st = e5["steering"]
    lines += [
        "",
        f"### 5B. Live CAA Coding-Style Steering at Layer {st['layer']} (`+α` = Concise Code-Only, `-α` = Verbose Tutorial)",
        "",
        f"- Contrastive projection separation at L{st['layer']}: concise mean = `{st['concise_proj_mean']:.1f}` vs. verbose mean = `{st['verbose_proj_mean']:.1f}` (`||Δμ|| = {st['raw_diff_norm']:.2f}`).",
        "",
        "| Steering `α` | Prompt | Gen Tokens | Prose Chars | Code Chars | Valid `def` |",
        "| :---: | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in st["runs"]:
        lines.append(
            f"| `{r['alpha']:+.1f}` ({r['direction']}) | {r['prompt'][:48]}... | {r['gen_tokens']} | "
            f"**{r['prose_chars']}** | {r['code_chars']} | {'YES' if r['has_def'] else 'NO'} |"
        )

    if sae_info or sae_live or ct_live:
        lines += [
            "",
            "---",
            "",
            "## 6. Experiment 3.6 — Layer-4 Gemma Scope 2 SAE & `circuit-tracer` Attribution Sidecar (`.venv-sae`)",
            "",
        ]
        if sae_info:
            lines += [
                f"- **Sidecar Status:** `{sae_info.get('status')}` — `{sae_info.get('n_resid_saes')}` `resid_post` 16k JumpReLU SAEs + `{sae_info.get('n_transcoders')}` all-layer 16k affine transcoders.",
                f"- **Base Model (`google/gemma-3-4b-it`):** `{sae_info.get('gemma3_status')}`.",
            ]
        if sae_live:
            lp = sae_live["layer17_causal_patch"]
            lines += [
                "",
                "### 6A. Gemma Scope 2 `resid_post` 16k JumpReLU SAE Fidelity Across Depth",
                "",
                f"- **Layer-17 Live SAE Reconstruction Causal Patch:** Mean full-vocab KL = **`{lp['mean_kl_nats']:.3f} nats`** · Next-token Top-1 agreement = **`{lp['mean_top1_agree_pct']:.1f}%`**.",
                "",
                "| Layer | Mean Non-BOS `L0` | Explained Variance ($R^2$) | Cosine Fidelity | Top Domain-Selective Feature (`python` / `sql` / `json` / `factual`) |",
                "| :---: | :---: | :---: | :---: | :--- |",
            ]
            for ls in sae_live["layer_summary"]:
                hints = []
                for dom in sae_live["domains"]:
                    f0 = ls["top_domain_features"][dom][0]
                    t0 = repr(f0["top_tokens"][0][0]) if f0["top_tokens"] else "''"
                    hints.append(f"`F{f0['feature_id']}` ({t0}, {f0['specificity']*100:.0f}%)")
                lines.append(
                    f"| `L{ls['layer']:02d}` | **{ls['mean_l0']:.1f}** | **{ls['mean_r2']*100:.1f}%** | "
                    f"{ls['mean_cosine']:.4f} | {' · '.join(hints)} |"
                )

        if ct_live:
            lines += [
                "",
                "### 6B. Anthropic `circuit-tracer` Attribution Graphs & Live Causal Feature-Clamping Validation",
                "",
                "| Prompt | Target | Active / Pruned (80% Inf) | Base $P$ | Ctrl Low-15 $P$ | Ablate Top-5 $P$ | Ablate Top-15 $P$ (ΔLogit) | Amplify Top-5 $P$ |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for g in ct_live["graphs"]:
                ci = g["causal_interventions"]
                dlogit = ci["ablate_top15"]["target_logit"] - ci["baseline"]["target_logit"]
                lines.append(
                    f"| `{g['name']}` | `{repr(g['target_token'])}` | "
                    f"{g['n_active_features']} / **{g['n_pruned_features_80pct']}** | "
                    f"{ci['baseline']['target_prob']:.3f} | "
                    f"{ci['control_low15']['target_prob']:.3f} | "
                    f"**{ci['ablate_top5']['target_prob']:.3f}** | "
                    f"**{ci['ablate_top15']['target_prob']:.3f}** (`{dlogit:+.2f}`) | "
                    f"**{ci['amplify_top5']['target_prob']:.3f}** |"
                )

    lines.append("")
    return "\n".join(lines)


def write_notebook(nb_path: Path) -> None:
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Phase 3 Deep White-Box Mechanistic Inspection (`Qwen/Qwen4-35B-A3B-FP8`)\n",
                    "\n",
                    "Interactive explorer for Experiments 3.1 through 3.5 saved in `/mnt/data2/llm-store/eval_logs/` and `/mnt/data2/llm-store/activations/`.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json\n",
                    "from pathlib import Path\n",
                    "import numpy as np\n",
                    "import pandas as pd\n",
                    "import plotly.express as px\n",
                    "\n",
                    "EVAL = Path('/mnt/data2/llm-store/eval_logs')\n",
                    "e1 = json.loads((EVAL / 'exp3_1_structural_anatomy.json').read_text())\n",
                    "e2 = json.loads((EVAL / 'exp3_2_moe_router_atlas.json').read_text())\n",
                    "e3 = json.loads((EVAL / 'exp3_3_ple_engram_causal.json').read_text())\n",
                    "e4 = json.loads((EVAL / 'exp3_4_hybrid_probe.json').read_text())\n",
                    "e5 = json.loads((EVAL / 'exp3_5_logit_lens_steering.json').read_text())\n",
                    "print('Loaded all 5 Qwen4 white-box inspection datasets.')\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 1. 40x256 MoE Expert Routing Exclusivity & Domain Similarity\n",
                    "npz = np.load('/mnt/data2/llm-store/activations/exp3_2_router_matrices.npz')\n",
                    "px.imshow(npz['dom_exclusivity'], aspect='auto', labels=dict(x='Expert (0..255)', y='Layer (0..39)', color='Exclusivity'), title='40x256 MoE Expert Domain Exclusivity').show()\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 2. Layer-1 PLE Causal Mean-Ablation vs Zero-Ablation & QSA Needle Retention\n",
                    "display(pd.DataFrame(e3['target_probes']))\n",
                    "display(pd.DataFrame(e4['qsa_probe']['layers']))\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 3. Exact 4-Stream Logit Lens Trajectories & CAA Steering Outputs\n",
                    "ll_rows = [{'case': k, **pt} for k, v in e5['logit_lens'].items() for pt in v['trajectory']]\n",
                    "px.line(pd.DataFrame(ll_rows), x='layer', y='target_prob', color='case', title='Exact Logit Lens Target Probability (Layers 0..39)').show()\n",
                    "display(pd.DataFrame(e5['steering']['runs'])[['alpha', 'prompt', 'gen_tokens', 'prose_chars', 'code_chars', 'has_def']])\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 4. Layer-4 Gemma Scope 2 SAE Fidelity & circuit-tracer Causal Clamping\n",
                    "sae_p = EVAL / 'exp3_6a_gemma_sae.json'\n",
                    "ct_p = EVAL / 'exp3_6b_circuit_tracer.json'\n",
                    "if sae_p.exists():\n",
                    "    e6a = json.loads(sae_p.read_text())\n",
                    "    display(pd.DataFrame(e6a['layer_summary'])[['layer', 'mean_l0', 'mean_r2', 'mean_cosine']])\n",
                    "if ct_p.exists():\n",
                    "    e6b = json.loads(ct_p.read_text())\n",
                    "    rows = [{'name': g['name'], 'target': g['target_token'], **{k: v['target_prob'] for k, v in g['causal_interventions'].items()}} for g in e6b['graphs']]\n",
                    "    display(pd.DataFrame(rows))\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3.12 (Qwen4 Lab)", "language": "python", "name": "qwen4-lab"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    nb_path.write_text(json.dumps(nb, indent=2) + "\n")


def main() -> int:
    models_cfg = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text())
    e1 = json.loads((EVAL_DIR / "exp3_1_structural_anatomy.json").read_text())
    e2 = json.loads((EVAL_DIR / "exp3_2_moe_router_atlas.json").read_text())
    e3 = json.loads((EVAL_DIR / "exp3_3_ple_engram_causal.json").read_text())
    e4 = json.loads((EVAL_DIR / "exp3_4_hybrid_probe.json").read_text())
    e5 = json.loads((EVAL_DIR / "exp3_5_logit_lens_steering.json").read_text())
    sae_path = EVAL_DIR / "exp3_6_sae_sidecar_status.json"
    sae_info = json.loads(sae_path.read_text()) if sae_path.exists() else None
    sae_live_path = EVAL_DIR / "exp3_6a_gemma_sae.json"
    sae_live = json.loads(sae_live_path.read_text()) if sae_live_path.exists() else None
    ct_live_path = EVAL_DIR / "exp3_6b_circuit_tracer.json"
    ct_live = json.loads(ct_live_path.read_text()) if ct_live_path.exists() else None

    if build_sae_circuits_chart(sae_live, ct_live, REPO_ROOT / "reports" / "phase3_sae_circuits.html"):
        console.print("[bold green]Generated reports/phase3_sae_circuits.html[/bold green]")

    md = build_report(e1, e2, e3, e4, e5, models_cfg, sae_info, sae_live=sae_live, ct_live=ct_live)
    out_md = REPO_ROOT / "reports" / "phase3_whitebox.md"
    out_md.write_text(md)
    write_notebook(REPO_ROOT / "notebooks" / "phase3_whitebox_inspection.ipynb")
    console.print(f"[bold green]Generated {out_md} and companion notebook![/bold green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
