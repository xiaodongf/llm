#!/usr/bin/env python3
"""Experiment 3.1: Streaming safetensors structural anatomy of Qwen/Qwen4-35B-A3B-FP8.

Streams all 33 safetensors shards individually (<2 GB peak RAM, zero GPU needed) to audit:
  - SVD effective rank & outlier ratios (max/RMS) across 30 Gated DeltaNet vs 10 QSA layers
  - Hyper-Connection (attn/mlp) projection spectra across depth 0..39
  - Layer-1 PLE (`layers.1.ple`) projection spectra + FP8 Engram table value distribution
  - All 40x256 = 10,240 routed experts' dequantized Frobenius norms & per-layer variance.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from rich.console import Console
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
from inspection.common.qwen4_loader import BLOCK_SIZE, dequant_block_fp8, resolve_fp8_snapshot  # noqa: E402

console = Console()
VAULT = Path(os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store"))
EVAL_DIR = VAULT / "eval_logs"


def svd_effective_rank(mat: torch.Tensor) -> tuple[float, float, float]:
    """Return (effective_rank, normalized_rank, top1_energy_frac) via SVD."""
    w = mat.float()
    if w.ndim != 2:
        w = w.reshape(w.shape[0], -1)
    s = torch.linalg.svdvals(w)
    e = s * s
    p = e / e.sum().clamp_min(1e-12)
    h = -(p * p.clamp_min(1e-12).log()).sum().item()
    erank = math.exp(h)
    min_dim = min(w.shape)
    return erank, erank / max(1, min_dim), float(p[0].item())


def outlier_ratio(t: torch.Tensor) -> tuple[float, float]:
    x = t.float()
    rms = float(torch.sqrt((x * x).mean()).item())
    amax = float(x.abs().max().item())
    return rms, (amax / max(rms, 1e-12))


def run_structural_anatomy() -> dict:
    snap = resolve_fp8_snapshot()
    idx = json.loads((snap / "model.safetensors.index.json").read_text())
    wm: dict[str, str] = idx["weight_map"]

    console.rule("[bold cyan]Experiment 3.1: Streaming Structural Weight Anatomy (FP8 Shards)[/bold cyan]")

    # Group keys by shard so each shard is opened once
    shards: dict[str, list[str]] = {}
    for k, sh in wm.items():
        if k.startswith("model.visual.") or k.startswith("mtp."):
            continue
        shards.setdefault(sh, []).append(k)

    # First pass: collect expert scale_inv tensors (only ~10 MB total)
    expert_scales: dict[tuple[int, int, str], torch.Tensor] = {}
    exp_s_re = re.compile(
        r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight_scale_inv$"
    )
    for sh_name, keys in shards.items():
        scale_keys = [k for k in keys if k.endswith(".weight_scale_inv")]
        if not scale_keys:
            continue
        with safe_open(snap / sh_name, framework="pt", device="cpu") as f:
            for k in scale_keys:
                m = exp_s_re.match(k)
                if m:
                    expert_scales[(int(m.group(1)), int(m.group(2)), m.group(3))] = f.get_tensor(k)

    exp_w_re = re.compile(
        r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
    )
    layer_re = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")

    layer_attn_stats: list[dict] = []
    hc_stats: list[dict] = []
    router_stats: list[dict] = []
    expert_norms: dict[int, dict[str, list[float]]] = {
        i: {"gate_proj": [], "up_proj": [], "down_proj": []} for i in range(40)
    }
    ple_summary: dict = {}
    ple_scale = 1.0

    k_ws = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
    with safe_open(snap / wm[k_ws], framework="pt", device="cpu") as f:
        ple_scale = float(f.get_tensor(k_ws).float().item())

    for sh_name in sorted(shards):
        with safe_open(snap / sh_name, framework="pt", device="cpu") as f:
            for k in shards[sh_name]:
                # Sample first 2 PLE shards for Engram weight statistics
                if k.endswith("ngram_embedding.shard_0.weight"):
                    s0 = f.get_slice(k)[:20000, :].float() * ple_scale
                    rms, orat = outlier_ratio(s0)
                    ple_summary["engram_sample_20k_rows"] = {
                        "weight_scale": ple_scale,
                        "rms": rms,
                        "max_abs": float(s0.abs().max().item()),
                        "outlier_ratio": orat,
                        "row_l2_mean": float(s0.norm(dim=-1).mean().item()),
                        "row_l2_std": float(s0.norm(dim=-1).std().item()),
                    }
                    continue
                if "ngram_embedding.shard_" in k or k.endswith(".weight_scale_inv"):
                    continue

                # Routed expert Frobenius norms (exact block-dequantized)
                m_ew = exp_w_re.match(k)
                if m_ew:
                    l_idx, e_idx, proj = int(m_ew.group(1)), int(m_ew.group(2)), m_ew.group(3)
                    w_f8 = f.get_tensor(k)
                    s_inv = expert_scales[(l_idx, e_idx, proj)]
                    w_deq = dequant_block_fp8(w_f8, s_inv, dtype=torch.float32)
                    expert_norms[l_idx][proj].append(float(torch.linalg.norm(w_deq).item()))
                    continue

                m_l = layer_re.match(k)
                if not m_l:
                    continue
                l_idx = int(m_l.group(1))
                sub = m_l.group(2)

                # Attention projections (DeltaNet out_proj / in_proj_qkv vs QSA o_proj / q_proj / indexer)
                if sub in (
                    "linear_attn.out_proj.weight",
                    "linear_attn.in_proj_qkv.weight",
                    "self_attn.o_proj.weight",
                    "self_attn.q_proj.weight",
                    "self_attn.indexer.index_qk_proj.weight",
                ):
                    t = f.get_tensor(k)
                    erank, nrank, top1 = svd_effective_rank(t)
                    rms, orat = outlier_ratio(t)
                    layer_attn_stats.append({
                        "layer": l_idx,
                        "layer_type": "QSA" if (l_idx % 4 == 3) else "DeltaNet",
                        "module": sub.replace(".weight", ""),
                        "shape": list(t.shape),
                        "effective_rank": erank,
                        "normalized_rank": nrank,
                        "top1_energy": top1,
                        "rms": rms,
                        "outlier_ratio": orat,
                    })
                elif sub in (
                    "attn_hyper_connection.input_mix_weight_down.weight",
                    "mlp_hyper_connection.input_mix_weight_down.weight",
                    "attn_hyper_connection.block_inject_weight.weight",
                    "mlp_hyper_connection.block_inject_weight.weight",
                ):
                    t = f.get_tensor(k)
                    erank, nrank, top1 = svd_effective_rank(t)
                    rms, orat = outlier_ratio(t)
                    hc_stats.append({
                        "layer": l_idx,
                        "module": sub.replace(".weight", ""),
                        "effective_rank": erank,
                        "normalized_rank": nrank,
                        "rms": rms,
                        "outlier_ratio": orat,
                    })
                elif sub == "mlp.gate.weight":
                    t = f.get_tensor(k)
                    erank, nrank, top1 = svd_effective_rank(t)
                    rms, orat = outlier_ratio(t)
                    router_stats.append({
                        "layer": l_idx,
                        "layer_type": "QSA" if (l_idx % 4 == 3) else "DeltaNet",
                        "effective_rank": erank,
                        "normalized_rank": nrank,
                        "rms": rms,
                        "outlier_ratio": orat,
                    })
                elif sub in ("ple.key_proj.weight", "ple.value_proj.weight"):
                    t = f.get_tensor(k)
                    erank, nrank, top1 = svd_effective_rank(t)
                    rms, orat = outlier_ratio(t)
                    ple_summary[sub.replace(".weight", "")] = {
                        "shape": list(t.shape),
                        "effective_rank": erank,
                        "normalized_rank": nrank,
                        "rms": rms,
                        "outlier_ratio": orat,
                    }

    # Summarize expert norms per layer
    expert_layer_summary = []
    for l_idx in range(40):
        dn = np.array(expert_norms[l_idx]["down_proj"], dtype=np.float64)
        gt = np.array(expert_norms[l_idx]["gate_proj"], dtype=np.float64)
        up = np.array(expert_norms[l_idx]["up_proj"], dtype=np.float64)
        expert_layer_summary.append({
            "layer": l_idx,
            "layer_type": "QSA" if (l_idx % 4 == 3) else "DeltaNet",
            "n_experts": int(len(dn)),
            "down_norm_mean": float(dn.mean()),
            "down_norm_std": float(dn.std()),
            "down_norm_cv": float(dn.std() / max(dn.mean(), 1e-12)),
            "down_norm_max_over_min": float(dn.max() / max(dn.min(), 1e-12)),
            "gate_norm_mean": float(gt.mean()),
            "up_norm_mean": float(up.mean()),
        })

    # Console digest
    dn_out = [x["normalized_rank"] for x in layer_attn_stats if x["module"] == "linear_attn.out_proj"]
    qsa_out = [x["normalized_rank"] for x in layer_attn_stats if x["module"] == "self_attn.o_proj"]
    idx_rk = [x["normalized_rank"] for x in layer_attn_stats if x["module"] == "self_attn.indexer.index_qk_proj"]
    console.print(
        f"  DeltaNet out_proj norm_rank={np.mean(dn_out):.3f} | QSA o_proj norm_rank={np.mean(qsa_out):.3f} | "
        f"QSA indexer norm_rank={np.mean(idx_rk):.3f}"
    )
    console.print(
        f"  256-expert down_proj Fro norm across 40 layers: "
        f"mean={np.mean([x['down_norm_mean'] for x in expert_layer_summary]):.2f}, "
        f"mean max/min ratio={np.mean([x['down_norm_max_over_min'] for x in expert_layer_summary]):.2f}x"
    )
    console.print(f"  Layer-1 PLE summary: {ple_summary}")

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "layer_attn_stats": layer_attn_stats,
        "hc_stats": hc_stats,
        "router_stats": router_stats,
        "expert_layer_summary": expert_layer_summary,
        "ple_summary": ple_summary,
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_json = EVAL_DIR / "exp3_1_structural_anatomy.json"
    out_json.write_text(json.dumps(result, indent=2))
    save_chart(result, REPO_ROOT / "reports" / "phase3_structural_anatomy.html")
    console.print(f"[bold green]Saved Experiment 3.1 -> {out_json}[/bold green]")
    return result


def save_chart(res: dict, out_html: Path) -> None:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Normalized SVD Effective Rank by Layer (DeltaNet vs QSA vs Router)",
            "256-Expert Weight Norm Spectrum Across Depth (down_proj Mean ± Std)",
        ),
    )
    dn = [x for x in res["layer_attn_stats"] if x["module"] == "linear_attn.out_proj"]
    qsa = [x for x in res["layer_attn_stats"] if x["module"] == "self_attn.o_proj"]
    idx = [x for x in res["layer_attn_stats"] if x["module"] == "self_attn.indexer.index_qk_proj"]
    rt = sorted(res["router_stats"], key=lambda x: x["layer"])

    fig.add_trace(go.Scatter(x=[x["layer"] for x in dn], y=[x["normalized_rank"] for x in dn], mode="lines+markers", name="DeltaNet out_proj"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[x["layer"] for x in qsa], y=[x["normalized_rank"] for x in qsa], mode="lines+markers", name="QSA o_proj", marker=dict(size=9)), row=1, col=1)
    fig.add_trace(go.Scatter(x=[x["layer"] for x in idx], y=[x["normalized_rank"] for x in idx], mode="lines+markers", name="QSA sparse indexer"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[x["layer"] for x in rt], y=[x["normalized_rank"] for x in rt], mode="lines", name="MoE Router gate", line=dict(dash="dot")), row=1, col=1)

    ex = res["expert_layer_summary"]
    layers = [x["layer"] for x in ex]
    fig.add_trace(
        go.Scatter(
            x=layers,
            y=[x["down_norm_mean"] for x in ex],
            error_y=dict(type="data", array=[x["down_norm_std"] for x in ex], visible=True),
            mode="lines+markers",
            name="Expert down_proj Fro norm",
        ),
        row=1, col=2,
    )
    fig.update_xaxes(title_text="Layer Index (0..39)", row=1, col=1)
    fig.update_xaxes(title_text="Layer Index (0..39)", row=1, col=2)
    fig.update_yaxes(title_text="Normalized Effective Rank (erank / min_dim)", row=1, col=1)
    fig.update_yaxes(title_text="Frobenius Norm", row=1, col=2)
    fig.update_layout(
        title="Qwen4-35B-A3B Streaming Structural Anatomy (BF16 Core + 10,240 Dequantized FP8 Experts)",
        template="plotly_dark",
        height=500,
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")


if __name__ == "__main__":
    run_structural_anatomy()
