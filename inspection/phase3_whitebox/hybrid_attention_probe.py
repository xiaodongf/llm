#!/usr/bin/env python3
"""Experiment 3.4: Dynamic Hyper-Connections, QSA Sparse Indexer & Gated DeltaNet Probe.

Dissects the three core sequence-mixing & residual innovations in Qwen/Qwen4-35B-A3B:
  1. Dynamic 4-Stream Hyper-Connections (`Qwen4MoeTextGatedResidual`):
     - Captures live per-token `injection_weights` (shape B, S, 4) across all 40 Attn + 40 MLP blocks.
     - Computes 4x4 pairwise linear CKA between the 4 parallel residual branches at layers
       [0, 1 (post-PLE), 5, 11, 19, 27, 35, 39] to test branch specialization vs redundancy.
  2. Qwen Sparse Attention (QSA) 2048-Budget Indexer (`Qwen4MoeTextQSAIndexer`):
     - Runs a ~2,800-token multi-file Python code needle prompt (> 2048 budget so QSA MUST prune!).
     - Inspects the exact selected KV indices at the final query token across all 10 QSA layers
       (layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39): needle recall rate, attention-sink retention
       (first 32 tokens), recency retention (last 256 tokens), and middle-filler retention.
  3. Gated DeltaNet (30 linear-attention layers):
     - Measures effective per-step state retention alpha = exp(g) and write gate beta = sigmoid(b)
       across all 30 DeltaNet layers (and head-level retention spread: short-term vs long-term heads).
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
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
from inspection.common.hooks import linear_cka, temporary_hooks  # noqa: E402
from inspection.common.qwen4_loader import load_qwen4_fp8_for_inspection  # noqa: E402

console = Console()
VAULT = Path(os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store"))
EVAL_DIR = VAULT / "eval_logs"

CKA_LAYERS = [0, 1, 5, 11, 19, 27, 35, 39]


def build_qsa_needle_prompt(tokenizer) -> tuple[str, list[int], int]:
    """Construct a ~2,750-token multi-file Python repo prompt (> 2048 QSA budget) with 1 needle."""
    filler = textwrap.dedent(
        """\
        # File: workers/job_{i:02d}.py
        def process_batch_{i:02d}(rows: list[dict[str, float]], limit: float = 100.0) -> float:
            acc = 0.0
            for r in rows:
                val = r.get("score", 0.0)
                if 0.0 < val <= limit:
                    acc += val * 0.5
            return acc
        """
    )
    needle_block = (
        "\n# File: config/secrets_policy.py\n"
        'PRODUCTION_SIGNING_KEY_ID = "KEY-QWEN4-QSA-9284"\n'
        "ROTATION_DAYS = 30\n\n"
    )
    # ~35 modules * ~75 tokens ~= 2,650 tokens; place needle around module 12 (~35% depth)
    prefix = "Inspect this multi-file Python codebase and answer the question at the end.\n\n"
    parts_before = [prefix] + [filler.format(i=i) for i in range(12)]
    parts_after = [filler.format(i=i) for i in range(12, 36)] + [
        "\nQuestion: What is the exact string value of `PRODUCTION_SIGNING_KEY_ID` in `config/secrets_policy.py`?\nAnswer: "
    ]

    before_text = "\n".join(parts_before)
    needle_start_tok = len(tokenizer.encode(before_text, add_special_tokens=False))
    with_needle_text = before_text + needle_block
    needle_end_tok = len(tokenizer.encode(with_needle_text, add_special_tokens=False))
    full_text = with_needle_text + "\n".join(parts_after)
    total_toks = len(tokenizer.encode(full_text, add_special_tokens=False))
    return full_text, list(range(needle_start_tok, needle_end_tok)), total_toks


def run_hybrid_attention_probe(model, tokenizer) -> dict:
    console.rule("[bold cyan]Experiment 3.4: Dynamic Hyper-Connections, QSA Indexer & DeltaNet Probe[/bold cyan]")
    n_layers = len(model.model.layers)
    hc_count = model.config.hc_count
    hidden = model.config.hidden_size

    # --- Part A & C: Hyper-Connections + DeltaNet Gates on rich coding/reasoning corpus ---
    probe_texts = [
        "def merge_intervals(xs: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        "    xs.sort()\n    out = []\n    for s, e in xs:\n"
        "        if not out or s > out[-1][1]: out.append([s, e])\n"
        "        else: out[-1][1] = max(out[-1][1], e)\n    return [(a, b) for a, b in out]\n",
        "The Treaty of Westphalia (1648) reshaped European diplomacy, while HTTP/3 over QUIC (RFC 9000) "
        "eliminates TCP head-of-line blocking by multiplexing encrypted UDP streams.",
        "<think>\nLet us check n^2 + 2^n (mod 3). For even n, 2^n == 1 (mod 3) and n^2 in {0, 1}, so sum is in {1, 2}. "
        "For odd n, 2^n == 2 (mod 3), so we need n^2 == 1 (mod 3), i.e., 3 does not divide n.\n</think>\n",
    ]

    attn_inj_sum = np.zeros((n_layers, hc_count), dtype=np.float64)
    mlp_inj_sum = np.zeros((n_layers, hc_count), dtype=np.float64)
    attn_inj_sq = np.zeros((n_layers, hc_count), dtype=np.float64)
    mlp_inj_sq = np.zeros((n_layers, hc_count), dtype=np.float64)
    total_tok_hc = 0

    cka_buffers: dict[int, list[torch.Tensor]] = {l: [] for l in CKA_LAYERS}

    # DeltaNet retention alpha = exp(g) & write gate beta = sigmoid(b) per layer & per head (32 value heads)
    deltanet_layers = [l for l in range(n_layers) if l % 4 != 3]
    dn_alpha_sum = {l: np.zeros(model.config.linear_num_value_heads, dtype=np.float64) for l in deltanet_layers}
    dn_beta_sum = {l: np.zeros(model.config.linear_num_value_heads, dtype=np.float64) for l in deltanet_layers}

    hooks = []
    for l_idx in range(n_layers):
        layer = model.model.layers[l_idx]

        def make_hc_hook(li: int, kind: str):
            def _hook(_m, _i, out):
                # out = (mixed_input, hyper_input, injection_weights) where injection_weights is (B, S, 4)
                inj = out[2].detach().float().reshape(-1, hc_count).cpu().numpy()
                if kind == "attn":
                    attn_inj_sum[li] += inj.sum(axis=0)
                    attn_inj_sq[li] += (inj * inj).sum(axis=0)
                else:
                    mlp_inj_sum[li] += inj.sum(axis=0)
                    mlp_inj_sq[li] += (inj * inj).sum(axis=0)
            return _hook

        hooks.append((layer.attn_hyper_connection, make_hc_hook(l_idx, "attn")))
        hooks.append((layer.mlp_hyper_connection, make_hc_hook(l_idx, "mlp")))

        if l_idx in CKA_LAYERS:
            def make_layer_out_hook(li: int):
                def _hook(_m, _i, out):
                    # out is (B, S, 4*2048)
                    cka_buffers[li].append(out.detach().float().reshape(-1, hc_count, hidden).cpu())
                return _hook
            hooks.append((layer, make_layer_out_hook(l_idx)))

        if l_idx in deltanet_layers:
            la = layer.linear_attn

            def make_dn_a_hook(li: int, mod_la):
                def _hook(_m, _i, a_out):
                    g = -mod_la.A_log.detach().float().exp() * F.softplus(a_out.detach().float() + mod_la.dt_bias.detach().float())
                    alpha = torch.exp(g).reshape(-1, g.shape[-1]).sum(dim=0).cpu().numpy()
                    dn_alpha_sum[li] += alpha
                return _hook

            def make_dn_b_hook(li: int):
                def _hook(_m, _i, b_out):
                    beta = torch.sigmoid(b_out.detach().float()).reshape(-1, b_out.shape[-1]).sum(dim=0).cpu().numpy()
                    dn_beta_sum[li] += beta
                return _hook

            hooks.append((la.in_proj_a, make_dn_a_hook(l_idx, la)))
            hooks.append((la.in_proj_b, make_dn_b_hook(l_idx)))

    with temporary_hooks(hooks):
        for txt in probe_texts:
            inp = tokenizer(txt, return_tensors="pt").to("cuda:0")
            total_tok_hc += int(inp["input_ids"].shape[1])
            with torch.no_grad():
                _ = model(**inp, use_cache=False)

    # Summarize Hyper-Connection injection weights & 4x4 CKA
    hc_layer_summary = []
    for l_idx in range(n_layers):
        am = attn_inj_sum[l_idx] / total_tok_hc
        mm = mlp_inj_sum[l_idx] / total_tok_hc
        astd = np.sqrt(np.maximum(0.0, attn_inj_sq[l_idx] / total_tok_hc - am * am))
        mstd = np.sqrt(np.maximum(0.0, mlp_inj_sq[l_idx] / total_tok_hc - mm * mm))
        hc_layer_summary.append({
            "layer": l_idx,
            "layer_type": "QSA" if (l_idx % 4 == 3) else "DeltaNet",
            "attn_inject_mean": am.tolist(),
            "attn_inject_std": astd.tolist(),
            "mlp_inject_mean": mm.tolist(),
            "mlp_inject_std": mstd.tolist(),
        })

    cka_summary = {}
    for l_idx in CKA_LAYERS:
        h4 = torch.cat(cka_buffers[l_idx], dim=0)  # (N_tok, 4, 2048)
        mat = np.ones((hc_count, hc_count), dtype=np.float64)
        for a in range(hc_count):
            for b in range(a + 1, hc_count):
                c = linear_cka(h4[:, a, :], h4[:, b, :])
                mat[a, b] = mat[b, a] = c
        off_diag = [mat[a, b] for a in range(hc_count) for b in range(a + 1, hc_count)]
        cka_summary[str(l_idx)] = {
            "matrix": mat.tolist(),
            "mean_off_diag_cka": float(np.mean(off_diag)),
            "min_off_diag_cka": float(np.min(off_diag)),
            "stream_norms": h4.norm(dim=-1).mean(dim=0).tolist(),
        }
        console.print(
            f"  HC Layer {l_idx:2d}: mean off-diag 4-stream CKA={np.mean(off_diag):.3f} "
            f"(min={np.min(off_diag):.3f}) | stream norms={[round(x, 1) for x in cka_summary[str(l_idx)]['stream_norms']]}"
        )

    # Summarize DeltaNet retention & write gate
    deltanet_summary = []
    for l_idx in deltanet_layers:
        alpha_h = dn_alpha_sum[l_idx] / total_tok_hc
        beta_h = dn_beta_sum[l_idx] / total_tok_hc
        deltanet_summary.append({
            "layer": l_idx,
            "pos_in_block": l_idx % 4,  # 0, 1, 2 before QSA at 3
            "alpha_mean": float(alpha_h.mean()),
            "alpha_min_head": float(alpha_h.min()),
            "alpha_max_head": float(alpha_h.max()),
            "alpha_p10": float(np.percentile(alpha_h, 10)),
            "alpha_p90": float(np.percentile(alpha_h, 90)),
            "beta_mean": float(beta_h.mean()),
            "beta_std_heads": float(beta_h.std()),
        })
    console.print(
        f"  Gated DeltaNet (30 layers): retention alpha mean={np.mean([x['alpha_mean'] for x in deltanet_summary]):.3f} "
        f"(head range {min(x['alpha_min_head'] for x in deltanet_summary):.3f}..{max(x['alpha_max_head'] for x in deltanet_summary):.3f}) | "
        f"write gate beta mean={np.mean([x['beta_mean'] for x in deltanet_summary]):.3f}"
    )

    # --- Part B: QSA Sparse Indexer (budget=2048) Retrieval Probe on ~2,750-token code repo ---
    qsa_prompt, needle_positions, total_qsa_toks = build_qsa_needle_prompt(tokenizer)
    needle_set = set(needle_positions)
    console.print(
        f"\n  Running QSA 2048-budget sparse indexer probe: total_tokens={total_qsa_toks} "
        f"(>2048 so ~{max(0, total_qsa_toks - 2048)} tokens MUST be pruned), needle span={needle_positions[0]}..{needle_positions[-1]}"
    )

    qsa_layers = [l for l in range(n_layers) if l % 4 == 3]
    qsa_selected: dict[int, np.ndarray] = {}

    qsa_hooks = []
    for l_idx in qsa_layers:
        def make_idx_hook(li: int):
            def _hook(_m, _i, out):
                # out shape: (1, S, budget + tail) -> inspect last query position [-1]
                qsa_selected[li] = out[0, -1].detach().cpu().numpy()
            return _hook
        qsa_hooks.append((model.model.layers[l_idx].self_attn.indexer, make_idx_hook(l_idx)))

    inp_qsa = tokenizer(qsa_prompt, return_tensors="pt").to("cuda:0")
    actual_len = int(inp_qsa["input_ids"].shape[1])
    with temporary_hooks(qsa_hooks):
        with torch.no_grad():
            out_qsa = model(**inp_qsa, use_cache=False)
    top_next = tokenizer.decode([out_qsa.logits[0, -1].argmax().item()])
    console.print(f"  QSA probe actual_len={actual_len} | top next token after 'Answer: ': {top_next!r}")

    sink_set = set(range(0, 32))
    recent_set = set(range(max(0, actual_len - 256), actual_len))
    filler_set = set(range(actual_len)) - needle_set - sink_set - recent_set

    qsa_summary = []
    for l_idx in qsa_layers:
        sel = set(int(x) for x in qsa_selected[l_idx] if x >= 0)
        needle_rec = len(sel & needle_set) / max(1, len(needle_set))
        sink_rec = len(sel & sink_set) / max(1, len(sink_set))
        recent_rec = len(sel & recent_set) / max(1, len(recent_set))
        filler_rec = len(sel & filler_set) / max(1, len(filler_set))
        qsa_summary.append({
            "layer": l_idx,
            "n_selected_unique": len(sel),
            "budget_fraction": len(sel) / max(1, actual_len),
            "needle_retention": float(needle_rec),
            "sink_retention": float(sink_rec),
            "recent_256_retention": float(recent_rec),
            "filler_retention": float(filler_rec),
        })
        console.print(
            f"  QSA L{l_idx:02d}: selected={len(sel)}/{actual_len} | "
            f"needle={needle_rec*100:5.1f}% | sink={sink_rec*100:5.1f}% | "
            f"recent256={recent_rec*100:5.1f}% | filler={filler_rec*100:5.1f}%"
        )

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hc_layer_summary": hc_layer_summary,
        "hc_cka_summary": cka_summary,
        "deltanet_summary": deltanet_summary,
        "qsa_probe": {
            "actual_len": actual_len,
            "needle_span": [needle_positions[0], needle_positions[-1]],
            "top_next_token": top_next,
            "layers": qsa_summary,
        },
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_json = EVAL_DIR / "exp3_4_hybrid_probe.json"
    out_json.write_text(json.dumps(result, indent=2))
    save_chart(result, REPO_ROOT / "reports" / "phase3_hybrid_probe.html")
    console.print(f"[bold green]Saved Experiment 3.4 -> {out_json}[/bold green]")
    return result


def save_chart(res: dict, out_html: Path) -> None:
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "4-Stream Hyper-Connection Pairwise Linear CKA Across Depth",
            "QSA Sparse Indexer (budget=2048): Needle vs Sink vs Filler Retention",
            "Gated DeltaNet State Retention α=exp(g) (Mean, P10, P90 Across 32 Heads)",
            "Dynamic Hyper-Connection Mean MLP Injection Weights (Streams 0..3)",
        ),
    )

    cka_ls = [int(k) for k in res["hc_cka_summary"]]
    fig.add_trace(
        go.Scatter(
            x=cka_ls,
            y=[res["hc_cka_summary"][str(l)]["mean_off_diag_cka"] for l in cka_ls],
            name="Mean off-diag 4-stream CKA",
            mode="lines+markers",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=cka_ls,
            y=[res["hc_cka_summary"][str(l)]["min_off_diag_cka"] for l in cka_ls],
            name="Min pairwise CKA",
            mode="lines+markers",
            line=dict(dash="dot"),
        ),
        row=1, col=1,
    )

    ql = res["qsa_probe"]["layers"]
    q_x = [f"L{x['layer']}" for x in ql]
    fig.add_trace(go.Bar(name="Needle Retention (%)", x=q_x, y=[x["needle_retention"] * 100 for x in ql], marker_color="#2ecc71"), row=1, col=2)
    fig.add_trace(go.Bar(name="Sink (0..31) (%)", x=q_x, y=[x["sink_retention"] * 100 for x in ql], marker_color="#3498db"), row=1, col=2)
    fig.add_trace(go.Bar(name="Middle Filler (%)", x=q_x, y=[x["filler_retention"] * 100 for x in ql], marker_color="#7f8c8d"), row=1, col=2)

    dn = res["deltanet_summary"]
    dn_x = [x["layer"] for x in dn]
    fig.add_trace(go.Scatter(x=dn_x, y=[x["alpha_p90"] for x in dn], name="DeltaNet α P90 (long-mem heads)", mode="lines+markers"), row=2, col=1)
    fig.add_trace(go.Scatter(x=dn_x, y=[x["alpha_mean"] for x in dn], name="DeltaNet α Mean", mode="lines+markers"), row=2, col=1)
    fig.add_trace(go.Scatter(x=dn_x, y=[x["alpha_p10"] for x in dn], name="DeltaNet α P10 (local heads)", mode="lines+markers"), row=2, col=1)

    hc = res["hc_layer_summary"]
    hc_x = [x["layer"] for x in hc]
    for s_i, col in enumerate(["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]):
        fig.add_trace(
            go.Scatter(x=hc_x, y=[x["mlp_inject_mean"][s_i] for x in hc], name=f"MLP inject Stream {s_i}", mode="lines", line=dict(color=col)),
            row=2, col=2,
        )

    fig.update_yaxes(title_text="Linear CKA", range=[0, 1.05], row=1, col=1)
    fig.update_yaxes(title_text="Retention (%)", range=[0, 108], row=1, col=2)
    fig.update_yaxes(title_text="Retention α = exp(g)", range=[0, 1.05], row=2, col=1)
    fig.update_yaxes(title_text="Mean Injection Weight", row=2, col=2)
    fig.update_layout(
        title="Qwen4-35B-A3B Hybrid Sequence Mixing & 4-Stream Hyper-Connection Probe",
        template="plotly_dark",
        barmode="group",
        height=820,
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")


if __name__ == "__main__":
    m, t = load_qwen4_fp8_for_inspection()
    run_hybrid_attention_probe(m, t)
