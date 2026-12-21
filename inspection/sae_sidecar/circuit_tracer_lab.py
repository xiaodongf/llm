#!/usr/bin/env python3
"""Experiment 3.6B (Layer-4 Sidecar): Anthropic `circuit-tracer` Attribution Graphs on Gemma-3-4B-IT.

Runs inside `.venv-sae` completely offline against:
  - `google/gemma-3-4b-it@093f9f388b31de276ce2de164bdc2081324b9767`
  - `google/gemma-scope-2-4b-it@3e94b68be95290aada5b7525cf431d3040f81bb1` (34 all-layer 16k `small_affine` transcoders)

Builds feature attribution graphs across all 34 layers, prunes to the minimal circuit explaining
80% of logit influence, and runs live causal feature-clamping interventions (`ablate_top5`,
`ablate_top15`, `amplify_top5`, and `control_random15`) to verify causal specificity.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(REPO_ROOT / ".env")
_VAULT = os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store")
os.environ.setdefault("HF_HOME", f"{_VAULT}/hf_cache")
os.environ.setdefault("HF_HUB_CACHE", f"{os.environ['HF_HOME']}/hub")
_DEFAULT_TOK = Path.home() / ".cache" / "huggingface" / "token"
if not os.environ.get("HF_TOKEN_PATH") and _DEFAULT_TOK.exists():
    os.environ["HF_TOKEN_PATH"] = str(_DEFAULT_TOK)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from rich.console import Console  # noqa: E402

console = Console()
EVAL_DIR = Path(_VAULT) / "eval_logs"
ACT_DIR = Path(_VAULT) / "activations" / "circuit_tracer"
GEMMA_REV = "093f9f388b31de276ce2de164bdc2081324b9767"
SCOPE_REV = "3e94b68be95290aada5b7525cf431d3040f81bb1"

CIRCUIT_PROMPTS = [
    ("sql_having", "In SQL, to filter aggregated groups after GROUP BY, use the keyword `"),
    ("capital_astana", "The capital of Kazakhstan is"),
    ("python_except", "In Python, to catch an error raised inside a try block, use the keyword `"),
]


def _eval_target(logits: torch.Tensor, target_id: int, tok) -> dict:
    last = logits[0, -1].float()
    probs = F.softmax(last, dim=-1)
    top1_id = int(last.argmax().item())
    return {
        "target_prob": round(float(probs[target_id].item()), 5),
        "target_logit": round(float(last[target_id].item()), 3),
        "top1_token": tok.decode([top1_id]),
        "top1_prob": round(float(probs[top1_id].item()), 5),
    }


def main() -> int:
    hub = Path(os.environ["HF_HUB_CACHE"])
    gemma_snap = hub / "models--google--gemma-3-4b-it" / "snapshots" / GEMMA_REV
    scope_snap = hub / "models--google--gemma-scope-2-4b-it" / "snapshots" / SCOPE_REV
    if not (gemma_snap.exists() and any(gemma_snap.glob("*.safetensors"))):
        console.print(
            "[yellow]google/gemma-3-4b-it not yet cached.[/yellow]\n"
            "  1. Accept license at: https://huggingface.co/google/gemma-3-4b-it\n"
            "  2. Run: make download-gemma && make inspect-sae"
        )
        return 0

    from circuit_tracer import ReplacementModel, attribute
    from circuit_tracer.graph import compute_node_influence, prune_graph
    from circuit_tracer.transcoder.single_layer_transcoder import load_transcoder_set

    console.rule("[bold cyan]Experiment 3.6B: Anthropic circuit-tracer Attribution Graphs (Gemma-3-4B-IT)[/bold cyan]")
    ACT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Load all 34 locally cached Gemma Scope 2 16k small_affine transcoders offline
    transcoder_paths = {}
    for layer in range(34):
        p = scope_snap / "transcoder_all" / f"layer_{layer}_width_16k_l0_small_affine" / "params.safetensors"
        if not p.exists():
            raise FileNotFoundError(f"Missing cached transcoder for layer {layer}: {p}")
        transcoder_paths[layer] = str(p)

    console.print("Loading 34 all-layer Gemma Scope 2 16k affine transcoders from local cache...")
    device = torch.device("cuda:0")
    transcoders = load_transcoder_set(
        transcoder_paths=transcoder_paths,
        scan_name=f"google/gemma-scope-2-4b-it//transcoder_all_16k_small_affine@{SCOPE_REV[:8]}",
        feature_input_hook="mlp.hook_in",
        feature_output_hook="hook_mlp_out",
        special_load_fn="gemma-scope-2",
        device=device,
        dtype=torch.bfloat16,
        lazy_encoder=False,
        lazy_decoder=False,
    )

    console.print("Loading Gemma-3-4B-IT NNSight ReplacementModel from local snapshot...")
    rm = ReplacementModel.from_pretrained_and_transcoders(
        model_name=str(gemma_snap),
        transcoders=transcoders,
        backend="nnsight",
        device=device,
        dtype=torch.bfloat16,
    )
    tok = rm.tokenizer

    summaries = []
    for name, prompt in CIRCUIT_PROMPTS:
        console.print(f"\n[bold cyan]Tracing attribution graph [{name}]:[/bold cyan] {prompt!r}")
        graph = attribute(
            prompt=prompt,
            model=rm,
            max_n_logits=5,
            desired_logit_prob=0.9,
            batch_size=128,
            max_feature_nodes=2048,
            offload="cpu",
            verbose=False,
        )
        pt_out = ACT_DIR / f"graph_{name}.pt"
        graph.to_pt(str(pt_out))

        # Prune graph to 80% node influence / 98% edge influence
        prune_res = prune_graph(graph, node_threshold=0.8, edge_threshold=0.98)
        n_sel = len(graph.selected_features)
        n_logits = len(graph.logit_targets)
        adj = graph.adjacency_matrix.float().cpu()

        # Total circuit influence specifically on the top-1 target logit
        top1_weights = torch.zeros(adj.shape[0], dtype=torch.float32)
        top1_weights[-n_logits] = 1.0
        node_inf = compute_node_influence(adj, top1_weights)[:n_sel]
        direct_eff = adj[-n_logits, :n_sel]

        # Selected feature metadata: (layer, pos, feat_idx) and aligned activations
        sel_coords = graph.active_features[graph.selected_features].cpu()  # (n_sel, 3)
        sel_acts = graph.activation_values[graph.selected_features].float().cpu()  # (n_sel,)
        in_toks = [tok.decode([int(i)]) for i in graph.input_tokens.tolist()]

        # Layer-wise attributed influence mass across all 34 layers
        layer_influence = [0.0] * 34
        layer_pruned_counts = [0] * 34
        pruned_feat_mask = prune_res.node_mask[:n_sel].cpu()
        for idx in range(n_sel):
            ly = int(sel_coords[idx, 0].item())
            layer_influence[ly] += float(node_inf[idx].item())
            if bool(pruned_feat_mask[idx].item()):
                layer_pruned_counts[ly] += 1

        # Rank positive semantic contributors (pos >= 2 skips BOS & sentence-start sink)
        # by exact signed direct logit attribution to the top-1 target token.
        cand_indices = [
            i for i in range(n_sel)
            if int(sel_coords[i, 1].item()) >= 2 and float(direct_eff[i].item()) > 0.0
        ]
        cand_indices.sort(key=lambda i: float(direct_eff[i].item()), reverse=True)
        if len(cand_indices) < 15:
            extra = [
                i for i in range(n_sel)
                if int(sel_coords[i, 1].item()) >= 1 and i not in cand_indices and float(direct_eff[i].item()) > 0.0
            ]
            extra.sort(key=lambda i: float(direct_eff[i].item()), reverse=True)
            cand_indices.extend(extra)

        top_features = []
        for i in cand_indices[:15]:
            ly, pos, fid = [int(x) for x in sel_coords[i].tolist()]
            top_features.append({
                "layer": ly,
                "pos": pos,
                "token": in_toks[pos] if pos < len(in_toks) else "",
                "feature_id": fid,
                "activation": round(float(sel_acts[i].item()), 3),
                "total_influence": round(float(node_inf[i].item()), 5),
                "direct_logit_effect": round(float(direct_eff[i].item()), 4),
            })

        # Low-influence control features (same semantic span pos >= 2) for causal specificity
        low_cands = [i for i in range(n_sel) if int(sel_coords[i, 1].item()) >= 2 and i not in cand_indices[:30]]
        low_cands.sort(key=lambda i: abs(float(direct_eff[i].item())) + abs(float(node_inf[i].item())))
        ctrl_indices = low_cands[:15]

        # Run live causal feature-clamping interventions
        target_id = int(graph.logit_targets[0].vocab_idx)
        target_tok_str = tok.decode([target_id])

        base_logits, _ = rm.feature_intervention(prompt, [], freeze_attention=True, return_activations=False)
        base_eval = _eval_target(base_logits, target_id, tok)

        iv_ablate_top5 = [(f["layer"], f["pos"], f["feature_id"], 0.0) for f in top_features[:5]]
        iv_ablate_top15 = [(f["layer"], f["pos"], f["feature_id"], 0.0) for f in top_features[:15]]
        iv_amplify_top5 = [(f["layer"], f["pos"], f["feature_id"], float(f["activation"] * 1.5)) for f in top_features[:5]]
        iv_ctrl_15 = [
            (int(sel_coords[i, 0].item()), int(sel_coords[i, 1].item()), int(sel_coords[i, 2].item()), 0.0)
            for i in ctrl_indices
        ]

        interventions_out = {"baseline": base_eval}
        for iv_name, iv_list in [
            ("ablate_top5", iv_ablate_top5),
            ("ablate_top15", iv_ablate_top15),
            ("amplify_top5", iv_amplify_top5),
            ("control_low15", iv_ctrl_15),
        ]:
            iv_logits, _ = rm.feature_intervention(prompt, iv_list, freeze_attention=True, return_activations=False)
            interventions_out[iv_name] = _eval_target(iv_logits, target_id, tok)

        console.print(
            f"  Top-1 target={target_tok_str!r} | Pruned circuit: {int(pruned_feat_mask.sum().item())}/{n_sel} feats | "
            f"Base P={base_eval['target_prob']:.3f} -> Ablate5={interventions_out['ablate_top5']['target_prob']:.3f}, "
            f"Ablate15={interventions_out['ablate_top15']['target_prob']:.3f}, "
            f"Amp5={interventions_out['amplify_top5']['target_prob']:.3f}, "
            f"CtrlLow15={interventions_out['control_low15']['target_prob']:.3f}"
        )

        summaries.append({
            "name": name,
            "prompt": prompt,
            "graph_path": str(pt_out),
            "n_tokens": len(in_toks),
            "n_active_features": int(len(graph.active_features)),
            "n_selected_features": int(n_sel),
            "n_pruned_features_80pct": int(pruned_feat_mask.sum().item()),
            "n_pruned_edges_98pct": int(prune_res.edge_mask.sum().item()),
            "target_token": target_tok_str,
            "target_token_id": target_id,
            "top_logit_targets": [
                {"token": tok.decode([int(t.vocab_idx)]), "prob": round(float(p.item()), 4)}
                for t, p in zip(graph.logit_targets, graph.logit_probabilities)
            ],
            "layer_influence": [round(x, 5) for x in layer_influence],
            "layer_pruned_counts": layer_pruned_counts,
            "top_attributed_features": top_features[:10],
            "causal_interventions": interventions_out,
        })

    out_json = EVAL_DIR / "exp3_6b_circuit_tracer.json"
    out_json.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_repo": "google/gemma-3-4b-it",
                "model_revision": GEMMA_REV,
                "scope_repo": "google/gemma-scope-2-4b-it",
                "scope_revision": SCOPE_REV,
                "graphs": summaries,
            },
            indent=2,
        )
    )
    console.print(f"\n[bold green]Saved circuit-tracer graphs & causal clamping validation -> {out_json}[/bold green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
