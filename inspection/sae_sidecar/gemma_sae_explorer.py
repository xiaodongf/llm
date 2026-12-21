#!/usr/bin/env python3
"""Experiment 3.6A (Layer-4 Sidecar): Gemma-3-4B-IT + Gemma Scope 2 JumpReLU SAE Explorer.

Run inside the isolated `.venv-sae` environment (`make inspect-sae`):
  - `--offline-verify`: verifies cached Gemma Scope 2 16k JumpReLU SAEs & 34-layer affine
    transcoders in /mnt/data2/llm-store/hf_cache even if gated google/gemma-3-4b-it is not yet
    downloaded.
  - Default mode (when google/gemma-3-4b-it is cached): evaluates all 4 cached `resid_post`
    16k medium-L0 JumpReLU SAEs (layers 9, 17, 22, 29) across coding, SQL, tool-JSON, and
    factual prompts, measures non-BOS L0 sparsity, variance explained (R^2), cosine fidelity,
    live Layer-17 SAE-patch causal KL divergence, and extracts domain-selective monosemantic features.
"""

from __future__ import annotations

import argparse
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
from safetensors.torch import load_file  # noqa: E402

console = Console()
EVAL_DIR = Path(_VAULT) / "eval_logs"
SCOPE_REPO = "google/gemma-scope-2-4b-it"
SCOPE_REV = "3e94b68be95290aada5b7525cf431d3040f81bb1"
GEMMA_REPO = "google/gemma-3-4b-it"
GEMMA_REV = "093f9f388b31de276ce2de164bdc2081324b9767"
SAE_LAYERS = [9, 17, 22, 29]

DOMAIN_PROMPTS: dict[str, list[str]] = {
    "python_code": [
        "def binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid",
        "from collections import defaultdict, deque\ndef topo_sort(graph: dict[str, list[str]]) -> list[str]:\n    indeg = defaultdict(int)\n    q = deque()",
    ],
    "sql_queries": [
        "SELECT u.user_id, COUNT(o.order_id) AS n_orders, SUM(o.amount) AS total_usd\nFROM users u\nJOIN orders o ON u.user_id = o.user_id\nGROUP BY u.user_id\nHAVING COUNT(o.order_id) >= 5\nORDER BY total_usd DESC;",
        "WITH ranked AS (\n  SELECT dept, emp_id, salary, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY salary DESC) AS rn\n  FROM employees\n)\nSELECT dept, emp_id, salary FROM ranked WHERE rn <= 3;",
    ],
    "tool_call_json": [
        '{"tool": "read_file", "arguments": {"path": "/workspace/src/router.py", "start_line": 1, "end_line": 120}}',
        '{"name": "run_pytest", "parameters": {"test_path": "tests/test_cache.py", "verbose": true, "maxfail": 1}}',
    ],
    "factual_history": [
        "The Treaty of Westphalia was signed in 1648 in Munster and Osnabruck, ending the Thirty Years' War in Europe.",
        "Astana became the capital of Kazakhstan in 1997, replacing Almaty, while Canberra has served as the capital of Australia since 1913.",
    ],
}


def resolve_scope_snapshot() -> Path:
    hub = Path(os.environ["HF_HUB_CACHE"])
    snap = hub / "models--google--gemma-scope-2-4b-it" / "snapshots" / SCOPE_REV
    if not snap.exists():
        raise FileNotFoundError(f"Gemma Scope 2 snapshot not found at {snap}; run `make download-all`.")
    return snap


def resolve_gemma3_snapshot() -> Path | None:
    hub = Path(os.environ["HF_HUB_CACHE"])
    snap = hub / "models--google--gemma-3-4b-it" / "snapshots" / GEMMA_REV
    if snap.exists() and any(snap.glob("*.safetensors")):
        return snap
    return None


def verify_offline() -> dict:
    snap = resolve_scope_snapshot()
    resid_saes = sorted(snap.glob("resid_post/*_width_16k_l0_medium/params.safetensors"))
    transcoders = sorted(snap.glob("transcoder_all/*_width_16k_l0_small_affine/params.safetensors"))

    sample_stats = {}
    if resid_saes:
        t = load_file(str(resid_saes[0]), device="cpu")
        sample_stats["resid_sae_sample"] = {
            "path": str(resid_saes[0].relative_to(snap)),
            "tensors": {k: list(v.shape) for k, v in t.items()},
            "threshold_mean": float(t["threshold"].float().mean().item()) if "threshold" in t else None,
        }
    if transcoders:
        t = load_file(str(transcoders[0]), device="cpu")
        sample_stats["transcoder_sample"] = {
            "path": str(transcoders[0].relative_to(snap)),
            "tensors": {k: list(v.shape) for k, v in t.items()},
        }

    gemma_snap = resolve_gemma3_snapshot()
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "VERIFIED_OFFLINE",
        "n_resid_saes": len(resid_saes),
        "n_transcoders": len(transcoders),
        "sample_stats": sample_stats,
        "gemma3_cached": gemma_snap is not None,
        "gemma3_status": (
            f"READY ({gemma_snap})"
            if gemma_snap
            else "PENDING LICENSE ACCEPT at https://huggingface.co/google/gemma-3-4b-it -> then run `make download-gemma && make inspect-sae`"
        ),
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "exp3_6_sae_sidecar_status.json").write_text(json.dumps(info, indent=2))
    console.print(
        f"[bold green]Gemma Scope 2 offline check PASSED:[/bold green] "
        f"{len(resid_saes)} resid_post 16k SAEs + {len(transcoders)} all-layer 16k affine transcoders verified."
    )
    console.print(f"  Gemma-3-4B-IT status: {info['gemma3_status']}")
    return info


def load_gemma3_local(gemma_snap: Path):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(str(gemma_snap), local_files_only=True)
    tok = AutoTokenizer.from_pretrained(str(gemma_snap), local_files_only=True)
    archs = getattr(cfg, "architectures", []) or []
    if "Gemma3ForConditionalGeneration" in archs:
        from transformers import Gemma3ForConditionalGeneration

        model = Gemma3ForConditionalGeneration.from_pretrained(
            str(gemma_snap), dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(gemma_snap), dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
        )
    model.eval()
    return model, tok


def run_live_sae_explorer() -> int:
    info = verify_offline()
    gemma_snap = resolve_gemma3_snapshot()
    if gemma_snap is None:
        console.print("[yellow]Skipping live Gemma-3-4B-IT SAE forward pass until license is accepted & weights downloaded.[/yellow]")
        return 0

    console.rule("[bold cyan]Experiment 3.6A: Live Gemma-3-4B-IT + Gemma Scope 2 JumpReLU SAE Explorer[/bold cyan]")
    model, tok = load_gemma3_local(gemma_snap)
    layers = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers

    # Load all 4 resid_post 16k medium SAEs to GPU
    snap = resolve_scope_snapshot()
    saes: dict[int, dict[str, torch.Tensor]] = {}
    for layer_idx in SAE_LAYERS:
        sae_path = snap / "resid_post" / f"layer_{layer_idx}_width_16k_l0_medium" / "params.safetensors"
        p = load_file(str(sae_path), device="cuda:0")
        saes[layer_idx] = {k: v.float() for k, v in p.items()}
    console.print(f"Loaded {len(saes)} Gemma Scope 2 16k JumpReLU SAEs (layers {SAE_LAYERS}) onto GPU.")

    # Capture residual outputs at all 4 layers simultaneously
    captured: dict[int, torch.Tensor] = {}
    handles = []
    for lidx in SAE_LAYERS:
        def _make_hook(li: int):
            def _hook(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                captured[li] = t.detach().float()
            return _hook
        handles.append(layers[lidx].register_forward_hook(_make_hook(lidx)))

    domains = list(DOMAIN_PROMPTS.keys())
    d_sae = saes[SAE_LAYERS[0]]["b_enc"].shape[0]

    # Accumulators per layer & domain
    layer_metrics: dict[int, dict[str, list[float]]] = {
        lidx: {"l0": [], "r2": [], "cos": []} for lidx in SAE_LAYERS
    }
    dom_feat_sum: dict[int, dict[str, torch.Tensor]] = {
        lidx: {d: torch.zeros(d_sae, dtype=torch.float64) for d in domains} for lidx in SAE_LAYERS
    }
    dom_tok_count: dict[str, int] = {d: 0 for d in domains}
    # Keep per-token activations for Layer 17 & 22 to label top triggering tokens
    token_records: dict[int, list[tuple[str, str, torch.Tensor]]] = {lidx: [] for lidx in SAE_LAYERS}
    prompt_logits_clean: list[tuple[str, dict, torch.Tensor]] = []

    try:
        for dom, plist in DOMAIN_PROMPTS.items():
            for prompt in plist:
                captured.clear()
                inp = tok(prompt, return_tensors="pt").to("cuda:0")
                with torch.no_grad():
                    out = model(**inp, use_cache=False)
                prompt_logits_clean.append((dom, inp, out.logits[0].detach().float().cpu()))
                toks = [tok.decode([i]) for i in inp["input_ids"][0].tolist()]
                # Non-BOS positions
                dom_tok_count[dom] += max(0, len(toks) - 1)

                for lidx in SAE_LAYERS:
                    h = captured[lidx][0, 1:, :]  # exclude BOS at index 0
                    sae = saes[lidx]
                    pre_acts = h @ sae["w_enc"] + sae["b_enc"]
                    acts = torch.where(pre_acts > sae["threshold"], pre_acts, torch.zeros_like(pre_acts))
                    recon = acts @ sae["w_dec"] + sae["b_dec"]

                    l0 = float((acts > 0).float().sum(dim=-1).mean().item())
                    sse = (h - recon).pow(2).sum()
                    sst = (h - h.mean(dim=0, keepdim=True)).pow(2).sum().clamp_min(1e-9)
                    r2 = float((1.0 - sse / sst).item())
                    cos = float(F.cosine_similarity(h, recon, dim=-1).mean().item())
                    layer_metrics[lidx]["l0"].append(l0)
                    layer_metrics[lidx]["r2"].append(r2)
                    layer_metrics[lidx]["cos"].append(cos)

                    acts_cpu = acts.cpu()
                    dom_feat_sum[lidx][dom] += acts_cpu.sum(dim=0).double()
                    for pos_i, tok_str in enumerate(toks[1:]):
                        token_records[lidx].append((dom, tok_str, acts_cpu[pos_i]))
    finally:
        for hdl in handles:
            hdl.remove()

    # Live causal SAE-patch fidelity at Layer 17 (replace non-BOS residual with sparse SAE reconstruction)
    sae17 = saes[17]
    patch_kls: list[float] = []
    patch_top1_matches: list[float] = []

    def _patch_l17(_m, _i, out):
        t = out[0] if isinstance(out, tuple) else out
        h = t[0, 1:, :].float()
        pre = h @ sae17["w_enc"] + sae17["b_enc"]
        acts = torch.where(pre > sae17["threshold"], pre, torch.zeros_like(pre))
        recon = (acts @ sae17["w_dec"] + sae17["b_dec"]).to(t.dtype)
        t_new = t.clone()
        t_new[0, 1:, :] = recon
        return (t_new,) + out[1:] if isinstance(out, tuple) else t_new

    patch_handle = layers[17].register_forward_hook(_patch_l17)
    try:
        for _dom, inp, clean_logits in prompt_logits_clean:
            with torch.no_grad():
                patched_logits = model(**inp, use_cache=False).logits[0].detach().float().cpu()
            # Measure on non-BOS positions (1..S-1)
            p_clean = F.softmax(clean_logits[1:], dim=-1)
            log_p_clean = F.log_softmax(clean_logits[1:], dim=-1)
            log_p_patch = F.log_softmax(patched_logits[1:], dim=-1)
            kl = (p_clean * (log_p_clean - log_p_patch)).sum(dim=-1).mean().item()
            top1 = (clean_logits[1:].argmax(dim=-1) == patched_logits[1:].argmax(dim=-1)).float().mean().item()
            patch_kls.append(float(kl))
            patch_top1_matches.append(float(top1))
    finally:
        patch_handle.remove()

    # Summarize per-layer metrics & top domain-selective monosemantic features
    layer_summary = []
    for lidx in SAE_LAYERS:
        m = layer_metrics[lidx]
        mean_l0 = sum(m["l0"]) / len(m["l0"])
        mean_r2 = sum(m["r2"]) / len(m["r2"])
        mean_cos = sum(m["cos"]) / len(m["cos"])
        console.print(f"  Layer {lidx:2d} (16k JumpReLU): L0={mean_l0:5.1f} | R^2={mean_r2*100:5.1f}% | Cos={mean_cos:.4f}")

        # Mean activation matrix: (n_domains, d_sae)
        dom_means = torch.stack([dom_feat_sum[lidx][d] / max(1, dom_tok_count[d]) for d in domains], dim=0)
        total_across = dom_means.sum(dim=0).clamp_min(1e-9)
        specificity = dom_means / total_across.unsqueeze(0)

        top_by_domain = {}
        for di, dom in enumerate(domains):
            # Score balances activation magnitude and domain exclusivity
            score = dom_means[di] * (specificity[di] ** 2)
            vals, idxs = torch.topk(score, k=5)
            feats = []
            for fid in idxs.tolist():
                # Top triggering tokens for this feature across all recorded tokens
                tok_acts = [(act_vec[fid].item(), t_dom, t_str) for t_dom, t_str, act_vec in token_records[lidx] if act_vec[fid].item() > 0]
                tok_acts.sort(reverse=True)
                feats.append({
                    "feature_id": int(fid),
                    "domain_mean_act": round(float(dom_means[di, fid].item()), 2),
                    "specificity": round(float(specificity[di, fid].item()), 3),
                    "domain_profile": {d: round(float(dom_means[j, fid].item()), 2) for j, d in enumerate(domains)},
                    "top_tokens": [(t_str, round(v, 1)) for v, _td, t_str in tok_acts[:5]],
                })
            top_by_domain[dom] = feats

        layer_summary.append({
            "layer": lidx,
            "mean_l0": round(mean_l0, 2),
            "mean_r2": round(mean_r2, 4),
            "mean_cosine": round(mean_cos, 4),
            "top_domain_features": top_by_domain,
        })

    l17_patch_kl = sum(patch_kls) / len(patch_kls)
    l17_patch_top1 = sum(patch_top1_matches) / len(patch_top1_matches)
    console.print(
        f"  [bold green]Layer-17 Live SAE Reconstruction Patch:[/bold green] "
        f"Mean KL={l17_patch_kl:.3f} nats | Top-1 Agreement={l17_patch_top1*100:.1f}%"
    )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_repo": GEMMA_REPO,
        "model_revision": GEMMA_REV,
        "scope_repo": SCOPE_REPO,
        "scope_revision": SCOPE_REV,
        "domains": domains,
        "domain_token_counts": dom_tok_count,
        "layer_summary": layer_summary,
        "layer17_causal_patch": {
            "mean_kl_nats": round(l17_patch_kl, 4),
            "mean_top1_agree_pct": round(l17_patch_top1 * 100.0, 2),
            "per_prompt_kl": [round(x, 4) for x in patch_kls],
        },
    }
    out_json = EVAL_DIR / "exp3_6a_gemma_sae.json"
    out_json.write_text(json.dumps(payload, indent=2))

    info["status"] = "COMPLETED_LIVE"
    info["gemma3_status"] = f"VERIFIED_LIVE (Gemma-3-4B-IT@{GEMMA_REV[:8]} + 4 SAEs + L17 patch KL={l17_patch_kl:.3f} nats)"
    (EVAL_DIR / "exp3_6_sae_sidecar_status.json").write_text(json.dumps(info, indent=2))
    console.print(f"[bold green]Saved live Gemma Scope 2 SAE analysis -> {out_json}[/bold green]")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline-verify", action="store_true")
    args = parser.parse_args()
    if args.offline_verify:
        verify_offline()
        return 0
    return run_live_sae_explorer()


if __name__ == "__main__":
    sys.exit(main())
