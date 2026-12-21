#!/usr/bin/env python3
"""Experiment 3.3: Layer-1 (`layers.1.ple`) Engram Causal Injection & In-Distribution Mean-Ablation.

Addresses Phase 2's OOD zero-ablation caveat directly in PyTorch by hooking `model.model.layers[1].ple`:
  1. Measures exact per-token Engram update norms across all 4 Hyper-Connection streams (0..3)
     and identifies which tokens/n-grams trigger the strongest vs weakest Engram injections.
  2. Computes the empirical corpus mean vector mu_PLE in R^8192 across diverse prompts.
  3. Compares full-vocabulary KL divergence and next-token probability shifts across 3 domains
     (factual_entities, python_code, math_reasoning) under:
       - Clean in-distribution MEAN-ablation (all tokens replaced by mu_PLE)
       - Extreme ZERO-ablation (all tokens replaced by 0)
       - Token-selective MEAN-ablation (ablating ONLY content/entity/identifier tokens vs syntax/stopwords!)
"""

from __future__ import annotations

import json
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

CORPUS_PROMPTS: dict[str, list[str]] = {
    "factual_entities": [
        "The Treaty of Westphalia was signed in 1648, ending the Thirty Years' War in Europe. The capital of Kazakhstan is Astana, and Mount Kilimanjaro rises in northeastern Tanzania.",
        "In the SI system, the speed of light in vacuum is 299792458 meters per second. Osmium has the highest natural density, while tungsten has chemical symbol W and atomic number 74.",
        "HTTP/3 runs over QUIC defined in RFC 9000, using TLS 1.3 encryption over UDP to eliminate TCP head-of-line blocking.",
    ],
    "python_code": [
        "import itertools\nfrom collections import defaultdict, deque\ndef bfs_shortest_path(graph: dict[int, list[int]], start: int, goal: int) -> list[int]:\n    q = deque([(start, [start])])\n    visited = {start}\n    while q:\n        node, path = q.popleft()\n        if node == goal:\n            return path\n",
        "def binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        elif nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        "WITH metrics AS (SELECT user_id, COUNT(*) AS n FROM events WHERE status = 'ok' GROUP BY 1) SELECT * FROM metrics WHERE n > 5 ORDER BY n DESC;",
    ],
    "math_reasoning": [
        "Since 2 is congruent to -1 modulo 3, we have 2^n = 1 (mod 3) for even n and 2^n = 2 (mod 3) for odd n. Because n^2 mod 3 is either 0 or 1, n^2 + 2^n is divisible by 3 iff n is odd and 3 does not divide n.",
        "By Cauchy-Schwarz inequality, |<u, v>|^2 <= ||u||^2 * ||v||^2, with equality if and only if u and v are linearly dependent vectors in an inner product space.",
        "Compute 17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391. The sum of the first 10 odd positive integers is 10^2 = 100.",
    ],
}

# Targeted factual/code/math completion probes: (domain, prompt, target_str)
TARGET_PROBES = [
    ("factual", "The Treaty of Westphalia was signed in the year", " 1648"),
    ("factual", "HTTP/3 runs over QUIC, which is specified in RFC", " 9000"),
    ("factual", "The chemical symbol for tungsten is", " W"),
    ("factual", "The deepest freshwater lake in the world is Lake", " Baikal"),
    ("code", "In Python, `from itertools import` is part of the standard", " library"),
    ("code", "In C++, `std::optional` is defined in the header `<", "optional"),
    ("code", "In SQL, to filter aggregated groups after `GROUP BY`, use the clause", " HAVING"),
    ("code", "In Python, `heapq.heappush` runs in O(log", " n"),
    ("math", "17 * 23 =", " 391"),
    ("math", "The sum of the first 10 positive odd integers is", " 100"),
    ("math", "The derivative of ln(x^3) with respect to x is 3/", "x"),
    ("math", "Euler's totient function phi(12) equals", " 4"),
]


def kl_div_full_vocab(logits_base: torch.Tensor, logits_abl: torch.Tensor) -> tuple[float, float]:
    """Return (mean_kl_nats, top1_agreement) over all sequence positions `(1, S, V)`."""
    lp = F.log_softmax(logits_base[0].float(), dim=-1)
    lq = F.log_softmax(logits_abl[0].float(), dim=-1)
    p = lp.exp()
    kl = (p * (lp - lq)).sum(dim=-1)  # (S,)
    top1_agree = (lp.argmax(dim=-1) == lq.argmax(dim=-1)).float().mean().item()
    return float(kl.mean().item()), float(top1_agree)


def is_syntax_or_stop(tok_str: str) -> bool:
    s = tok_str.strip().lower()
    if not s:
        return True
    if all(not ch.isalnum() for ch in s):
        return True
    stops = {
        "the", "a", "an", "in", "of", "to", "is", "are", "was", "were", "and", "or", "for",
        "if", "else", "elif", "while", "def", "return", "from", "import", "with", "as", "by",
        "on", "at", "that", "which", "this", "not", "be", "has", "have", "it", "we", "by",
    }
    return s in stops


def run_ple_engram_causal(model, tokenizer) -> dict:
    console.rule("[bold cyan]Experiment 3.3: Layer-1 (`layers.1.ple`) Engram Causal & Mean-Ablation[/bold cyan]")
    ple_mod = model.model.layers[1].ple
    hc_count = model.config.hc_count
    hidden = model.config.hidden_size

    # --- Pass 1: Collect corpus PLE outputs, stream norms, token rankings, and empirical mean mu_PLE ---
    all_ple_vecs: list[torch.Tensor] = []
    stream_norm_by_dom: dict[str, list[np.ndarray]] = {d: [] for d in CORPUS_PROMPTS}
    ratio_to_resid_by_dom: dict[str, list[float]] = {d: [] for d in CORPUS_PROMPTS}
    token_records: list[dict] = []
    base_logits_cache: dict[tuple[str, int], torch.Tensor] = {}

    captured: dict[str, torch.Tensor] = {}

    def capture_ple_hook(_mod, inp, out):
        # inp[0] is pre-PLE 4-stream hidden_states (1, S, 8192); out is PLE injection (1, S, 8192)
        captured["pre"] = inp[0].detach().float().cpu()
        captured["ple"] = out.detach().float().cpu()

    with temporary_hooks([(ple_mod, capture_ple_hook)]):
        for dom, prompts in CORPUS_PROMPTS.items():
            for p_idx, prompt in enumerate(prompts):
                inp = tokenizer(prompt, return_tensors="pt").to("cuda:0")
                with torch.no_grad():
                    out = model(**inp, use_cache=False)
                base_logits_cache[(dom, p_idx)] = out.logits.detach().cpu()

                pre = captured["pre"][0]  # (S, 8192)
                ple = captured["ple"][0]  # (S, 8192)
                all_ple_vecs.append(ple)

                ple_4 = ple.view(-1, hc_count, hidden)
                pre_4 = pre.view(-1, hc_count, hidden)
                s_norms = ple_4.norm(dim=-1).mean(dim=0).numpy()  # (4,)
                stream_norm_by_dom[dom].append(s_norms)
                ratio = float((ple.norm(dim=-1) / pre.norm(dim=-1).clamp_min(1e-6)).mean().item())
                ratio_to_resid_by_dom[dom].append(ratio)

                ids = inp["input_ids"][0].tolist()
                tok_norms = ple.norm(dim=-1).tolist()
                for pos in range(1, len(ids)):  # skip position 0 (no bigram context)
                    tstr = tokenizer.decode([ids[pos]])
                    token_records.append({
                        "domain": dom,
                        "token": tstr,
                        "norm": float(tok_norms[pos]),
                        "is_syntax_or_stop": is_syntax_or_stop(tstr),
                    })

    mu_ple = torch.cat(all_ple_vecs, dim=0).mean(dim=0)  # (8192,)
    mu_ple_gpu = mu_ple.to(device="cuda:0", dtype=torch.bfloat16).view(1, 1, -1)

    # Summarize stream norms and top/bottom tokens
    stream_summary = {
        dom: {
            "stream_norms": np.mean(stream_norm_by_dom[dom], axis=0).tolist(),
            "mean_ple_to_resid_ratio": float(np.mean(ratio_to_resid_by_dom[dom])),
        }
        for dom in CORPUS_PROMPTS
    }
    content_norms = [r["norm"] for r in token_records if not r["is_syntax_or_stop"]]
    syntax_norms = [r["norm"] for r in token_records if r["is_syntax_or_stop"]]
    top_tokens = sorted(token_records, key=lambda r: r["norm"], reverse=True)[:15]
    bot_tokens = sorted(token_records, key=lambda r: r["norm"])[:10]
    console.print(
        f"  Mean Engram injection norm: content/entity={np.mean(content_norms):.2f} vs "
        f"syntax/stop={np.mean(syntax_norms):.2f} | "
        f"4-stream norms (factual)={[round(x, 2) for x in stream_summary['factual_entities']['stream_norms']]}"
    )

    # --- Pass 2: Full-vocab KL under Mean-Ablation, Zero-Ablation, and Token-Selective Mean-Ablation ---
    ablation_summary: dict[str, dict] = {}
    for dom, prompts in CORPUS_PROMPTS.items():
        conds = ("mean_ablate_all", "zero_ablate_all", "mean_ablate_content_only", "mean_ablate_syntax_only")
        ablation_summary[dom] = {c: {"kls": [], "top1s": []} for c in conds}

        for p_idx, prompt in enumerate(prompts):
            inp = tokenizer(prompt, return_tensors="pt").to("cuda:0")
            ids = inp["input_ids"][0].tolist()
            syn_mask = torch.tensor(
                [is_syntax_or_stop(tokenizer.decode([tid])) for tid in ids],
                device="cuda:0",
                dtype=torch.bool,
            ).view(1, -1, 1)
            base_logits = base_logits_cache[(dom, p_idx)]

            for cond in conds:
                def make_ablate_hook(mode: str, smask: torch.Tensor):
                    def _hook(_mod, _inp, out):
                        if mode == "mean_ablate_all":
                            return mu_ple_gpu.expand_as(out)
                        if mode == "zero_ablate_all":
                            return torch.zeros_like(out)
                        if mode == "mean_ablate_content_only":
                            return torch.where(smask, out, mu_ple_gpu.expand_as(out))
                        if mode == "mean_ablate_syntax_only":
                            return torch.where(smask, mu_ple_gpu.expand_as(out), out)
                        return out
                    return _hook

                with temporary_hooks([(ple_mod, make_ablate_hook(cond, syn_mask))]):
                    with torch.no_grad():
                        abl_logits = model(**inp, use_cache=False).logits.detach().cpu()
                kl, top1 = kl_div_full_vocab(base_logits, abl_logits)
                ablation_summary[dom][cond]["kls"].append(kl)
                ablation_summary[dom][cond]["top1s"].append(top1)

        for cond in conds:
            ablation_summary[dom][cond] = {
                "mean_kl_nats": float(np.mean(ablation_summary[dom][cond]["kls"])),
                "mean_top1_agree_pct": float(np.mean(ablation_summary[dom][cond]["top1s"]) * 100.0),
            }
        console.print(
            f"  [{dom:16s}] Mean-Ablate KL={ablation_summary[dom]['mean_ablate_all']['mean_kl_nats']:.3f} "
            f"(top1={ablation_summary[dom]['mean_ablate_all']['mean_top1_agree_pct']:.1f}%) | "
            f"Zero-Ablate KL={ablation_summary[dom]['zero_ablate_all']['mean_kl_nats']:.3f} | "
            f"Content-Only KL={ablation_summary[dom]['mean_ablate_content_only']['mean_kl_nats']:.3f} vs "
            f"Syntax-Only KL={ablation_summary[dom]['mean_ablate_syntax_only']['mean_kl_nats']:.3f}"
        )

    # --- Pass 3: Targeted Next-Token Probability Shift Under Mean-Ablation ---
    probe_rows = []
    for cat, prompt, target_str in TARGET_PROBES:
        inp = tokenizer(prompt, return_tensors="pt").to("cuda:0")
        t_ids = tokenizer.encode(target_str, add_special_tokens=False)
        target_id = t_ids[0]
        with torch.no_grad():
            base_p = float(F.softmax(model(**inp, use_cache=False).logits[0, -1].float(), dim=-1)[target_id].item())
        with temporary_hooks([(ple_mod, lambda _m, _i, out: mu_ple_gpu.expand_as(out))]):
            with torch.no_grad():
                mean_p = float(F.softmax(model(**inp, use_cache=False).logits[0, -1].float(), dim=-1)[target_id].item())
        with temporary_hooks([(ple_mod, lambda _m, _i, out: torch.zeros_like(out))]):
            with torch.no_grad():
                zero_p = float(F.softmax(model(**inp, use_cache=False).logits[0, -1].float(), dim=-1)[target_id].item())
        probe_rows.append({
            "category": cat,
            "prompt": prompt,
            "target_token": tokenizer.decode([target_id]),
            "p_base": base_p,
            "p_mean_ablate": mean_p,
            "p_zero_ablate": zero_p,
            "drop_mean": base_p - mean_p,
        })

    for cat in ("factual", "code", "math"):
        sub = [r for r in probe_rows if r["category"] == cat]
        console.print(
            f"  Target Probe [{cat:7s}]: base P={np.mean([r['p_base'] for r in sub]):.3f} -> "
            f"mean-ablate P={np.mean([r['p_mean_ablate'] for r in sub]):.3f} -> "
            f"zero-ablate P={np.mean([r['p_zero_ablate'] for r in sub]):.3f}"
        )

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stream_summary": stream_summary,
        "content_vs_syntax_norm": {
            "content_mean_norm": float(np.mean(content_norms)),
            "syntax_mean_norm": float(np.mean(syntax_norms)),
        },
        "top_engram_tokens": top_tokens,
        "bottom_engram_tokens": bot_tokens,
        "ablation_summary": ablation_summary,
        "target_probes": probe_rows,
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_json = EVAL_DIR / "exp3_3_ple_engram_causal.json"
    out_json.write_text(json.dumps(result, indent=2))
    save_chart(result, REPO_ROOT / "reports" / "phase3_engram_causal.html")
    console.print(f"[bold green]Saved Experiment 3.3 -> {out_json}[/bold green]")
    return result


def save_chart(res: dict, out_html: Path) -> None:
    domains = list(res["ablation_summary"].keys())
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Full-Vocab KL Divergence Under Layer-1 PLE Causal Ablations",
            "Target Next-Token Probability: Intact vs Mean-Ablate vs Zero-Ablate",
        ),
    )
    conds = [
        ("mean_ablate_all", "Mean-Ablate All (in-dist)", "#f39c12"),
        ("zero_ablate_all", "Zero-Ablate All (OOD)", "#e74c3c"),
        ("mean_ablate_content_only", "Mean-Ablate Content/Entity Only", "#9b59b6"),
        ("mean_ablate_syntax_only", "Mean-Ablate Syntax/Stop Only", "#3498db"),
    ]
    for key, label, color in conds:
        fig.add_trace(
            go.Bar(name=label, x=domains, y=[res["ablation_summary"][d][key]["mean_kl_nats"] for d in domains], marker_color=color),
            row=1, col=1,
        )

    cats = ["factual", "code", "math"]
    for label, field, color in [
        ("Intact PLE", "p_base", "#2ecc71"),
        ("Mean-Ablate PLE", "p_mean_ablate", "#f39c12"),
        ("Zero-Ablate PLE", "p_zero_ablate", "#e74c3c"),
    ]:
        ys = [float(np.mean([r[field] for r in res["target_probes"] if r["category"] == c])) for c in cats]
        fig.add_trace(go.Bar(name=label, x=cats, y=ys, marker_color=color), row=1, col=2)

    fig.update_yaxes(title_text="Mean KL Divergence (nats)", row=1, col=1)
    fig.update_yaxes(title_text="Mean Target Token Probability", range=[0, 1.05], row=1, col=2)
    fig.update_layout(
        title="Qwen4-35B-A3B Layer-1 (`layers.1.ple`) Engram Causal Mean-Ablation vs Zero-Ablation",
        template="plotly_dark",
        barmode="group",
        height=520,
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")


if __name__ == "__main__":
    m, t = load_qwen4_fp8_for_inspection()
    run_ple_engram_causal(m, t)
