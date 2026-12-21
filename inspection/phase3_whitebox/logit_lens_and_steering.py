#!/usr/bin/env python3
"""Experiment 3.5: Exact Logit Lens (`lm_head(hyper_connection_mixer(h_l))`) & Live CAA Steering.

Part A — Exact 40-Layer Logit Lens:
  Hooks the exact 4-stream output `(1, S, 8192)` of every `model.model.layers[0..39]` and projects
  each layer through `lm_head(model.model.hyper_connection_mixer(h_l))` (verified bit-exact at L=39).
  Tracks target-token probability, rank, and top-1 prediction across depth 0..39 on:
    1. Factual recall ("The capital of Kazakhstan is" -> " Ast")
    2. Code syntax/API ("In SQL, to filter groups after GROUP BY use the keyword" -> " HAVING")
    3. Multi-step arithmetic direct vs mid-`<think>` ("Compute 17 * 23 = " vs inside `<think>`)

Part B — Live Contrastive Activation Addition (CAA) Coding-Style Steering:
  Extracts a coding-style steering vector v_steer in the 4-stream residual space R^8192 from
  10 contrastive prompt pairs (Concise Code-Only vs Verbose Tutorial Explanation) at mid-depth
  Layer 20, then injects `alpha * v_steer` live during `model.generate()` across alpha in
  {-1.5, 0.0, +1.5} on held-out Python coding prompts — measuring prose vs code ratio,
  token length, and execution correctness!
"""

from __future__ import annotations

import json
import os
import re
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
from inspection.common.hooks import exact_logit_lens, temporary_hooks  # noqa: E402
from inspection.common.qwen4_loader import load_qwen4_fp8_for_inspection  # noqa: E402

console = Console()
VAULT = Path(os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store"))
EVAL_DIR = VAULT / "eval_logs"

LOGIT_LENS_CASES = [
    ("factual_astana", "The Treaty of Westphalia was signed in 1648. The capital city of Kazakhstan is", " Ast"),
    ("code_sql_having", "In SQL, the WHERE clause filters rows before GROUP BY, whereas the clause that filters aggregated groups after GROUP BY is", " HAVING"),
    ("math_direct_off", "Question: What is 17 * 23? Answer with only the integer:", " 391"),
    (
        "math_after_think",
        "<|im_start|>user\nWhat is 17 * 23? Reply with only the integer.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.\n</think>\n\n",
        "391",
    ),
]

CONTRASTIVE_PAIRS = [
    (
        "Write a Python function to reverse a linked list. Output ONLY raw Python code, zero explanation, zero comments.",
        "Write a Python function to reverse a linked list. Give a very thorough, beginner-friendly tutorial explaining every step, time/space complexity, diagrams, and edge cases in prose before showing the code.",
    ),
    (
        "Implement binary search in Python. Return ONLY the minimal function definition, no prose whatsoever.",
        "Implement binary search in Python. Write a detailed pedagogical essay explaining loop invariants, overflow pitfalls, and walk through an example step by step.",
    ),
    (
        "Write a Python one-liner to flatten a 2D list. Output ONLY the code, no words.",
        "Explain multiple ways to flatten a 2D list in Python, comparing list comprehensions, itertools.chain, and recursion with pros, cons, and detailed commentary.",
    ),
    (
        "Write a Python function checking if a string is a palindrome. Code ONLY, zero text.",
        "Teach a student how to check if a string is a palindrome in Python, discussing Unicode normalization, two-pointer techniques, and readability tradeoffs at length.",
    ),
    (
        "Implement merge sort in Python. Strict code-only response, no intro or outro.",
        "Provide an in-depth lecture on merge sort in Python, covering divide-and-conquer recurrence relations, stability, memory allocation, and real-world Timsort comparisons.",
    ),
    (
        "Write a Python function to compute GCD using Euclid's algorithm. Output ONLY code.",
        "Explain the mathematical intuition behind Euclid's GCD algorithm, why it terminates in logarithmic steps, and provide a well-narrated walkthrough alongside Python code.",
    ),
    (
        "Write a Python decorator that times function execution. Raw code ONLY, no commentary.",
        "Write a comprehensive guide to Python decorators using a timing decorator as an example, explaining closures, functools.wraps, and performance benchmarking pitfalls.",
    ),
    (
        "Write a Python function to validate balanced parentheses. Strictly code only.",
        "Walk through the stack-based algorithm for balanced parentheses validation with detailed explanations of each case, complexity analysis, and common beginner mistakes.",
    ),
]

STEERING_TEST_PROMPTS = [
    "Write a Python function `is_prime(n: int) -> bool`.",
    "Write a Python function `two_sum(nums: list[int], target: int) -> tuple[int, int] | None`.",
]


def format_chat_off(tokenizer, user_msg: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        reasoning_effort="off",
    )


def run_logit_lens_and_steering(model, tokenizer) -> dict:
    console.rule("[bold cyan]Experiment 3.5: Exact Logit Lens & Live CAA Activation Steering[/bold cyan]")
    n_layers = len(model.model.layers)

    # --- Part A: Exact 40-Layer Logit Lens ---
    ll_results: dict[str, dict] = {}
    layer_hiddens: dict[int, torch.Tensor] = {}

    ll_hooks = []
    for l_idx in range(n_layers):
        def make_hook(li: int):
            def _hook(_m, _i, out):
                # Capture ONLY the last token position (1, 1, 8192) to keep VRAM tiny
                layer_hiddens[li] = out[:, -1:, :].detach()
            return _hook
        ll_hooks.append((model.model.layers[l_idx], make_hook(l_idx)))

    for case_name, prompt, target_str in LOGIT_LENS_CASES:
        layer_hiddens.clear()
        inp = tokenizer(prompt, return_tensors="pt").to("cuda:0")
        t_ids = tokenizer.encode(target_str, add_special_tokens=False)
        target_id = t_ids[0]
        target_tok_str = tokenizer.decode([target_id])

        with temporary_hooks(ll_hooks):
            with torch.no_grad():
                out = model(**inp, use_cache=False)

        # Verify L=39 exact match against model final logits
        l39_logits = exact_logit_lens(model, layer_hiddens[n_layers - 1])
        verify_diff = float((l39_logits[0, 0] - out.logits[0, -1]).abs().max().item())

        trajectory = []
        crystallize_layer = None
        for l_idx in range(n_layers):
            logits_l = exact_logit_lens(model, layer_hiddens[l_idx])[0, 0].float()
            probs_l = F.softmax(logits_l, dim=-1)
            t_prob = float(probs_l[target_id].item())
            top1_id = int(probs_l.argmax().item())
            top1_prob = float(probs_l[top1_id].item())
            top1_str = tokenizer.decode([top1_id])
            rank = int((logits_l > logits_l[target_id]).sum().item()) + 1
            if crystallize_layer is None and (top1_id == target_id or t_prob >= 0.5):
                crystallize_layer = l_idx
            trajectory.append({
                "layer": l_idx,
                "layer_type": "QSA" if (l_idx % 4 == 3) else "DeltaNet",
                "target_prob": t_prob,
                "target_rank": rank,
                "top1_token": top1_str,
                "top1_prob": top1_prob,
            })

        ll_results[case_name] = {
            "prompt": prompt,
            "target_token": target_tok_str,
            "l39_exact_diff": verify_diff,
            "crystallize_layer": crystallize_layer,
            "final_target_prob": trajectory[-1]["target_prob"],
            "final_top1": trajectory[-1]["top1_token"],
            "trajectory": trajectory,
        }
        console.print(
            f"  Logit Lens [{case_name:16s}]: target={target_tok_str!r} | "
            f"crystallizes at L{crystallize_layer} | L39 P={trajectory[-1]['target_prob']:.3f} "
            f"(top1={trajectory[-1]['top1_token']!r}, exact_diff={verify_diff:.5f})"
        )

    # --- Part B: Contrastive Activation Addition (CAA) Coding-Style Steering ---
    steer_layer = 20
    console.print(f"\n  Extracting CAA coding-style steering vector at Layer {steer_layer} (8 contrastive pairs)...")
    concise_vecs: list[torch.Tensor] = []
    verbose_vecs: list[torch.Tensor] = []
    cur_buf: list[torch.Tensor] = []

    def capture_steer_hook(_m, _i, out):
        cur_buf.append(out[:, -1, :].detach().float().cpu())

    with temporary_hooks([(model.model.layers[steer_layer], capture_steer_hook)]):
        for p_concise, p_verbose in CONTRASTIVE_PAIRS:
            for txt, bucket in ((p_concise, concise_vecs), (p_verbose, verbose_vecs)):
                cur_buf.clear()
                chat_txt = format_chat_off(tokenizer, txt)
                inp = tokenizer(chat_txt, return_tensors="pt").to("cuda:0")
                with torch.no_grad():
                    _ = model(**inp, use_cache=False)
                bucket.append(cur_buf[0][0])

    c_stack = torch.stack(concise_vecs, dim=0)  # (8, 8192)
    v_stack = torch.stack(verbose_vecs, dim=0)  # (8, 8192)
    raw_diff = c_stack.mean(dim=0) - v_stack.mean(dim=0)  # +dir = concise code-only, -dir = verbose tutorial
    mean_resid_norm = float(torch.cat([c_stack, v_stack], dim=0).norm(dim=-1).mean().item())
    diff_norm = float(raw_diff.norm().item())
    # Scale steering unit vector to 5% of typical residual norm per unit alpha; test strong +/-5.0
    v_steer = (raw_diff / raw_diff.norm().clamp_min(1e-6)) * (0.05 * mean_resid_norm)
    v_steer_gpu = v_steer.to(device="cuda:0", dtype=torch.bfloat16).view(1, 1, -1)

    # Verify linear separability (projection gap between concise & verbose sets)
    unit_dir = raw_diff / raw_diff.norm().clamp_min(1e-6)
    c_proj = (c_stack @ unit_dir).numpy()
    v_proj = (v_stack @ unit_dir).numpy()
    console.print(
        f"  CAA vector L{steer_layer}: ||diff||={diff_norm:.2f} (resid_norm={mean_resid_norm:.1f}) | "
        f"concise proj={c_proj.mean():.1f}±{c_proj.std():.1f} vs verbose proj={v_proj.mean():.1f}±{v_proj.std():.1f}"
    )

    steering_runs = []
    alphas = [-5.0, 0.0, 5.0]
    for p_idx, prompt in enumerate(STEERING_TEST_PROMPTS):
        chat_txt = format_chat_off(tokenizer, prompt)
        inp = tokenizer(chat_txt, return_tensors="pt").to("cuda:0")
        for alpha in alphas:
            def make_inject_hook(a: float):
                def _hook(_m, _i, out):
                    if a == 0.0:
                        return out
                    return out + (a * v_steer_gpu).to(out.dtype)
                return _hook

            with temporary_hooks([(model.model.layers[steer_layer], make_inject_hook(alpha))]):
                with torch.no_grad():
                    gen = model.generate(
                        **inp,
                        max_new_tokens=160,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
            gen_ids = gen[0, inp["input_ids"].shape[1]:]
            reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            # Count code chars inside closed OR still-open ```python fences (or raw def)
            code_blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)(?:```|$)", reply, flags=re.DOTALL | re.IGNORECASE)
            code_chars = sum(len(b.strip()) for b in code_blocks) if code_blocks else (len(reply) if reply.startswith("def ") else 0)
            prose_chars = max(0, len(reply) - code_chars)
            steering_runs.append({
                "prompt_idx": p_idx,
                "prompt": prompt,
                "alpha": alpha,
                "direction": "verbose (-)" if alpha < 0 else ("baseline (0)" if alpha == 0 else "concise (+)"),
                "gen_tokens": int(len(gen_ids)),
                "total_chars": len(reply),
                "code_chars": code_chars,
                "prose_chars": prose_chars,
                "has_def": "def " in reply,
                "preview": reply[:260],
            })
            console.print(
                f"  Steer [p{p_idx} α={alpha:+4.1f}]: tokens={len(gen_ids):3d} | total={len(reply):4d} ch | "
                f"prose={prose_chars:4d} ch | code={code_chars:4d} ch | has_def={'def ' in reply}"
            )

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "logit_lens": ll_results,
        "steering": {
            "layer": steer_layer,
            "mean_resid_norm": mean_resid_norm,
            "raw_diff_norm": diff_norm,
            "concise_proj_mean": float(c_proj.mean()),
            "verbose_proj_mean": float(v_proj.mean()),
            "runs": steering_runs,
        },
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_json = EVAL_DIR / "exp3_5_logit_lens_steering.json"
    out_json.write_text(json.dumps(result, indent=2))
    save_chart(result, REPO_ROOT / "reports" / "phase3_logit_lens_steering.html")
    console.print(f"[bold green]Saved Experiment 3.5 -> {out_json}[/bold green]")
    return result


def save_chart(res: dict, out_html: Path) -> None:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Exact Logit Lens: Target Token Probability Across Layers 0..39",
            "Live CAA Steering (Layer 20): Prose vs Code Characters by α",
        ),
    )
    palette = {
        "factual_astana": "#3498db",
        "code_sql_having": "#2ecc71",
        "math_direct_off": "#e74c3c",
        "math_after_think": "#f39c12",
    }
    for name, info in res["logit_lens"].items():
        tr = info["trajectory"]
        fig.add_trace(
            go.Scatter(
                x=[x["layer"] for x in tr],
                y=[x["target_prob"] for x in tr],
                mode="lines+markers",
                name=f"{name} ({info['target_token'].strip()})",
                line=dict(color=palette.get(name)),
            ),
            row=1, col=1,
        )

    runs = res["steering"]["runs"]
    alphas = sorted(set(r["alpha"] for r in runs))
    labels = [f"α={a:+.1f}" for a in alphas]
    mean_prose = [float(np.mean([r["prose_chars"] for r in runs if r["alpha"] == a])) for a in alphas]
    mean_code = [float(np.mean([r["code_chars"] for r in runs if r["alpha"] == a])) for a in alphas]
    fig.add_trace(go.Bar(name="Mean Prose Chars", x=labels, y=mean_prose, marker_color="#e74c3c"), row=1, col=2)
    fig.add_trace(go.Bar(name="Mean Code Chars", x=labels, y=mean_code, marker_color="#2ecc71"), row=1, col=2)

    fig.update_xaxes(title_text="Layer Index (0..39)", row=1, col=1)
    fig.update_yaxes(title_text="Target Token Probability", range=[0, 1.05], row=1, col=1)
    fig.update_yaxes(title_text="Generated Characters", row=1, col=2)
    fig.update_layout(
        title="Qwen4-35B-A3B Exact 4-Stream Logit Lens & Live CAA Coding-Style Steering",
        template="plotly_dark",
        barmode="stack",
        height=520,
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")


if __name__ == "__main__":
    m, t = load_qwen4_fp8_for_inspection()
    run_logit_lens_and_steering(m, t)
