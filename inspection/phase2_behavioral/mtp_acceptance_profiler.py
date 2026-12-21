#!/usr/bin/env python3
"""Experiment 2.3: Built-in MTP draft acceptance & token-entropy correlation profiler.

Measures Qwen4-35B-A3B's built-in MTP head (`--spec-type draft-mtp --spec-draft-n-max 3`)
across 5 coding & reasoning regimes:
  1. boilerplate_code   (dataclasses, CRUD, pytest fixtures)
  2. strict_json_tools  (OpenAI tool-call & JSON schema output)
  3. algorithmic_code   (DP, graph algorithms, concurrency)
  4. math_cot_thinking  (chain-of-thought math with reasoning_effort=high)
  5. creative_prose     (open-ended technical essay / narrative)

For each prompt, records:
  - exact MTP draft_n, draft_n_accepted, acceptance rate, mean accepted tokens/step, decode tok/s
  - mean Shannon entropy (bits/token) from top-10 logprobs on the generated stream
  - Pearson & Spearman correlation between entropy and MTP acceptance rate.
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from rich.console import Console
from scipy.stats import pearsonr, spearmanr

console = Console()
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
VAULT = Path(os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store"))
LLAMA_DIR = VAULT / "bin" / "llama-cpp"
CUDART_DIR = VAULT / "bin" / "cudart"
GGUF_DIR = VAULT / "gguf" / "qwen4-35b-a3b"
EVAL_DIR = VAULT / "eval_logs"
SERVER_PORT = 18084


REGIMES: list[tuple[str, str, list[str]]] = [
    (
        "boilerplate_code",
        "off",
        [
            "Write a Python module with 4 Pydantic v2 models (User, Project, Task, Comment) with full type hints, timestamps, and CRUD repository methods using a dict store.",
            "Write a comprehensive pytest test suite with fixtures and parametrized tests for a Stack class supporting push, pop, peek, size, and clear.",
            "Write a clean Python CLI skeleton using argparse with 4 subcommands (init, status, sync, export) and structured logging.",
        ],
    ),
    (
        "strict_json_tools",
        "off",
        [
            "Output ONLY a valid JSON object representing a 10-item GitHub Actions CI workflow specification with jobs, steps, env vars, and matrix Python versions 3.11 and 3.12.",
            "Output ONLY a valid JSON array of 8 realistic OpenAI function-calling tool definitions for a local coding agent (read_file, write_file, edit_file, grep, glob, bash, git_status, git_diff).",
            "Output ONLY a valid JSON Schema (draft 2020-12) describing a Kubernetes deployment manifest with replicas, containers, probes, resources, and envFrom.",
        ],
    ),
    (
        "algorithmic_code",
        "off",
        [
            "Implement Tarjan's strongly connected components algorithm and 2-SAT solver in Python with clear type annotations and brief complexity comments.",
            "Implement a persistent segment tree supporting point updates and range k-th smallest queries in Python.",
            "Implement Aho-Corasick multi-pattern string matching in Python with failure links and output links.",
        ],
    ),
    (
        "math_cot_thinking",
        "high",
        [
            "Find all positive integers n such that n^2 + 2^n is divisible by 3, and prove your answer completely.",
            "A fair 6-sided die is rolled repeatedly until two consecutive rolls sum to 7. Compute the exact expected number of rolls.",
            "Prove that among any 52 integers, there exist two whose sum or difference is divisible by 100.",
        ],
    ),
    (
        "creative_prose",
        "off",
        [
            "Write a vivid 300-word essay imagining an unexpected conversation between Ada Lovelace and Claude Shannon in a rainy London bookshop.",
            "Write a short speculative story set inside an orbital telescope repair station during a solar storm.",
            "Write an evocative travelogue describing an autumn train journey across Hokkaido at dusk.",
        ],
    ),
]


def shannon_entropy_bits(top_logprobs: list[dict]) -> float:
    """Compute truncated Shannon entropy (bits) + residual tail mass lower bound."""
    probs = [math.exp(item["logprob"]) for item in top_logprobs if "logprob" in item]
    p_sum = sum(probs)
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log2(p)
    rem = max(0.0, 1.0 - p_sum)
    if rem > 1e-12:
        h -= rem * math.log2(rem)
    return h


def query_with_mtp_and_logprobs(port: int, prompt: str, effort: str, max_tokens: int = 384) -> dict:
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "logprobs": True,
        "top_logprobs": 10,
        "chat_template_kwargs": {
            "enable_thinking": effort != "off",
            "reasoning_effort": effort,
            "preserve_thinking": effort != "off",
        },
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    timings = {}
    entropies: list[float] = []
    top1_probs: list[float] = []

    with httpx.Client(timeout=180.0) as client:
        with client.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions", json=payload) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                ds = line[6:].strip()
                if ds == "[DONE]":
                    break
                ev = json.loads(ds)
                if "timings" in ev:
                    timings = ev["timings"]
                choices = ev.get("choices") or []
                if choices:
                    lp_obj = choices[0].get("logprobs")
                    if lp_obj and lp_obj.get("content"):
                        for tok_lp in lp_obj["content"]:
                            tlp = tok_lp.get("top_logprobs") or []
                            if tlp:
                                entropies.append(shannon_entropy_bits(tlp))
                                top1_probs.append(math.exp(tlp[0]["logprob"]))
                            elif "logprob" in tok_lp:
                                p = math.exp(tok_lp["logprob"])
                                top1_probs.append(p)
                                entropies.append(-p * math.log2(max(p, 1e-12)))

    draft_n = timings.get("draft_n", 0)
    draft_acc = timings.get("draft_n_accepted", 0)
    pred_n = timings.get("predicted_n", 0)
    acc_rate = (draft_acc / draft_n) if draft_n > 0 else 0.0
    # Mean accepted tokens per verification step (with n_max=3, num_steps = draft_n / 3)
    steps = (draft_n / 3.0) if draft_n > 0 else 1.0
    mean_acc_len = 1.0 + (draft_acc / steps) if draft_n > 0 else 1.0
    return {
        "predicted_n": pred_n,
        "decode_tps": timings.get("predicted_per_second", 0.0),
        "draft_n": draft_n,
        "draft_accepted": draft_acc,
        "acceptance_rate": acc_rate,
        "mean_accepted_len": mean_acc_len,
        "n_logprob_tokens": len(entropies),
        "mean_entropy_bits": (sum(entropies) / len(entropies)) if entropies else 0.0,
        "mean_top1_prob": (sum(top1_probs) / len(top1_probs)) if top1_probs else 0.0,
    }


def save_chart(rows: list[dict], regime_agg: list[dict], corr: dict, out_html: Path) -> None:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "MTP Draft Acceptance Rate & Decode Speed by Task Regime",
            f"Token Entropy vs. MTP Acceptance (Pearson r={corr['pearson_r']:.2f}, Spearman ρ={corr['spearman_r']:.2f})",
        ),
    )
    regimes = [r["regime"] for r in regime_agg]
    fig.add_trace(
        go.Bar(name="Acceptance Rate (%)", x=regimes, y=[r["mean_acc_rate"] * 100 for r in regime_agg], marker_color="#2ecc71"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(name="Decode tok/s", x=regimes, y=[r["mean_decode_tps"] for r in regime_agg], marker_color="#3498db"),
        row=1, col=1,
    )

    palette = {
        "boilerplate_code": "#2ecc71",
        "strict_json_tools": "#1abc9c",
        "algorithmic_code": "#3498db",
        "math_cot_thinking": "#f39c12",
        "creative_prose": "#e74c3c",
    }
    for reg in regimes:
        sub = [x for x in rows if x["regime"] == reg]
        fig.add_trace(
            go.Scatter(
                x=[x["mean_entropy_bits"] for x in sub],
                y=[x["acceptance_rate"] * 100 for x in sub],
                mode="markers",
                marker=dict(size=12, color=palette[reg]),
                name=f"pts: {reg}",
            ),
            row=1, col=2,
        )

    fig.update_yaxes(title_text="Acceptance (%) / tok/s", row=1, col=1)
    fig.update_xaxes(title_text="Mean Shannon Entropy (bits/token)", row=1, col=2)
    fig.update_yaxes(title_text="MTP Acceptance Rate (%)", row=1, col=2)
    fig.update_layout(
        title="Qwen4-35B-A3B Built-in MTP (n=3) Acceptance & Predictive Uncertainty Profile",
        template="plotly_dark",
        barmode="group",
        height=520,
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")


def main() -> int:
    core_iq4 = GGUF_DIR / "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    engram_q8 = GGUF_DIR / "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LLAMA_DIR}:{CUDART_DIR}"
    log_path = VAULT / "tmp" / "mtp_profiler_server.log"
    cmd = [
        str(LLAMA_DIR / "llama-server"),
        "--host", "127.0.0.1",
        "--port", str(SERVER_PORT),
        "--parallel", "1",
        "-ngl", "999",
        "-fa", "on",
        "--jinja",
        "-ot", "per_layer_token_embd=CPU",
        "--threads", "16",
        "-m", str(core_iq4),
        "--ple", str(engram_q8),
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "3",
        "-c", "16384",
    ]

    console.rule("[bold cyan]Experiment 2.3: MTP Acceptance & Token-Entropy Profiler[/bold cyan]")
    rows: list[dict] = []
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 180
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server failed:\n{log_path.read_text()[-1200:]}")
                try:
                    if httpx.get(f"http://127.0.0.1:{SERVER_PORT}/health", timeout=2.0).status_code == 200:
                        break
                except Exception:
                    pass
                time.sleep(0.8)

            # Warmup
            query_with_mtp_and_logprobs(SERVER_PORT, "Say ok.", "off", max_tokens=16)

            for regime, effort, prompts in REGIMES:
                console.print(f"\n[bold yellow]Regime: {regime} (effort={effort})[/bold yellow]")
                for idx, prompt in enumerate(prompts):
                    m = query_with_mtp_and_logprobs(SERVER_PORT, prompt, effort, max_tokens=384)
                    m["regime"] = regime
                    m["effort"] = effort
                    m["prompt_idx"] = idx
                    rows.append(m)
                    console.print(
                        f"  [{idx}] acc={m['acceptance_rate']*100:5.1f}% ({m['draft_accepted']}/{m['draft_n']}) | "
                        f"mean_len={m['mean_accepted_len']:.2f} | decode={m['decode_tps']:5.1f} tok/s | "
                        f"H={m['mean_entropy_bits']:.3f} bits | top1_p={m['mean_top1_prob']:.3f}"
                    )
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            time.sleep(1.5)

    # Aggregate per regime & compute correlations
    regime_agg = []
    for regime, effort, _ in REGIMES:
        sub = [r for r in rows if r["regime"] == regime]
        regime_agg.append({
            "regime": regime,
            "effort": effort,
            "mean_acc_rate": sum(x["acceptance_rate"] for x in sub) / len(sub),
            "mean_accepted_len": sum(x["mean_accepted_len"] for x in sub) / len(sub),
            "mean_decode_tps": sum(x["decode_tps"] for x in sub) / len(sub),
            "mean_entropy_bits": sum(x["mean_entropy_bits"] for x in sub) / len(sub),
            "mean_top1_prob": sum(x["mean_top1_prob"] for x in sub) / len(sub),
        })

    ent_vec = [r["mean_entropy_bits"] for r in rows]
    acc_vec = [r["acceptance_rate"] for r in rows]
    tps_vec = [r["decode_tps"] for r in rows]
    pr_r, pr_p = pearsonr(ent_vec, acc_vec)
    sp_r, sp_p = spearmanr(ent_vec, acc_vec)
    tps_r, tps_p = pearsonr(acc_vec, tps_vec)
    corr = {
        "pearson_r": float(pr_r),
        "pearson_p": float(pr_p),
        "spearman_r": float(sp_r),
        "spearman_p": float(sp_p),
        "acc_vs_tps_pearson_r": float(tps_r),
        "acc_vs_tps_pearson_p": float(tps_p),
    }
    console.print(
        f"\n[bold green]Correlations (n={len(rows)}):[/bold green] "
        f"Entropy vs Acceptance: Pearson r={pr_r:.3f} (p={pr_p:.2e}), Spearman ρ={sp_r:.3f} (p={sp_p:.2e}) | "
        f"Acceptance vs tok/s: r={tps_r:.3f}"
    )

    out_json = EVAL_DIR / "exp2_3_mtp_profile.json"
    out_json.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "correlations": corr,
                "regime_summary": regime_agg,
                "runs": rows,
            },
            indent=2,
        )
    )
    save_chart(rows, regime_agg, corr, REPO_ROOT / "reports" / "phase2_mtp_entropy.html")
    console.print(f"[bold green]Saved Experiment 2.3 results -> {out_json}[/bold green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
