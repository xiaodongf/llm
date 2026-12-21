#!/usr/bin/env python3
"""Aggregate Phase 2 JSON logs into reports/phase2_behavioral.md + companion Jupyter notebook."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from rich.console import Console

console = Console()
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
VAULT = Path(os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store"))
EVAL_DIR = VAULT / "eval_logs"


def fmt_float(v, digits: int = 4) -> str:
    if v is None:
        return "—"
    return f"{v:.{digits}f}"


def build_report(exp1: dict, exp2: dict, exp3: dict, models_cfg: dict) -> str:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    gguf_sha = models_cfg["models"]["qwen4_gguf"]["revision"]
    llama_tag = models_cfg["runtimes"]["llama_cpp"]["tag"]

    lines = [
        "# Phase 2 Behavioral, Engram Ablation & MTP Inspection Report — `Qwen/Qwen4-35B-A3B`",
        "",
        f"- **Timestamp:** {now_utc}",
        f"- **Runtime:** `llama.cpp {llama_tag}` (native Ubuntu 22.04 CUDA 12.8 `sm_89`) · `inspect-ai`",
        f"- **Pinned GGUF Revision:** `unsloth/Qwen4-35B-A3B-GGUF@{gguf_sha}` (fixed core: `UD-IQ4_XS`)",
        f"- **Interactive Charts:** [phase2_engram_kl.html](phase2_engram_kl.html) · [phase2_effort_pareto.html](phase2_effort_pareto.html) · [phase2_mtp_entropy.html](phase2_mtp_entropy.html)",
        f"- **Companion Notebook:** [notebooks/phase2_behavioral_inspection.ipynb](../notebooks/phase2_behavioral_inspection.ipynb)",
        "",
        "---",
        "",
        "## 1. Experiment 2.1 — Exact Full-Vocab Engram Precision & Ablation Study",
        "",
        "Core 35B MoE weights are held strictly constant (`UD-IQ4_XS`) while swapping only the 20.5B Layer-1 (`layers.1.ple`) n-gram Engram table via `llama-perplexity --ple --kl-divergence-base / --kl-divergence` against lossless **`engram-BF16`** (`0.0000` RMSE).",
        "",
        "> **Methodological Note on `engram-ZERO`:** Zeroing the entire n-gram embedding table is an extreme lower-bound stress test that drives activations out-of-distribution (OOD). Clean in-distribution **mean-ablation** in PyTorch follows in Phase 3 (`inspection/phase3_whitebox/ple_engram_causal.py`).",
        "",
        "### 1A. Full-Vocabulary Perplexity & KL Divergence by Domain",
        "",
        "| Domain | Engram Table | PPL | ΔPPL vs. BF16 | Mean KLD (nats) | Max KLD | Same Top-p (%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    kl = exp1["kl_results"]
    for domain, variants in kl.items():
        base_ppl = variants["engram-BF16"].get("ppl")
        lines.append(
            f"| `{domain}` | `engram-BF16` *(ref)* | {fmt_float(base_ppl, 3)} | 0.000 | 0.0000 | 0.000 | 100.0% |"
        )
        for v in ("engram-Q8_0", "engram-IQ4_NL", "engram-ZERO"):
            d = variants[v]
            ppl = d.get("ppl")
            dppl = (ppl - base_ppl) if (ppl is not None and base_ppl is not None) else None
            dppl_s = f"{dppl:+.3f}" if dppl is not None else "—"
            stp = f"{d['same_top_p_pct']:.2f}%" if d.get("same_top_p_pct") is not None else "—"
            lines.append(
                f"| `{domain}` | `{v}` | {fmt_float(ppl, 3)} | {dppl_s} | "
                f"{fmt_float(d.get('mean_kld'), 5)} | {fmt_float(d.get('max_kld'), 3)} | {stp} |"
            )

    lines += [
        "",
        "### 1B. Downstream 20-Item QA Probe (Factual, Code, Math, Idioms)",
        "",
        "| Engram Table | Overall | Factual (8) | Code (6) | Math (4) | Idioms (2) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    qa = exp1["qa_results"]
    for v in ("engram-BF16", "engram-Q8_0", "engram-IQ4_NL", "engram-ZERO"):
        r = qa[v]
        bc = r["by_category"]
        lines.append(
            f"| `{v}` | **{r['overall_correct']}/{r['overall_total']} ({r['overall_acc']*100:.0f}%)** | "
            f"{bc['factual']['correct']}/{bc['factual']['total']} | "
            f"{bc['code']['correct']}/{bc['code']['total']} | "
            f"{bc['math']['correct']}/{bc['math']['total']} | "
            f"{bc['idiom']['correct']}/{bc['idiom']['total']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Experiment 2.2 — `Inspect AI` Coding & Reasoning-Effort Pareto Frontier",
        "",
        "16 coding-assistant tasks (4 algorithmic codegen + 4 subtle bug-fix/refactor executed in isolated Python subprocesses + 4 strict coding tool-call JSON schemas + 4 ~22K-token multi-file repo retrieval questions). Native `.eval` logs saved in `/mnt/data2/llm-store/eval_logs/inspect_effort` (`make inspect-view`).",
        "",
        "| `reasoning_effort` | Overall Accuracy | Codegen (4) | Bugfix (4) | Tool JSON (4) | 22K Repo (4) | Mean Out Tokens | Wall Time (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in exp2["summary"]:
        bc = row["by_category"]
        lines.append(
            f"| `{row['effort']}` | **{row['passed']}/{row['total']} ({row['overall_acc']*100:.1f}%)** | "
            f"{bc.get('codegen', 0)*100:.0f}% | {bc.get('bugfix', 0)*100:.0f}% | "
            f"{bc.get('tool_json', 0)*100:.0f}% | {bc.get('long_repo', 0)*100:.0f}% | "
            f"{row['mean_output_tokens']:.0f} | {row['wall_s']:.1f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Experiment 2.3 — Built-in MTP (`n=3`) Draft Acceptance & Token-Entropy Profile",
        "",
        f"- **Entropy vs. MTP Acceptance Correlation (n={len(exp3['runs'])}):** "
        f"Pearson $r = {exp3['correlations']['pearson_r']:.3f}$ ($p = {exp3['correlations']['pearson_p']:.2e}$), "
        f"Spearman $\\rho = {exp3['correlations']['spearman_r']:.3f}$ ($p = {exp3['correlations']['spearman_p']:.2e}$).",
        f"- **MTP Acceptance vs. Decode Speed Correlation:** Pearson $r = {exp3['correlations']['acc_vs_tps_pearson_r']:.3f}$.",
        "",
        "| Regime | Effort | Mean Acceptance (%) | Mean Accepted Tokens / Step | Mean Decode (tok/s) | Mean Entropy (bits/tok) | Mean Top-1 Prob |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in exp3["regime_summary"]:
        lines.append(
            f"| `{r['regime']}` | `{r['effort']}` | **{r['mean_acc_rate']*100:.1f}%** | "
            f"{r['mean_accepted_len']:.2f} | {r['mean_decode_tps']:.1f} | "
            f"{r['mean_entropy_bits']:.3f} | {r['mean_top1_prob']:.3f} |"
        )

    lines.append("")
    return "\n".join(lines)


def write_companion_notebook(nb_path: Path) -> None:
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Phase 2 Behavioral, Engram Ablation & MTP Inspection (`Qwen/Qwen4-35B-A3B`)\n",
                    "\n",
                    "Interactive explorer for the saved JSON artifacts from:\n",
                    "- **Exp 2.1**: Exact full-vocab Engram KL divergence (`BF16` vs `Q8_0` vs `IQ4_NL` vs `ZERO`) & 20-item QA probe\n",
                    "- **Exp 2.2**: `Inspect AI` 16-task coding & 22K-repo reasoning-effort Pareto frontier (`off`/`low`/`high`/`xhigh`)\n",
                    "- **Exp 2.3**: Built-in MTP (`n=3`) draft acceptance vs. token-level Shannon entropy\n",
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
                    "import pandas as pd\n",
                    "import plotly.express as px\n",
                    "\n",
                    "EVAL_DIR = Path('/mnt/data2/llm-store/eval_logs')\n",
                    "exp1 = json.loads((EVAL_DIR / 'exp2_1_engram_kl.json').read_text())\n",
                    "exp2 = json.loads((EVAL_DIR / 'exp2_2_effort_frontier.json').read_text())\n",
                    "exp3 = json.loads((EVAL_DIR / 'exp2_3_mtp_profile.json').read_text())\n",
                    "print('Loaded Phase 2 logs:', exp1['timestamp_utc'], exp2['timestamp_utc'], exp3['timestamp_utc'])\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 1. Exp 2.1: Full-Vocab KL Divergence & Perplexity table\n",
                    "rows = []\n",
                    "for dom, variants in exp1['kl_results'].items():\n",
                    "    base_ppl = variants['engram-BF16']['ppl']\n",
                    "    for v, d in variants.items():\n",
                    "        rows.append({'domain': dom, 'engram': v, 'ppl': d['ppl'], 'delta_ppl': (d['ppl'] - base_ppl) if d['ppl'] and base_ppl else 0.0, 'mean_kld': d['mean_kld'] or 0.0, 'same_top_p_pct': d['same_top_p_pct']})\n",
                    "df_kl = pd.DataFrame(rows)\n",
                    "display(df_kl)\n",
                    "px.bar(df_kl[df_kl['engram'] != 'engram-BF16'], x='domain', y='mean_kld', color='engram', barmode='group', log_y=True, title='Mean KL Divergence vs Lossless BF16 Engram').show()\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 2. Exp 2.2: Inspect AI Reasoning-Effort Pareto Frontier & per-sample breakdown\n",
                    "df_eff = pd.DataFrame([{\n",
                    "    'effort': r['effort'], 'acc_pct': r['overall_acc']*100,\n",
                    "    'mean_out_tokens': r['mean_output_tokens'], 'wall_s': r['wall_s'],\n",
                    "    **{f'cat_{k}': v*100 for k, v in r['by_category'].items()}\n",
                    "} for r in exp2['summary']])\n",
                    "display(df_eff)\n",
                    "px.scatter(df_eff, x='mean_out_tokens', y='acc_pct', text='effort', size='wall_s', title='Coding Accuracy vs Output Tokens').show()\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 3. Exp 2.3: MTP Acceptance vs Token Shannon Entropy\n",
                    "df_mtp = pd.DataFrame(exp3['runs'])\n",
                    "display(pd.DataFrame(exp3['regime_summary']))\n",
                    "px.scatter(df_mtp, x='mean_entropy_bits', y='acceptance_rate', color='regime', size='decode_tps', title='Token Entropy vs Built-in MTP Acceptance Rate').show()\n",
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
    with open(REPO_ROOT / "configs" / "models.yaml") as f:
        models_cfg = yaml.safe_load(f)
    exp1 = json.loads((EVAL_DIR / "exp2_1_engram_kl.json").read_text())
    exp2 = json.loads((EVAL_DIR / "exp2_2_effort_frontier.json").read_text())
    exp3 = json.loads((EVAL_DIR / "exp2_3_mtp_profile.json").read_text())

    report_md = build_report(exp1, exp2, exp3, models_cfg)
    out_md = REPO_ROOT / "reports" / "phase2_behavioral.md"
    out_md.write_text(report_md)
    write_companion_notebook(REPO_ROOT / "notebooks" / "phase2_behavioral_inspection.ipynb")
    console.print(f"[bold green]Generated {out_md} and companion notebook![/bold green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
