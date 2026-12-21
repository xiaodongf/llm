#!/usr/bin/env python3
"""Unified Phase 3 white-box driver: runs Exp 3.1 streaming, loads Qwen4-FP8 once, runs Exp 3.2..3.5."""

from __future__ import annotations

import gc
import subprocess
import sys
import time
from pathlib import Path

import torch
from rich.console import Console

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from inspection.common.qwen4_loader import load_qwen4_fp8_for_inspection  # noqa: E402
from inspection.phase3_whitebox.hybrid_attention_probe import run_hybrid_attention_probe  # noqa: E402
from inspection.phase3_whitebox.logit_lens_and_steering import run_logit_lens_and_steering  # noqa: E402
from inspection.phase3_whitebox.moe_router_atlas import run_moe_router_atlas  # noqa: E402
from inspection.phase3_whitebox.ple_engram_causal import run_ple_engram_causal  # noqa: E402
from inspection.phase3_whitebox.structural_anatomy import run_structural_anatomy  # noqa: E402

console = Console()


def main() -> int:
    t_all = time.perf_counter()

    # Pre-flight GPU/RAM/swap safety check (stops any idle llama-swap first)
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "gpu_guard.py"), "--mode", "inspect", "--stop-serving"],
        check=True,
    )

    # 1. Streaming weight anatomy (zero GPU load, <2 GB RAM)
    run_structural_anatomy()
    gc.collect()

    # 2. Load Qwen4-35B-A3B-FP8 ONCE (~17 GB VRAM + ~41 GiB RAM) and run Exps 3.2..3.5
    model, tokenizer = load_qwen4_fp8_for_inspection(gpu_expert_layers=14)
    try:
        run_moe_router_atlas(model, tokenizer)
        torch.cuda.empty_cache()

        run_ple_engram_causal(model, tokenizer)
        torch.cuda.empty_cache()

        run_hybrid_attention_probe(model, tokenizer)
        torch.cuda.empty_cache()

        run_logit_lens_and_steering(model, tokenizer)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    console.print(f"\n[bold green]All 5 Qwen4 white-box experiments finished in {time.perf_counter() - t_all:.1f}s![/bold green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
