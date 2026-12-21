#!/usr/bin/env python3
"""Phase 1 hardware & feature benchmark suite for Qwen/Qwen4-35B-A3B.

Measures:
  1. MTP speculative decoding speedup (off vs built-in vs standalone mtp-Q8_0, n_max=2/3/4)
  2. RAM Engram latency overhead (engram-Q8_0 vs lossless engram-BF16)
  3. MTP + Vision (--mmproj) coexistence verification
  4. Context scaling (4K / 16K / 32K / 64K) and isolated FP16 vs q8_0 KV cache comparison
  5. Feature smoke tests via llama-server/llama-swap: reasoning_effort (off/low/high/xhigh),
     strict coding tool-calling, and multimodal image reasoning (synthetic Pillow test image).

Writes reproducible results (with pinned HF commit SHAs) to reports/phase1_benchmarks.md.
"""

from __future__ import annotations

import base64
import io
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import psutil
import yaml
from openai import OpenAI
from PIL import Image, ImageDraw
from rich.console import Console
from rich.table import Table

console = Console()
REPO_ROOT = Path(__file__).resolve().parent.parent
VAULT = Path(os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store"))
LLAMA_DIR = VAULT / "bin" / "llama-cpp"
CUDART_DIR = VAULT / "bin" / "cudart"
GGUF_DIR = VAULT / "gguf" / "qwen4-35b-a3b"
BENCH_PORT = 18081


def query_vram_mib() -> tuple[int, int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    used, free = [int(x.strip()) for x in out.splitlines()[0].split(",")]
    return used, free


def make_synthetic_code_image_b64() -> str:
    """Create a clean local PNG test image so vision checks need zero external network."""
    img = Image.new("RGB", (640, 260), color=(24, 28, 36))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 170, 170], fill=(220, 60, 60), outline=(255, 255, 255), width=3)
    draw.ellipse([230, 30, 370, 170], fill=(60, 140, 230), outline=(255, 255, 255), width=3)
    draw.polygon([(490, 30), (420, 170), (560, 170)], fill=(60, 200, 100), outline=(255, 255, 255))
    draw.text((40, 205), "LEFT=RED SQUARE  CENTER=BLUE CIRCLE  RIGHT=GREEN TRIANGLE", fill=(245, 245, 245))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_synthetic_prompt(approx_tokens: int) -> str:
    """Build deterministic code-style context of approximately `approx_tokens` tokens."""
    block = (
        "def compute_checksum(records: list[dict[str, int]], seed: int = 17) -> int:\n"
        "    total = seed\n"
        "    for idx, item in enumerate(records):\n"
        "        total = (total * 31 + item.get('id', idx) * 13 + item.get('val', 0)) & 0xFFFFFFFF\n"
        "    return total\n\n"
    )
    # Empirically ~78 Qwen4 tokens per block
    repeats = max(1, approx_tokens // 78)
    needle = "\n# CRITICAL_CONFIG_TOKEN = 'QWEN4-BENCH-7391'\n\n"
    mid = repeats // 2
    parts = [block] * mid + [needle] + [block] * (repeats - mid)
    return (
        "You are inspecting a Python repository dump. Find the exact value of "
        "`CRITICAL_CONFIG_TOKEN` and output ONLY that string.\n\n"
        + "".join(parts)
        + "\nWhat is the exact value of CRITICAL_CONFIG_TOKEN?"
    )


class ManagedLlamaServer:
    def __init__(self, extra_args: list[str], port: int = BENCH_PORT):
        self.port = port
        self.extra_args = extra_args
        self.proc: subprocess.Popen | None = None
        self.log_path = VAULT / "tmp" / "bench_llama_server.log"

    def __enter__(self) -> "ManagedLlamaServer":
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{LLAMA_DIR}:{CUDART_DIR}"
        cmd = [
            str(LLAMA_DIR / "llama-server"),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--parallel", "1",
            "-ngl", "999",
            "-fa", "on",
            "--jinja",
            "-ot", "per_layer_token_embd=CPU",
            "--threads", "16",
            *self.extra_args,
        ]
        self._log_file = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, env=env, stdout=self._log_file, stderr=subprocess.STDOUT)
        self._wait_ready(timeout=240)
        return self

    def _wait_ready(self, timeout: int) -> None:
        url = f"http://127.0.0.1:{self.port}/health"
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc and self.proc.poll() is not None:
                tail = self.log_path.read_text()[-1500:]
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode}):\n{tail}")
            try:
                r = httpx.get(url, timeout=2.0)
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(1.0)
        raise TimeoutError(f"llama-server did not become healthy within {timeout}s")

    def rss_gib(self) -> float:
        if not self.proc:
            return 0.0
        try:
            return psutil.Process(self.proc.pid).memory_info().rss / (1024**3)
        except psutil.NoSuchProcess:
            return 0.0

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if hasattr(self, "_log_file"):
            self._log_file.close()
        time.sleep(1.5)


def run_completion_bench(
    port: int,
    prompt: str,
    max_tokens: int = 256,
    reasoning_effort: str = "off",
) -> dict:
    """Use native /v1/chat/completions with llama.cpp timings metadata."""
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "chat_template_kwargs": {
            "enable_thinking": reasoning_effort != "off",
            "reasoning_effort": reasoning_effort,
            "preserve_thinking": reasoning_effort != "off",
        },
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft = None
    timings = {}
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage = {}

    with httpx.Client(timeout=300.0) as client:
        with client.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions", json=payload) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_s = line[6:].strip()
                if data_s == "[DONE]":
                    break
                ev = json.loads(data_s)
                if "timings" in ev:
                    timings = ev["timings"]
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    ct = delta.get("content") or ""
                    if (rc or ct) and ttft is None:
                        ttft = time.perf_counter() - t0
                    if rc:
                        reasoning_parts.append(rc)
                    if ct:
                        content_parts.append(ct)

    total_s = time.perf_counter() - t0
    return {
        "ttft_s": ttft if ttft is not None else total_s,
        "total_s": total_s,
        "prompt_n": timings.get("prompt_n", usage.get("prompt_tokens", 0)),
        "prompt_tps": timings.get("prompt_per_second", 0.0),
        "predicted_n": timings.get("predicted_n", usage.get("completion_tokens", 0)),
        "predicted_tps": timings.get("predicted_per_second", 0.0),
        "draft_n": timings.get("draft_n", 0),
        "draft_accepted": timings.get("draft_n_accepted", 0),
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


def main() -> int:
    with open(REPO_ROOT / "configs" / "models.yaml") as f:
        models_cfg = yaml.safe_load(f)

    core_iq4 = str(GGUF_DIR / "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
    core_q4xl = str(GGUF_DIR / "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    engram_q8 = str(GGUF_DIR / "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file")
    engram_bf16 = str(GGUF_DIR / "engram/Qwen4-35B-A3B-engram-BF16.gguf_file")
    mmproj = str(GGUF_DIR / "mmproj-BF16.gguf")
    mtp_q8 = str(GGUF_DIR / "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")

    for req_file in [core_iq4, engram_q8, mmproj, mtp_q8]:
        if not Path(req_file).exists():
            console.print(f"[bold red]Missing required file:[/bold red] {req_file}")
            return 1

    baseline_vram_used, baseline_vram_free = query_vram_mib()
    console.print(
        f"[bold cyan]Baseline GPU VRAM:[/bold cyan] used={baseline_vram_used} MiB, "
        f"free={baseline_vram_free} MiB ({baseline_vram_free * 1.048576 / 1000:.1f} GB)"
    )

    coding_prompt = (
        "Write a clean, well-typed Python implementation of an LRU cache using a doubly-linked "
        "list and dictionary (do not use functools.lru_cache or OrderedDict). Include O(1) get, "
        "put, and a brief unit test verifying eviction order."
    )

    # --- 1. MTP & Engram Benchmark Matrix ---
    mtp_configs: list[tuple[str, list[str]]] = [
        ("UD-IQ4_XS + Engram Q8_0 | MTP OFF", ["-m", core_iq4, "--ple", engram_q8, "-c", "16384"]),
        (
            "UD-IQ4_XS + Engram Q8_0 | Built-in MTP (n=3)",
            ["-m", core_iq4, "--ple", engram_q8, "-c", "16384", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
        ),
        (
            "UD-IQ4_XS + Engram Q8_0 | mtp-Q8_0 (n=2)",
            ["-m", core_iq4, "--ple", engram_q8, "-c", "16384", "-md", mtp_q8, "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"],
        ),
        (
            "UD-IQ4_XS + Engram Q8_0 | mtp-Q8_0 (n=3)",
            ["-m", core_iq4, "--ple", engram_q8, "-c", "16384", "-md", mtp_q8, "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
        ),
        (
            "UD-IQ4_XS + Engram Q8_0 | mtp-Q8_0 (n=4)",
            ["-m", core_iq4, "--ple", engram_q8, "-c", "16384", "-md", mtp_q8, "--spec-type", "draft-mtp", "--spec-draft-n-max", "4"],
        ),
    ]
    if Path(engram_bf16).exists():
        mtp_configs.append(
            (
                "UD-IQ4_XS + Engram BF16 (lossless) | mtp-Q8_0 (n=3)",
                ["-m", core_iq4, "--ple", engram_bf16, "-c", "16384", "-md", mtp_q8, "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
            )
        )

    mtp_results = []
    console.rule("[bold cyan]1. MTP Speculative Decoding & Engram RAM Precision Matrix[/bold cyan]")
    for label, args in mtp_configs:
        console.print(f"[yellow]Running:[/yellow] {label}")
        with ManagedLlamaServer(args) as srv:
            # Warmup
            run_completion_bench(BENCH_PORT, "Say hello.", max_tokens=16, reasoning_effort="off")
            res = run_completion_bench(BENCH_PORT, coding_prompt, max_tokens=320, reasoning_effort="off")
            vram_used, _ = query_vram_mib()
            rss = srv.rss_gib()
            row = {
                "label": label,
                "prompt_tps": res["prompt_tps"],
                "decode_tps": res["predicted_tps"],
                "ttft_s": res["ttft_s"],
                "draft_n": res["draft_n"],
                "draft_acc": res["draft_accepted"],
                "vram_delta_gb": (vram_used - baseline_vram_used) * 1.048576 / 1000.0,
                "vram_total_gb": vram_used * 1.048576 / 1000.0,
                "rss_gib": rss,
            }
            mtp_results.append(row)
            console.print(
                f"  decode={row['decode_tps']:.1f} tok/s | prefill={row['prompt_tps']:.1f} tok/s | "
                f"VRAM={row['vram_total_gb']:.2f} GB (+{row['vram_delta_gb']:.2f}) | RAM={rss:.1f} GiB"
            )

    # --- 2. Context Scaling + FP16 vs q8_0 KV Cache Comparison ---
    console.rule("[bold cyan]2. Context Scaling (4K -> 64K) & FP16 vs q8_0 KV Cache[/bold cyan]")
    ctx_results = []
    # Pick highest context window that fits current live VRAM (prefer 64K, fall back to 32K)
    ctx_window = "65536"
    ctx_targets = [4096, 16384, 32768, 58000]
    try:
        with ManagedLlamaServer(
            ["-m", core_iq4, "--ple", engram_q8, "-c", ctx_window, "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
        ) as srv:
            vram_64k_fp16, _ = query_vram_mib()
            for ctx_len in ctx_targets:
                prompt = build_synthetic_prompt(ctx_len)
                res = run_completion_bench(BENCH_PORT, prompt, max_tokens=48, reasoning_effort="off")
                found = "QWEN4-BENCH-7391" in res["content"]
                row = {
                    "kv_type": f"f16 (ctx={ctx_window})",
                    "target_tokens": ctx_len,
                    "actual_prompt_n": res["prompt_n"],
                    "prompt_tps": res["prompt_tps"],
                    "decode_tps": res["predicted_tps"],
                    "ttft_s": res["ttft_s"],
                    "needle_ok": found,
                    "vram_total_gb": vram_64k_fp16 * 1.048576 / 1000.0,
                }
                ctx_results.append(row)
                console.print(
                    f"  [f16] prompt={res['prompt_n']} tok | prefill={res['prompt_tps']:.1f} tok/s | "
                    f"decode={res['predicted_tps']:.1f} tok/s | TTFT={res['ttft_s']:.2f}s | needle={found}"
                )
    except Exception as exc:
        console.print(f"  [yellow]64K FP16 server failed ({exc}); retrying with 32K context...[/yellow]")
        ctx_window = "32768"
        with ManagedLlamaServer(
            ["-m", core_iq4, "--ple", engram_q8, "-c", ctx_window, "-md", mtp_q8, "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
        ) as srv:
            vram_32k_fp16, _ = query_vram_mib()
            for ctx_len in [4096, 16384, 28000]:
                prompt = build_synthetic_prompt(ctx_len)
                res = run_completion_bench(BENCH_PORT, prompt, max_tokens=48, reasoning_effort="off")
                found = "QWEN4-BENCH-7391" in res["content"]
                ctx_results.append(
                    {
                        "kv_type": "f16 (ctx=32768 fallback)",
                        "target_tokens": ctx_len,
                        "actual_prompt_n": res["prompt_n"],
                        "prompt_tps": res["prompt_tps"],
                        "decode_tps": res["predicted_tps"],
                        "ttft_s": res["ttft_s"],
                        "needle_ok": found,
                        "vram_total_gb": vram_32k_fp16 * 1.048576 / 1000.0,
                    }
                )
                console.print(
                    f"  [f16-32K] prompt={res['prompt_n']} tok | prefill={res['prompt_tps']:.1f} tok/s | "
                    f"decode={res['predicted_tps']:.1f} tok/s | TTFT={res['ttft_s']:.2f}s | needle={found}"
                )

    # Isolated q8_0 KV test at same context window
    try:
        with ManagedLlamaServer(
            [
                "-m", core_iq4, "--ple", engram_q8, "-c", ctx_window,
                "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
                "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
            ]
        ) as srv:
            vram_q8, _ = query_vram_mib()
            q8_len = 32768 if ctx_window == "65536" else 28000
            prompt = build_synthetic_prompt(q8_len)
            res = run_completion_bench(BENCH_PORT, prompt, max_tokens=48, reasoning_effort="off")
            found = "QWEN4-BENCH-7391" in res["content"]
            ctx_results.append(
                {
                    "kv_type": f"q8_0 (ctx={ctx_window}, exp)",
                    "target_tokens": q8_len,
                    "actual_prompt_n": res["prompt_n"],
                    "prompt_tps": res["prompt_tps"],
                    "decode_tps": res["predicted_tps"],
                    "ttft_s": res["ttft_s"],
                    "needle_ok": found,
                    "vram_total_gb": vram_q8 * 1.048576 / 1000.0,
                }
            )
            console.print(
                f"  [q8_0 KV] prompt={res['prompt_n']} tok | prefill={res['prompt_tps']:.1f} tok/s | "
                f"decode={res['predicted_tps']:.1f} tok/s | VRAM={vram_q8 * 1.048576 / 1000:.2f} GB | needle={found}"
            )
    except Exception as exc:
        console.print(f"  [yellow]q8_0 KV test failed: {exc}[/yellow]")

    # --- 3. Feature Smoke Tests: reasoning_effort + Tool Calling ---
    console.rule("[bold cyan]3. Feature Smoke Tests: reasoning_effort + Coding Tool Calling[/bold cyan]")
    effort_results = []
    tool_call_ok = False
    tool_call_detail = ""
    with ManagedLlamaServer(
        ["-m", core_iq4, "--ple", engram_q8, "-c", "32768", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    ) as srv:
        math_code_prompt = (
            "Given an array of integers nums, how many subarrays have sum divisible by k? "
            "Provide the O(n) Python function and state the time complexity."
        )
        for eff in ["off", "low", "high", "xhigh"]:
            res = run_completion_bench(BENCH_PORT, math_code_prompt, max_tokens=1024, reasoning_effort=eff)
            effort_results.append(
                {
                    "effort": eff,
                    "reasoning_chars": len(res["reasoning"]),
                    "answer_chars": len(res["content"]),
                    "predicted_n": res["predicted_n"],
                    "decode_tps": res["predicted_tps"],
                    "total_s": res["total_s"],
                }
            )
            console.print(
                f"  effort={eff:5s} | reasoning={len(res['reasoning']):5d} chars | "
                f"answer={len(res['content']):4d} chars | tokens={res['predicted_n']:4d} | {res['predicted_tps']:.1f} tok/s"
            )

        # Tool-calling test via OpenAI SDK
        oai = OpenAI(base_url=f"http://127.0.0.1:{BENCH_PORT}/v1", api_key="local")
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from the local repository.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative file path"},
                            "start_line": {"type": "integer"},
                            "end_line": {"type": "integer"},
                        },
                        "required": ["path"],
                    },
                },
            }
        ]
        tc_resp = oai.chat.completions.create(
            model="qwen4",
            messages=[{"role": "user", "content": "Inspect lines 1 to 50 of `scripts/gpu_guard.py` using the available tool."}],
            tools=tools,
            tool_choice="auto",
            temperature=0.0,
            max_tokens=512,
            extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
        )
        msg = tc_resp.choices[0].message
        if msg.tool_calls:
            tc = msg.tool_calls[0]
            args_parsed = json.loads(tc.function.arguments)
            tool_call_ok = tc.function.name == "read_file" and "gpu_guard.py" in args_parsed.get("path", "")
            tool_call_detail = f"{tc.function.name}({args_parsed})"
        else:
            tool_call_detail = f"No tool call returned; content={msg.content!r}"
        console.print(f"  Tool call test: ok={tool_call_ok} -> {tool_call_detail}")

    # --- 4. Multimodal + MTP Coexistence Test ---
    console.rule("[bold cyan]4. Vision (--mmproj) + MTP Coexistence Verification[/bold cyan]")
    img_b64 = make_synthetic_code_image_b64()
    vision_mtp_status = ""
    vision_standalone_status = ""

    def test_vision_call(port: int) -> tuple[bool, str]:
        oai = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="local")
        resp = oai.chat.completions.create(
            model="qwen4",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                        {"type": "text", "text": "List the three colored shapes from left to right in one short sentence."},
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=256,
            extra_body={"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}},
        )
        txt = (resp.choices[0].message.content or "").strip()
        ok = all(w in txt.lower() for w in ("red", "blue", "green"))
        return ok, txt

    try:
        with ManagedLlamaServer(
            [
                "-m", core_iq4, "--ple", engram_q8, "--mmproj", mmproj,
                "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
                "-c", "16384",
            ]
        ) as srv:
            v_ok, v_txt = test_vision_call(BENCH_PORT)
            t_res = run_completion_bench(BENCH_PORT, coding_prompt, max_tokens=160, reasoning_effort="off")
            vision_mtp_status = (
                f"COMBINED OK={v_ok} | text_decode={t_res['predicted_tps']:.1f} tok/s | "
                f"draft_acc={t_res['draft_accepted']}/{t_res['draft_n']} | vision_reply={v_txt!r}"
            )
    except Exception as exc:
        vision_mtp_status = f"COMBINED FAILED: {exc}"
    console.print(f"  MTP + mmproj combined: {vision_mtp_status}")

    try:
        with ManagedLlamaServer(
            ["-m", core_iq4, "--ple", engram_q8, "--mmproj", mmproj, "-c", "16384"]
        ) as srv:
            v_ok, v_txt = test_vision_call(BENCH_PORT)
            vram_vis, _ = query_vram_mib()
            vision_standalone_status = (
                f"STANDALONE OK={v_ok} | VRAM={vram_vis * 1.048576 / 1000:.2f} GB | vision_reply={v_txt!r}"
            )
    except Exception as exc:
        vision_standalone_status = f"STANDALONE FAILED: {exc}"
    console.print(f"  mmproj standalone: {vision_standalone_status}")

    # --- 5. Optional Profile B Spot Check (if free VRAM >= 29.5 GB) ---
    profile_b_note = "Skipped (desktop open; free VRAM < 29.5 GB — close heavy browser tabs to run Profile B)."
    _, cur_free_mib = query_vram_mib()
    if Path(core_q4xl).exists() and Path(engram_bf16).exists() and (cur_free_mib * 1.048576 / 1000.0) >= 28.5:
        try:
            with ManagedLlamaServer(
                [
                    "-m", core_q4xl, "--ple", engram_bf16, "-c", "65536",
                    "-md", mtp_q8, "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
                ]
            ) as srv:
                res = run_completion_bench(BENCH_PORT, coding_prompt, max_tokens=256, reasoning_effort="off")
                vram_b, _ = query_vram_mib()
                profile_b_note = (
                    f"PASSED: decode={res['predicted_tps']:.1f} tok/s, prefill={res['prompt_tps']:.1f} tok/s, "
                    f"VRAM={vram_b * 1.048576 / 1000:.2f} GB, RAM={srv.rss_gib():.1f} GiB"
                )
        except Exception as exc:
            profile_b_note = f"FAILED with desktop open: {exc}"

    # --- Write Markdown Report ---
    report_path = REPO_ROOT / "reports" / "phase1_benchmarks.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    gguf_sha = models_cfg["models"]["qwen4_gguf"]["revision"]
    llama_tag = models_cfg["runtimes"]["llama_cpp"]["tag"]
    swap_tag = models_cfg["runtimes"]["llama_swap"]["tag"]

    lines = [
        "# Phase 1 Hardware & Feature Benchmark Report — `Qwen/Qwen4-35B-A3B`",
        "",
        f"- **Timestamp:** {now_utc}",
        f"- **Host:** `xiaodong-ThinkStation-P5` (RTX 5000 Ada 32 GiB · Xeon w7-2575X 22C/44T · 125 GiB DDR5)",
        f"- **Runtime:** `llama.cpp {llama_tag}` (Ubuntu CUDA 12.8) · `llama-swap {swap_tag}`",
        f"- **Pinned GGUF Revision:** `unsloth/Qwen4-35B-A3B-GGUF@{gguf_sha}`",
        f"- **Baseline Desktop VRAM:** `{baseline_vram_used} MiB` used / `{baseline_vram_free} MiB` (`{baseline_vram_free * 1.048576 / 1000:.1f} GB`) free",
        "",
        "## 1. MTP Speculative Decoding & RAM Engram Precision Matrix",
        "",
        "| Configuration | Prefill (tok/s) | Decode (tok/s) | TTFT (s) | Draft Accepted | Peak VRAM (GB) | Model ΔVRAM (GB) | Server RSS (GiB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in mtp_results:
        acc = f"{r['draft_acc']}/{r['draft_n']}" if r["draft_n"] else "—"
        lines.append(
            f"| {r['label']} | {r['prompt_tps']:.1f} | **{r['decode_tps']:.1f}** | {r['ttft_s']:.2f} | "
            f"{acc} | {r['vram_total_gb']:.2f} | +{r['vram_delta_gb']:.2f} | {r['rss_gib']:.1f} |"
        )

    lines += [
        "",
        "## 2. Context Scaling (Profile A, 64K Window) & FP16 vs. `q8_0` KV Cache",
        "",
        "| KV Cache | Prompt Tokens | Prefill (tok/s) | Decode (tok/s) | TTFT (s) | Needle Exact Match | Peak VRAM (GB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ctx_results:
        lines.append(
            f"| {r['kv_type']} | {r['actual_prompt_n']} | {r['prompt_tps']:.1f} | {r['decode_tps']:.1f} | "
            f"{r['ttft_s']:.2f} | {'PASS' if r['needle_ok'] else 'FAIL'} | {r['vram_total_gb']:.2f} |"
        )

    lines += [
        "",
        "## 3. Adaptive Reasoning Effort (`off` / `low` / `high` / `xhigh`)",
        "",
        "| `reasoning_effort` | Reasoning Chars | Answer Chars | Total Output Tokens | Decode (tok/s) | Wall Time (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in effort_results:
        lines.append(
            f"| `{r['effort']}` | {r['reasoning_chars']} | {r['answer_chars']} | "
            f"{r['predicted_n']} | {r['decode_tps']:.1f} | {r['total_s']:.2f} |"
        )

    lines += [
        "",
        "## 4. Coding Tool-Calling, Vision & Profile B Checks",
        "",
        f"- **Strict Coding Tool Call (`read_file`):** `{'PASS' if tool_call_ok else 'FAIL'}` — `{tool_call_detail}`",
        f"- **MTP + `--mmproj` Combined:** {vision_mtp_status}",
        f"- **Standalone `--mmproj` (`qwen4-vision`):** {vision_standalone_status}",
        f"- **Profile B (`UD-Q4_K_XL` + lossless `engram-BF16`):** {profile_b_note}",
        "",
    ]

    report_path.write_text("\n".join(lines))
    console.print(f"\n[bold green]Saved benchmark report to {report_path}[/bold green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
