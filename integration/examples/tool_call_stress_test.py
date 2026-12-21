#!/usr/bin/env python3
"""Phase 4 Live End-to-End Integration & Tool-Call Stress Test Suite.

Validates the entire `integration/qwen4_client/` SDK and coding-assistant examples live
against local `llama-swap` (`127.0.0.1:8080`):
  - Suite A: 10-case coding tool-calling schema adherence, discipline & retry recovery (`qwen4-daily`)
  - Suite B: Live coding agent CLI (`coding_agent_cli.py`) — real-repo read-only audit +
             isolated sandbox bugfix with live `edit_file` & `run_pytest` verification
  - Suite C: Multi-file repo Q&A & strict Pydantic `RefactorPlan` (`repo_qa_refactor.py`)
  - Suite D: Streaming TTFT (`stream_chat`) + hot-swapped native vision (`qwen4-vision`)

Outputs:
  - /mnt/data2/llm-store/eval_logs/phase4_integration.json
  - reports/phase4_integration.md
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from PIL import Image, ImageDraw
from rich.console import Console

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

load_dotenv(REPO_ROOT / ".env")
VAULT = Path(os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store"))
EVAL_DIR = VAULT / "eval_logs"

from integration.examples.coding_agent_cli import run_coding_agent  # noqa: E402
from integration.examples.repo_qa_refactor import run_repo_qa, run_repo_refactor  # noqa: E402
from integration.qwen4_client import Qwen4Client, Qwen4Config  # noqa: E402

console = Console()

STRESS_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a specific line range of a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path", "start_line", "end_line"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search code matching a pattern inside a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "directory": {"type": "string"},
                    "case_sensitive": {"type": "boolean"},
                },
                "required": ["pattern", "directory"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace a verbatim snippet inside a source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest on a path with optional maxfail limit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_path": {"type": "string"},
                    "maxfail": {"type": "integer"},
                    "verbose": {"type": "boolean"},
                },
                "required": ["target_path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Inspect working tree or staged git diff.",
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {"type": "string", "enum": ["working", "staged", "head"]},
                    "path": {"type": "string"},
                },
                "required": ["scope"],
                "additionalProperties": False,
            },
        },
    },
]


def _validate_tool_args(name: str, args: dict[str, Any]) -> tuple[bool, str]:
    spec_map = {t["function"]["name"]: t["function"]["parameters"] for t in STRESS_TOOLS}
    if name not in spec_map:
        return False, f"Unknown tool {name!r}"
    spec = spec_map[name]
    req = spec.get("required", [])
    props = spec.get("properties", {})
    for r in req:
        if r not in args:
            return False, f"Missing required arg {r!r}"
    for k, v in args.items():
        if k not in props:
            return False, f"Unexpected extra arg {k!r}"
        expected = props[k]["type"]
        if expected == "string" and not isinstance(v, str):
            return False, f"Arg {k!r} must be str, got {type(v).__name__}"
        if expected == "integer" and (not isinstance(v, int) or isinstance(v, bool)):
            return False, f"Arg {k!r} must be int, got {type(v).__name__}"
        if expected == "boolean" and not isinstance(v, bool):
            return False, f"Arg {k!r} must be bool, got {type(v).__name__}"
        if "enum" in props[k] and v not in props[k]["enum"]:
            return False, f"Arg {k!r}={v!r} not in enum {props[k]['enum']}"
    return True, "ok"


def run_suite_a_tool_stress(client: Qwen4Client) -> dict[str, Any]:
    console.rule("[bold cyan]Suite A: 10-Case Coding Tool-Call Stress Test (qwen4-daily)[/bold cyan]")
    sys_msg = {
        "role": "system",
        "content": (
            "You are a coding assistant with tools. Call the exact appropriate tool(s) ONLY when "
            "repository inspection, editing, testing, or git actions are needed. For pure conceptual "
            "or math questions that need no repository access, answer directly WITHOUT calling any tool."
        ),
    }

    cases: list[dict[str, Any]] = [
        {
            "id": "A01_read_range",
            "prompt": "Read lines 10 through 45 of `scripts/gpu_guard.py`.",
            "expect_tool": "read_file",
            "check": lambda tcs: (
                len(tcs) >= 1
                and tcs[0].name == "read_file"
                and "gpu_guard.py" in str(tcs[0].arguments.get("path", ""))
                and tcs[0].arguments.get("start_line") == 10
                and tcs[0].arguments.get("end_line") == 45
            ),
        },
        {
            "id": "A02_grep_scoped",
            "prompt": "Search case-sensitively for `Qwen4Client` inside the `integration` directory.",
            "expect_tool": "grep_search",
            "check": lambda tcs: (
                len(tcs) >= 1
                and tcs[0].name == "grep_search"
                and tcs[0].arguments.get("pattern") == "Qwen4Client"
                and "integration" in str(tcs[0].arguments.get("directory", ""))
                and tcs[0].arguments.get("case_sensitive") is True
            ),
        },
        {
            "id": "A03_edit_exact",
            "prompt": (
                "You already read `app/math_utils.py`, whose full content is:\n"
                "def add(a, b):\n    return a - b\n"
                "Call `edit_file` directly (no need to read again) to replace `return a - b` with `return a + b`."
            ),
            "expect_tool": "edit_file",
            "check": lambda tcs: (
                len(tcs) >= 1
                and tcs[0].name == "edit_file"
                and "math_utils.py" in str(tcs[0].arguments.get("path", ""))
                and "a - b" in str(tcs[0].arguments.get("target", ""))
                and "a + b" in str(tcs[0].arguments.get("replacement", ""))
            ),
        },
        {
            "id": "A04_run_tests_typed",
            "prompt": "Run pytest verbosely on `tests/test_router.py` stopping after 2 failures.",
            "expect_tool": "run_tests",
            "check": lambda tcs: (
                len(tcs) >= 1
                and tcs[0].name == "run_tests"
                and "test_router.py" in str(tcs[0].arguments.get("target_path", ""))
                and tcs[0].arguments.get("maxfail") == 2
                and tcs[0].arguments.get("verbose") is True
            ),
        },
        {
            "id": "A05_git_diff_enum",
            "prompt": "Check the staged git diff for `Makefile`.",
            "expect_tool": "git_diff",
            "check": lambda tcs: (
                len(tcs) >= 1
                and tcs[0].name == "git_diff"
                and tcs[0].arguments.get("scope") == "staged"
                and "Makefile" in str(tcs[0].arguments.get("path", ""))
            ),
        },
        {
            "id": "A06_parallel_reads",
            "prompt": (
                "In a single turn, read BOTH lines 1-30 of `configs/sampling.yaml` AND "
                "lines 1-30 of `configs/llama-swap.yaml` using parallel tool calls."
            ),
            "expect_tool": "read_file (x2)",
            "check": lambda tcs: (
                len(tcs) >= 2
                and all(tc.name == "read_file" for tc in tcs[:2])
                and any("sampling.yaml" in str(tc.arguments.get("path", "")) for tc in tcs)
                and any("llama-swap.yaml" in str(tc.arguments.get("path", "")) for tc in tcs)
            ),
        },
        {
            "id": "A07_no_tool_conceptual",
            "prompt": "In one sentence, what is the difference between a Python list and a tuple?",
            "expect_tool": "NONE",
            "check": lambda tcs: len(tcs) == 0,
        },
        {
            "id": "A08_no_tool_math",
            "prompt": "Compute 17 * 23 and reply with only the integer.",
            "expect_tool": "NONE",
            "check": lambda tcs: len(tcs) == 0,
        },
    ]

    records: list[dict[str, Any]] = []
    total_tool_calls = 0
    valid_json_calls = 0
    schema_valid_calls = 0
    decode_speeds: list[float] = []

    for c in cases:
        resp = client.chat(
            [sys_msg, {"role": "user", "content": c["prompt"]}],
            preset="deterministic_coding",
            reasoning_effort="low",
            tools=STRESS_TOOLS,
            tool_choice="auto",
            max_tokens=1024,
        )
        if resp.telemetry.decode_tok_per_s:
            decode_speeds.append(resp.telemetry.decode_tok_per_s)
        schema_errs: list[str] = []
        for tc in resp.tool_calls:
            total_tool_calls += 1
            if tc.parse_error is None:
                valid_json_calls += 1
                ok_s, err_s = _validate_tool_args(tc.name, tc.arguments)
                if ok_s:
                    schema_valid_calls += 1
                else:
                    schema_errs.append(err_s)
            else:
                schema_errs.append(tc.parse_error)

        passed = bool(c["check"](resp.tool_calls)) and not schema_errs
        if c["id"] == "A08_no_tool_math":
            passed = passed and ("391" in resp.content)
        records.append({
            "id": c["id"],
            "expect": c["expect_tool"],
            "n_calls": len(resp.tool_calls),
            "called": [tc.name for tc in resp.tool_calls],
            "schema_errors": schema_errs,
            "passed": passed,
            "latency_s": resp.telemetry.latency_s,
            "decode_tok_per_s": resp.telemetry.decode_tok_per_s,
        })
        mark = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
        console.print(f"  {mark} {c['id']:22s} | calls={[tc.name for tc in resp.tool_calls]} | {resp.telemetry.latency_s:.2f}s")

    # A09: Multi-turn preserve_thinking + tool synthesis (use `high` effort to verify live thinking trace)
    msgs_a9: list[dict[str, Any]] = [
        sys_msg,
        {"role": "user", "content": "Read lines 1-20 of `configs/models.yaml` and tell me which revision is pinned."},
    ]
    r9_1 = client.chat(msgs_a9, preset="deterministic_coding", reasoning_effort="high", preserve_thinking=True, tools=STRESS_TOOLS, max_tokens=1024)
    if r9_1.telemetry.decode_tok_per_s:
        decode_speeds.append(r9_1.telemetry.decode_tok_per_s)
    a9_ok = False
    a9_preserved = False
    if r9_1.tool_calls:
        tc0 = r9_1.tool_calls[0]
        total_tool_calls += 1
        ok_s, _ = _validate_tool_args(tc0.name, tc0.arguments)
        if tc0.parse_error is None:
            valid_json_calls += 1
        if ok_s:
            schema_valid_calls += 1
        amsg = r9_1.as_assistant_message(preserve_thinking=True)
        a9_preserved = "reasoning_content" in amsg
        msgs_a9.append(amsg)
        msgs_a9.append({
            "role": "tool",
            "tool_call_id": tc0.id,
            "name": tc0.name,
            "content": "models:\n  qwen4_gguf:\n    revision: 3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        })
        r9_2 = client.chat(msgs_a9, preset="deterministic_coding", reasoning_effort="high", preserve_thinking=True, tools=STRESS_TOOLS, max_tokens=1024)
        if r9_2.telemetry.decode_tok_per_s:
            decode_speeds.append(r9_2.telemetry.decode_tok_per_s)
        a9_ok = ok_s and a9_preserved and ("3260a77d" in r9_2.content) and len(r9_2.tool_calls) == 0
    records.append({
        "id": "A09_multiturn_preserve",
        "expect": "read_file -> synth",
        "n_calls": len(r9_1.tool_calls),
        "called": [tc.name for tc in r9_1.tool_calls],
        "schema_errors": [],
        "preserved_thinking": a9_preserved,
        "passed": a9_ok,
        "latency_s": round(r9_1.telemetry.latency_s + (r9_2.telemetry.latency_s if r9_1.tool_calls else 0.0), 3),
        "decode_tok_per_s": r9_1.telemetry.decode_tok_per_s,
    })
    console.print(f"  {'[green]PASS[/green]' if a9_ok else '[red]FAIL[/red]'} {'A09_multiturn_preserve':22s} | preserve_thinking={a9_preserved}")

    # A10: Error-feedback retry recovery
    msgs_a10: list[dict[str, Any]] = [
        sys_msg,
        {"role": "user", "content": "Read lines 1-20 of `configs/samplng.yaml` to check temperature."},
    ]
    r10_1 = client.chat(msgs_a10, preset="deterministic_coding", reasoning_effort="low", preserve_thinking=True, tools=STRESS_TOOLS, max_tokens=1024)
    a10_ok = False
    if r10_1.tool_calls:
        tc0 = r10_1.tool_calls[0]
        total_tool_calls += 1
        ok_s1, _ = _validate_tool_args(tc0.name, tc0.arguments)
        if tc0.parse_error is None:
            valid_json_calls += 1
        if ok_s1:
            schema_valid_calls += 1
        msgs_a10.append(r10_1.as_assistant_message(preserve_thinking=True))
        msgs_a10.append({
            "role": "tool",
            "tool_call_id": tc0.id,
            "name": tc0.name,
            "content": "FileNotFoundError: 'configs/samplng.yaml' does not exist. Did you mean 'configs/sampling.yaml'?",
        })
        r10_2 = client.chat(msgs_a10, preset="deterministic_coding", reasoning_effort="low", preserve_thinking=True, tools=STRESS_TOOLS, max_tokens=1024)
        if r10_2.tool_calls:
            tc1 = r10_2.tool_calls[0]
            total_tool_calls += 1
            ok_s2, _ = _validate_tool_args(tc1.name, tc1.arguments)
            if tc1.parse_error is None:
                valid_json_calls += 1
            if ok_s2:
                schema_valid_calls += 1
            a10_ok = ok_s2 and tc1.name == "read_file" and "configs/sampling.yaml" in str(tc1.arguments.get("path", ""))
    records.append({
        "id": "A10_error_retry_recovery",
        "expect": "retry->sampling.yaml",
        "n_calls": len(r10_1.tool_calls),
        "called": [tc.name for tc in r10_1.tool_calls],
        "schema_errors": [],
        "passed": a10_ok,
        "latency_s": round(r10_1.telemetry.latency_s + (r10_2.telemetry.latency_s if r10_1.tool_calls else 0.0), 3),
        "decode_tok_per_s": r10_1.telemetry.decode_tok_per_s,
    })
    console.print(f"  {'[green]PASS[/green]' if a10_ok else '[red]FAIL[/red]'} {'A10_error_retry_recovery':22s} | recovered={a10_ok}")

    n_pass = sum(1 for r in records if r["passed"])
    return {
        "cases": records,
        "passed": n_pass,
        "total": len(records),
        "total_tool_calls": total_tool_calls,
        "json_parse_rate_pct": round(100.0 * valid_json_calls / max(1, total_tool_calls), 1),
        "schema_adherence_pct": round(100.0 * schema_valid_calls / max(1, total_tool_calls), 1),
        "mean_decode_tok_per_s": round(sum(decode_speeds) / len(decode_speeds), 2) if decode_speeds else None,
    }


def run_suite_b_live_agent(client: Qwen4Client) -> dict[str, Any]:
    console.rule("[bold cyan]Suite B: Live Coding Agent End-to-End (Real Repo + Sandbox Bugfix)[/bold cyan]")

    # B1: Read-only audit against this actual repo (high effort verifies live preserve_thinking across tool turns)
    b1_res = run_coding_agent(
        task=(
            "Inspect this repository to find: (1) what port `make serve` listens on in `Makefile`, and "
            "(2) the exact minimum VRAM threshold (in GB) configured for mode `'inspect'` in `scripts/gpu_guard.py`. "
            "Cite exact file paths and line numbers."
        ),
        workspace=REPO_ROOT,
        client=client,
        reasoning_effort="high",
        preserve_thinking=True,
        allow_write=False,
        allow_exec=False,
        max_turns=6,
        verbose=True,
    )
    b1_pass = (
        b1_res.success
        and len(b1_res.tool_history) >= 2
        and b1_res.preserved_thinking_turns >= 1
        and "8080" in b1_res.final_answer
        and "19.5" in b1_res.final_answer
        and "gpu_guard.py" in b1_res.final_answer
    )

    # B2: Isolated sandbox bugfix with real `edit_file` + `run_pytest` (no hint comment!)
    with tempfile.TemporaryDirectory(prefix="qwen4_agent_sandbox_") as tmpdir:
        sb = Path(tmpdir)
        (sb / "metrics.py").write_text(
            '"""Simple portfolio risk metrics module."""\n\n'
            "def max_drawdown(equity_curve: list[float]) -> float:\n"
            '    """Return maximum peak-to-trough fractional drawdown in [0.0, 1.0]."""\n'
            "    if not equity_curve:\n"
            "        return 0.0\n"
            "    peak = equity_curve[0]\n"
            "    worst = 0.0\n"
            "    for val in equity_curve:\n"
            "        if val > peak:\n"
            "            peak = val\n"
            "        dd = (peak - val) / val if val > 0 else 0.0\n"
            "        if dd > worst:\n"
            "            worst = dd\n"
            "    return worst\n",
            encoding="utf-8",
        )
        (sb / "test_metrics.py").write_text(
            "import pytest\n"
            "from metrics import max_drawdown\n\n"
            "def test_max_drawdown_half_drop():\n"
            "    assert max_drawdown([100.0, 120.0, 60.0, 90.0]) == pytest.approx(0.5)\n\n"
            "def test_max_drawdown_monotonic():\n"
            "    assert max_drawdown([10.0, 20.0, 30.0]) == 0.0\n\n"
            "def test_max_drawdown_empty():\n"
            "    assert max_drawdown([]) == 0.0\n",
            encoding="utf-8",
        )

        b2_res = run_coding_agent(
            task=(
                "Run pytest in this workspace, read the failing test and source file, "
                "fix the bug in `metrics.py` with `edit_file`, and re-run `run_pytest` to confirm all tests pass."
            ),
            workspace=sb,
            client=client,
            reasoning_effort="low",
            preserve_thinking=True,
            allow_write=True,
            allow_exec=True,
            max_turns=8,
            verbose=True,
        )
        verify = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(sb),
            capture_output=True,
            text=True,
            timeout=30,
        )
        b2_independent_pytest_pass = verify.returncode == 0
        used_edit = any(r.tool_name == "edit_file" and r.ok for r in b2_res.tool_history)
        used_pytest = any(r.tool_name == "run_pytest" and r.ok for r in b2_res.tool_history)
        b2_pass = b2_res.success and used_edit and used_pytest and b2_independent_pytest_pass

    console.print(
        f"  Suite B Summary: B1_repo_audit={'[green]PASS[/green]' if b1_pass else '[red]FAIL[/red]'} | "
        f"B2_sandbox_bugfix={'[green]PASS[/green]' if b2_pass else '[red]FAIL[/red]'}"
    )
    return {
        "b1_repo_audit": {
            "passed": b1_pass,
            "turns": b1_res.turns,
            "n_tool_calls": len(b1_res.tool_history),
            "tools_used": [r.tool_name for r in b1_res.tool_history],
            "preserved_thinking_turns": b1_res.preserved_thinking_turns,
            "latency_s": b1_res.total_latency_s,
            "decode_tok_per_s": b1_res.mean_decode_tok_per_s,
            "answer_preview": b1_res.final_answer[:400],
        },
        "b2_sandbox_bugfix": {
            "passed": b2_pass,
            "independent_pytest_exit0": b2_independent_pytest_pass,
            "turns": b2_res.turns,
            "n_tool_calls": len(b2_res.tool_history),
            "tools_used": [r.tool_name for r in b2_res.tool_history],
            "preserved_thinking_turns": b2_res.preserved_thinking_turns,
            "latency_s": b2_res.total_latency_s,
            "decode_tok_per_s": b2_res.mean_decode_tok_per_s,
            "answer_preview": b2_res.final_answer[:400],
        },
    }


def run_suite_c_repo_qa_refactor(client: Qwen4Client) -> dict[str, Any]:
    console.rule("[bold cyan]Suite C: Multi-File Repo Q&A & Structured Pydantic RefactorPlan[/bold cyan]")

    # C1: Multi-file Repo Q&A on actual project files
    ans, packed_qa, tel_qa = run_repo_qa(
        ["configs/sampling.yaml", "configs/llama-swap.yaml", "integration/qwen4_client/config.py"],
        question=(
            "Why does `SamplingPreset` force `enable_thinking=False` when `reasoning_effort=='off'`, "
            "and which 3 model profiles are defined in `configs/llama-swap.yaml`? Cite exact files."
        ),
        workspace_root=REPO_ROOT,
        client=client,
        effort="low",
    )
    c1_pass = (
        "qwen4-daily" in ans
        and "qwen4-vision" in ans
        and "qwen4-max" in ans
        and ("500" in ans or "conflict" in ans.lower() or "reject" in ans.lower())
    )
    console.print(f"  {'[green]PASS[/green]' if c1_pass else '[red]FAIL[/red]'} C1_repo_qa ({len(packed_qa.files)} files, ~{packed_qa.approx_tokens} tok, {tel_qa['latency_s']}s)")

    # C2: Structured Pydantic RefactorPlan applied inside a scratch workspace
    with tempfile.TemporaryDirectory(prefix="qwen4_refactor_sandbox_") as tmpdir:
        sb = Path(tmpdir)
        helper = sb / "cache_key.py"
        helper.write_text(
            "def make_cache_key(model: str, prompt: str) -> str:\n"
            "    return model + ':' + prompt\n",
            encoding="utf-8",
        )
        plan, diffs, packed_rf, tel_rf = run_repo_refactor(
            ["cache_key.py"],
            instruction=(
                "Refactor `make_cache_key` in `cache_key.py` to hash `prompt` with `hashlib.sha256` "
                "(taking the first 16 hex chars) so keys stay short and deterministic. "
                "Import `hashlib` at the top of `cache_key.py`."
            ),
            workspace_root=sb,
            client=client,
            effort="low",
            apply_changes=True,
        )
        updated_src = helper.read_text(encoding="utf-8")
        compiles = False
        behavior_ok = False
        try:
            ast.parse(updated_src)
            compiles = True
            ns: dict[str, Any] = {}
            exec(compile(updated_src, str(helper), "exec"), ns)
            k1 = ns["make_cache_key"]("qwen4", "hello world")
            k2 = ns["make_cache_key"]("qwen4", "hello world")
            k3 = ns["make_cache_key"]("qwen4", "different")
            behavior_ok = isinstance(k1, str) and k1 == k2 and k1 != k3 and "hello world" not in k1
        except Exception:
            pass
        c2_pass = bool(plan.edits) and compiles and behavior_ok

    console.print(
        f"  {'[green]PASS[/green]' if c2_pass else '[red]FAIL[/red]'} C2_pydantic_refactor "
        f"(edits={len(plan.edits)}, compiles={compiles}, behavior_ok={behavior_ok}, {tel_rf['latency_s']}s)"
    )
    return {
        "c1_repo_qa": {
            "passed": c1_pass,
            "files_packed": packed_qa.files,
            "approx_tokens": packed_qa.approx_tokens,
            "latency_s": tel_qa["latency_s"],
            "decode_tok_per_s": tel_qa["decode_tok_per_s"],
            "answer_preview": ans[:400],
        },
        "c2_pydantic_refactor": {
            "passed": c2_pass,
            "n_edits": len(plan.edits),
            "compiles": compiles,
            "behavior_ok": behavior_ok,
            "summary": plan.summary,
            "diff_preview": "\n".join(diffs)[:500],
            "latency_s": tel_rf["latency_s"],
            "decode_tok_per_s": tel_rf["decode_tok_per_s"],
        },
    }


def _make_telemetry_png() -> bytes:
    img = Image.new("RGB", (640, 220), color=(18, 24, 38))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(16, 16), (624, 204)], outline=(56, 189, 248), width=3)
    draw.text((36, 40), "QWEN4 LOCAL BENCHMARK CARD", fill=(248, 250, 252))
    draw.text((36, 86), "GPU: RTX 5000 Ada", fill=(125, 211, 252))
    draw.text((36, 126), "MTP SPEED: 173.4 tok/s", fill=(52, 211, 153))
    draw.text((36, 166), "STATUS: HEALTHY", fill=(250, 204, 21))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def run_suite_d_stream_and_vision(client: Qwen4Client, run_vision: bool = True) -> dict[str, Any]:
    console.rule("[bold cyan]Suite D: Streaming TTFT (qwen4-daily) & Native Vision (qwen4-vision)[/bold cyan]")

    # D1: Streaming TTFT + reasoning/content delta check
    r_chunks = 0
    c_chunks = 0
    final_resp = None
    for ch in client.stream_chat(
        [{"role": "user", "content": "Write a 3-line Python function `clamp(x, lo, hi)`."}],
        preset="thinking_fast",
        reasoning_effort="low",
        max_tokens=512,
    ):
        if ch.reasoning_delta:
            r_chunks += 1
        if ch.content_delta:
            c_chunks += 1
        if ch.done:
            final_resp = ch.final_response

    d1_pass = (
        final_resp is not None
        and r_chunks > 0
        and c_chunks > 0
        and "def clamp" in final_resp.content
    )
    console.print(
        f"  {'[green]PASS[/green]' if d1_pass else '[red]FAIL[/red]'} D1_streaming_ttft | "
        f"TTFT={final_resp.telemetry.ttft_s if final_resp else None}s | "
        f"decode={final_resp.telemetry.decode_tok_per_s if final_resp else None} tok/s | "
        f"r_chunks={r_chunks}, c_chunks={c_chunks}"
    )

    out: dict[str, Any] = {
        "d1_streaming": {
            "passed": d1_pass,
            "reasoning_chunks": r_chunks,
            "content_chunks": c_chunks,
            "ttft_s": final_resp.telemetry.ttft_s if final_resp else None,
            "latency_s": final_resp.telemetry.latency_s if final_resp else None,
            "decode_tok_per_s": final_resp.telemetry.decode_tok_per_s if final_resp else None,
        }
    }

    if run_vision:
        png_bytes = _make_telemetry_png()
        v_resp = client.analyze_image(
            png_bytes,
            prompt="Read the three exact field values shown on this benchmark card: GPU, MTP SPEED, and STATUS.",
            mime_type="image/png",
            preset="non_thinking",
            max_tokens=256,
        )
        txt = v_resp.content
        d2_pass = ("5000" in txt) and ("173.4" in txt) and ("HEALTHY" in txt.upper())
        console.print(
            f"  {'[green]PASS[/green]' if d2_pass else '[red]FAIL[/red]'} D2_vision_hotswap | "
            f"latency={v_resp.telemetry.latency_s}s | decode={v_resp.telemetry.decode_tok_per_s} tok/s"
        )
        out["d2_vision"] = {
            "passed": d2_pass,
            "model": v_resp.telemetry.model,
            "latency_s": v_resp.telemetry.latency_s,
            "decode_tok_per_s": v_resp.telemetry.decode_tok_per_s,
            "response_preview": txt[:300],
        }
    return out


def build_phase4_report(payload: dict[str, Any]) -> str:
    now_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    sa = payload["suite_a_tool_stress"]
    sb = payload["suite_b_live_agent"]
    sc = payload["suite_c_repo_qa_refactor"]
    sd = payload["suite_d_stream_and_vision"]

    lines = [
        "# Phase 4 Local Coding Assistant Integration & Verification Report — `Qwen/Qwen4-35B-A3B`",
        "",
        f"- **Timestamp:** {now_utc}",
        f"- **Gateway Endpoint:** `{payload['base_url']}` (`llama-swap v285` + `llama.cpp b13559` native CUDA 12.8)",
        "- **SDK Package:** [`integration/qwen4_client/`](../integration/qwen4_client/__init__.py) · Official Qwen4 presets (`configs/sampling.yaml`), `preserve_thinking` multi-turn support, GBNF Pydantic structured outputs, streaming TTFT, and native vision.",
        "- **Examples:** [`coding_agent_cli.py`](../integration/examples/coding_agent_cli.py) · [`repo_qa_refactor.py`](../integration/examples/repo_qa_refactor.py) · [`tool_call_stress_test.py`](../integration/examples/tool_call_stress_test.py)",
        "",
        "---",
        "",
        "## 1. Overall Verification Summary",
        "",
        "| Suite | Check | Status | Key Metric |",
        "| :--- | :--- | :---: | :--- |",
        f"| **Suite A** | 10-Case Coding Tool-Call Stress Test | **{'PASS' if sa['passed'] == sa['total'] else 'PARTIAL'}** ({sa['passed']}/{sa['total']}) | JSON Parse: **{sa['json_parse_rate_pct']}%** · Schema Adherence: **{sa['schema_adherence_pct']}%** · Mean Decode: `{sa['mean_decode_tok_per_s']} tok/s` |",
        f"| **Suite B1** | Live Coding Agent — Real Repo Audit | **{'PASS' if sb['b1_repo_audit']['passed'] else 'FAIL'}** | `{sb['b1_repo_audit']['n_tool_calls']}` tool calls · `{sb['b1_repo_audit']['preserved_thinking_turns']}` preserved-thinking turns · `{sb['b1_repo_audit']['latency_s']}s` (`{sb['b1_repo_audit']['decode_tok_per_s']} tok/s`) |",
        f"| **Suite B2** | Live Coding Agent — Sandbox Bugfix + `pytest` | **{'PASS' if sb['b2_sandbox_bugfix']['passed'] else 'FAIL'}** | `{sb['b2_sandbox_bugfix']['n_tool_calls']}` tool calls (`edit_file` + `run_pytest`) · Independent `pytest` exit 0: **`{sb['b2_sandbox_bugfix']['independent_pytest_exit0']}`** · `{sb['b2_sandbox_bugfix']['latency_s']}s` |",
        f"| **Suite C1** | Multi-File Repo Q&A (`repo_qa_refactor.py`) | **{'PASS' if sc['c1_repo_qa']['passed'] else 'FAIL'}** | Packed `{len(sc['c1_repo_qa']['files_packed'])}` files (~`{sc['c1_repo_qa']['approx_tokens']}` tok) · `{sc['c1_repo_qa']['latency_s']}s` (`{sc['c1_repo_qa']['decode_tok_per_s']} tok/s`) |",
        f"| **Suite C2** | Strict Pydantic `RefactorPlan` + Diff Apply | **{'PASS' if sc['c2_pydantic_refactor']['passed'] else 'FAIL'}** | `{sc['c2_pydantic_refactor']['n_edits']}` edit(s) · Compiles: `{sc['c2_pydantic_refactor']['compiles']}` · Behavior Verified: `{sc['c2_pydantic_refactor']['behavior_ok']}` · `{sc['c2_pydantic_refactor']['latency_s']}s` |",
        f"| **Suite D1** | Streaming Chat + Reasoning Deltas | **{'PASS' if sd['d1_streaming']['passed'] else 'FAIL'}** | TTFT: **`{sd['d1_streaming']['ttft_s']}s`** · Decode: **`{sd['d1_streaming']['decode_tok_per_s']} tok/s`** (`{sd['d1_streaming']['reasoning_chunks']}` think + `{sd['d1_streaming']['content_chunks']}` content chunks) |",
    ]
    if "d2_vision" in sd:
        dv = sd["d2_vision"]
        lines.append(
            f"| **Suite D2** | Hot-Swapped Multimodal Vision (`qwen4-vision`) | **{'PASS' if dv['passed'] else 'FAIL'}** | Latency (incl. swap): `{dv['latency_s']}s` · Decode: **`{dv['decode_tok_per_s']} tok/s`** |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Suite A — Tool-Calling Schema Adherence Breakdown",
        "",
        "| Case | Expected Tool Behavior | Calls Emitted | Result | Latency (s) | Decode (tok/s) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for r in sa["cases"]:
        lines.append(
            f"| `{r['id']}` | `{r['expect']}` | `{r['called']}` | **{'PASS' if r['passed'] else 'FAIL'}** | "
            f"{r['latency_s']:.2f} | {r['decode_tok_per_s']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Suite B — Live Coding Agent Execution Traces",
        "",
        "### B1. Real-Repository Audit (`workspace = /home/xiaodong/workspace/llm`, read-only)",
        f"- **Tools Invoked:** `{sb['b1_repo_audit']['tools_used']}`",
        f"- **Preserved-Thinking Turns:** `{sb['b1_repo_audit']['preserved_thinking_turns']}`",
        f"- **Answer Excerpt:** {sb['b1_repo_audit']['answer_preview'].replace(chr(10), ' ')}",
        "",
        "### B2. Isolated Sandbox Bugfix (`allow_write=True`, `allow_exec=True`)",
        f"- **Tools Invoked:** `{sb['b2_sandbox_bugfix']['tools_used']}`",
        f"- **Independent `pytest` Verification:** `{'PASS (exit 0)' if sb['b2_sandbox_bugfix']['independent_pytest_exit0'] else 'FAIL'}`",
        f"- **Answer Excerpt:** {sb['b2_sandbox_bugfix']['answer_preview'].replace(chr(10), ' ')}",
        "",
        "---",
        "",
        "## 4. Suite C & D — Structured Refactoring & Vision Verification",
        "",
        f"- **C2 Pydantic Refactor Summary:** {sc['c2_pydantic_refactor']['summary']}",
    ]
    if "d2_vision" in sd:
        lines.append(
            f"- **D2 `qwen4-vision` OCR/Telemetry Extraction:** {sd['d2_vision']['response_preview'].replace(chr(10), ' ')}"
        )
    lines.append("")
    return "\n".join(lines)


def _start_llama_swap() -> subprocess.Popen:
    guard = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "gpu_guard.py"), "--mode", "serve"],
        cwd=str(REPO_ROOT),
        check=False,
    )
    if guard.returncode != 0:
        raise RuntimeError("gpu_guard --mode serve failed; free VRAM before running integration tests.")

    log_path = VAULT / "eval_logs" / "llama_swap_phase4.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(
        [
            "/mnt/data2/llm-store/bin/llama-swap",
            "-config",
            str(REPO_ROOT / "configs" / "llama-swap.yaml"),
            "-listen",
            "127.0.0.1:8080",
        ],
        cwd=str(REPO_ROOT),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    cli = Qwen4Client(Qwen4Config())
    for _ in range(30):
        if cli.health(timeout_s=2.0).get("ok"):
            return proc
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"llama-swap did not become healthy on 127.0.0.1:8080 (see {log_path})")


def _stop_llama_swap(proc: subprocess.Popen | None) -> None:
    if proc is not None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "gpu_guard.py"), "--mode", "stop"],
        cwd=str(REPO_ROOT),
        check=False,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4 Live Qwen4 Integration & Tool-Call Stress Suite")
    parser.add_argument("--auto-serve", action="store_true", help="Start and cleanly stop llama-swap around tests")
    parser.add_argument("--skip-vision", action="store_true", help="Skip qwen4-vision hot-swap test")
    args = parser.parse_args()

    client = Qwen4Client(Qwen4Config())
    proc: subprocess.Popen | None = None
    started_here = False
    if not client.health().get("ok"):
        if not args.auto_serve:
            console.print("[red]llama-swap is not running at 127.0.0.1:8080.[/red] Start with `make serve` or pass `--auto-serve`.")
            return 1
        console.print("[yellow]Starting llama-swap on 127.0.0.1:8080 for Phase 4 verification...[/yellow]")
        proc = _start_llama_swap()
        started_here = True

    try:
        sa = run_suite_a_tool_stress(client)
        sb = run_suite_b_live_agent(client)
        sc = run_suite_c_repo_qa_refactor(client)
        sd = run_suite_d_stream_and_vision(client, run_vision=not args.skip_vision)

        payload = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "base_url": client.config.base_url,
            "suite_a_tool_stress": sa,
            "suite_b_live_agent": sb,
            "suite_c_repo_qa_refactor": sc,
            "suite_d_stream_and_vision": sd,
        }
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        out_json = EVAL_DIR / "phase4_integration.json"
        out_json.write_text(json.dumps(payload, indent=2))

        md = build_phase4_report(payload)
        out_md = REPO_ROOT / "reports" / "phase4_integration.md"
        out_md.write_text(md)
        console.print(f"\n[bold green]Saved Phase 4 results -> {out_json} and {out_md}[/bold green]")

        all_ok = (
            sa["passed"] == sa["total"]
            and sb["b1_repo_audit"]["passed"]
            and sb["b2_sandbox_bugfix"]["passed"]
            and sc["c1_repo_qa"]["passed"]
            and sc["c2_pydantic_refactor"]["passed"]
            and sd["d1_streaming"]["passed"]
            and (sd.get("d2_vision", {"passed": True})["passed"])
        )
        return 0 if all_ok else 1
    finally:
        if started_here:
            console.print("[dim]Stopping temporary llama-swap server cleanly...[/dim]")
            _stop_llama_swap(proc)


if __name__ == "__main__":
    sys.exit(main())
