#!/usr/bin/env python3
"""Experiment 2.2: Inspect AI coding & reasoning-effort Pareto evaluation.

Evaluates Qwen/Qwen4-35B-A3B (UD-IQ4_XS + engram-Q8_0 + built-in MTP n=3) across
all 4 reasoning_effort tiers (`off`, `low`, `high`, `xhigh`) on 16 coding-assistant tasks:
  - 4 algorithmic code generation tasks (executed in isolated Python subprocesses)
  - 4 subtle bug-fixing & refactoring tasks (verified by unit tests in subprocesses)
  - 4 strict coding tool-call / JSON schema tasks (exact schema & argument validation)
  - 4 long-context (~22K token) multi-file repo retrieval & cross-file dependency tasks

Writes native Inspect AI `.eval` logs to /mnt/data2/llm-store/eval_logs/inspect_effort
(viewable via `make inspect-view`), structured summary JSON, and Plotly Pareto chart.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import plotly.graph_objects as go
from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer
from inspect_ai.solver import TaskState, generate, system_message
from plotly.subplots import make_subplots
from rich.console import Console

console = Console()
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
VAULT = Path(os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store"))
LLAMA_DIR = VAULT / "bin" / "llama-cpp"
CUDART_DIR = VAULT / "bin" / "cudart"
GGUF_DIR = VAULT / "gguf" / "qwen4-35b-a3b"
EVAL_DIR = VAULT / "eval_logs"
INSPECT_LOG_DIR = EVAL_DIR / "inspect_effort"
SERVER_PORT = 18083


def extract_python_code(text: str) -> str:
    """Extract the last fenced Python code block, or fall back to raw text."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def extract_json_object(text: str) -> dict | None:
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = blocks[::-1] + [text.strip()]
    for cand in candidates:
        cand = cand.strip()
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            m = re.search(r"\{.*\}", cand, flags=re.DOTALL)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    pass
    return None


def run_python_tests_isolated(code: str, test_harness: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    """Execute model code + test harness in an isolated subprocess with -I and strict timeout."""
    full_script = code + "\n\n" + textwrap.dedent(test_harness)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full_script)
        tmp_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={"PATH": ""},
        )
        if proc.returncode == 0:
            return True, "All assertions passed."
        err = (proc.stderr or proc.stdout).strip()[-400:]
        return False, f"Exit {proc.returncode}: {err}"
    except subprocess.TimeoutExpired:
        return False, f"Timed out after {timeout_s}s"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def build_synthetic_repo(needle_idx: int) -> tuple[str, str]:
    """Generate a ~20K–24K token multi-file Python repository with a cross-file query."""
    filler_mod = textwrap.dedent(
        """\
        # File: services/worker_{i:03d}.py
        from dataclasses import dataclass
        from typing import Sequence

        @dataclass
        class JobMetric_{i:03d}:
            job_id: str
            latency_ms: float
            retries: int = 0

        def aggregate_worker_{i:03d}(items: Sequence[JobMetric_{i:03d}], cap: float = 250.0) -> dict[str, float]:
            if not items:
                return {{"count": 0.0, "mean_ms": 0.0, "max_ms": 0.0}}
            bounded = [min(x.latency_ms, cap) for x in items]
            return {{
                "count": float(len(bounded)),
                "mean_ms": sum(bounded) / len(bounded),
                "max_ms": max(bounded),
            }}
        """
    )

    # ~180 modules * ~120 tokens ~= 21.6K tokens
    n_mods = 175
    scenarios = [
        (
            28,
            "services/auth_policy.py",
            'TOKEN_ROTATION_EPOCH = "EPOCH-4819-DELTA"\nDEFAULT_SIGNER = "ed25519-v4"\n',
            132,
            "services/gateway_config.py",
            'from services.auth_policy import TOKEN_ROTATION_EPOCH\nACTIVE_KEY_PREFIX = f"gw::{TOKEN_ROTATION_EPOCH}::prod"\n',
            "What is the exact runtime value of `ACTIVE_KEY_PREFIX` defined in `services/gateway_config.py`? Reply with ONLY the string value.",
            "gw::EPOCH-4819-DELTA::prod",
        ),
        (
            51,
            "services/billing_limits.py",
            "BASE_QUOTA_UNITS = 350\nBURST_MULTIPLIER = 4\n",
            149,
            "services/rate_limiter.py",
            "from services.billing_limits import BASE_QUOTA_UNITS, BURST_MULTIPLIER\nMAX_BURST_REQUESTS = BASE_QUOTA_UNITS * BURST_MULTIPLIER + 75\n",
            "What is the exact integer value of `MAX_BURST_REQUESTS` in `services/rate_limiter.py`? Reply with ONLY the integer.",
            "1475",
        ),
        (
            74,
            "services/cache_flags.py",
            "ENABLE_LEGACY_EVICTION = False\nFALLBACK_TTL_SECONDS = 900\nPRIMARY_TTL_SECONDS = 420\n",
            118,
            "services/cache_router.py",
            "from services.cache_flags import ENABLE_LEGACY_EVICTION, FALLBACK_TTL_SECONDS, PRIMARY_TTL_SECONDS\nEFFECTIVE_TTL = FALLBACK_TTL_SECONDS if ENABLE_LEGACY_EVICTION else PRIMARY_TTL_SECONDS * 2\n",
            "What is the exact integer value of `EFFECTIVE_TTL` in `services/cache_router.py`? Reply with ONLY the integer.",
            "840",
        ),
        (
            39,
            "services/feature_gates.py",
            'PIPELINE_CODENAME = "ORION"\nSHARD_COUNT = 16\n',
            161,
            "services/scheduler.py",
            'from services.feature_gates import PIPELINE_CODENAME, SHARD_COUNT\nTOPIC_NAME = f"{PIPELINE_CODENAME.lower()}-shards-{SHARD_COUNT // 2}"\n',
            "What is the exact runtime string value of `TOPIC_NAME` in `services/scheduler.py`? Reply with ONLY the string value.",
            "orion-shards-8",
        ),
    ]
    pos1, fname1, body1, pos2, fname2, body2, question, answer = scenarios[needle_idx]
    chunks: list[str] = []
    for i in range(n_mods):
        if i == pos1:
            chunks.append(f"# File: {fname1}\n{body1}\n")
        if i == pos2:
            chunks.append(f"# File: {fname2}\n{body2}\n")
        chunks.append(filler_mod.format(i=i))

    prompt = (
        "Inspect the following multi-file Python repository dump carefully.\n\n"
        + "\n".join(chunks)
        + f"\nQuestion: {question}"
    )
    return prompt, answer


def build_samples() -> list[Sample]:
    samples: list[Sample] = []

    # --- 1. Algorithmic Code Generation (4 tasks) ---
    codegen_specs = [
        (
            "codegen_merge_intervals",
            "Write a Python function `merge_weighted_intervals(intervals: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]` "
            "that merges overlapping or touching closed intervals `(start, end, weight)` (where `[a, b]` and `[b, c]` DO merge) "
            "and sums the weights of merged intervals. Return the merged intervals sorted by start. Output only a Python code block.",
            """
            assert merge_weighted_intervals([]) == []
            assert merge_weighted_intervals([(5, 7, 2), (1, 3, 4), (3, 5, 1)]) == [(1, 7, 7)]
            assert merge_weighted_intervals([(1, 2, 10), (4, 6, 5), (5, 8, 3), (10, 12, 1)]) == [(1, 2, 10), (4, 8, 8), (10, 12, 1)]
            assert merge_weighted_intervals([(1, 10, 2), (2, 3, 5), (4, 8, 1)]) == [(1, 10, 8)]
            """,
        ),
        (
            "codegen_toposort_lex",
            "Write a Python function `lex_toposort(n: int, edges: list[tuple[int, int]]) -> list[int] | None` "
            "that returns the lexicographically smallest topological ordering of nodes `0..n-1` given directed edges `(u, v)` meaning `u` precedes `v`. "
            "Handle duplicate edges gracefully and return `None` if a cycle exists. Output only a Python code block.",
            """
            assert lex_toposort(4, [(2, 0), (2, 1), (1, 3), (0, 3)]) == [2, 0, 1, 3]
            assert lex_toposort(3, [(0, 1), (1, 2), (2, 0)]) is None
            assert lex_toposort(4, [(3, 1), (3, 1), (2, 0)]) == [2, 0, 3, 1]
            assert lex_toposort(0, []) == []
            """,
        ),
        (
            "codegen_min_window_subseq",
            "Write a Python function `min_window_substring(s: str, t: str) -> str` that returns the smallest substring of `s` "
            "containing all characters of `t` (with multiplicities). Return `\"\"` if no such window exists; on ties return the leftmost. "
            "Must run in O(|s| + |t|) time. Output only a Python code block.",
            """
            assert min_window_substring("ADOBECODEBANC", "ABC") == "BANC"
            assert min_window_substring("a", "a") == "a"
            assert min_window_substring("a", "aa") == ""
            assert min_window_substring("aaflslflsldkalskaaa", "aaa") == "aaa"
            assert min_window_substring("cabwefgewcwaefgcf", "cae") == "cwae"
            """,
        ),
        (
            "codegen_eval_rpn_vars",
            "Write a Python function `eval_expr(expr: str, env: dict[str, int]) -> int` that evaluates an arithmetic expression string "
            "supporting integer literals, variable names (alphanumeric + underscore), parentheses `(...)`, unary minus `-x`, and binary `+`, `-`, `*`, `/` "
            "(integer division truncating toward zero, like C/Python `int(a / b)`). Do NOT call `eval()` or `exec()`. Output only a Python code block.",
            """
            assert eval_expr("2 + 3 * 4", {}) == 14
            assert eval_expr("(a + b) * -2", {"a": 3, "b": 4}) == -14
            assert eval_expr("-7 / 2 + x", {"x": 10}) == 7
            assert eval_expr("-(a - (b + 1)) * 3", {"a": 2, "b": 5}) == 12
            assert eval_expr("10 - 3 - 2", {}) == 5
            """,
        ),
    ]
    for sid, prompt, harness in codegen_specs:
        samples.append(Sample(id=sid, input=prompt, target="", metadata={"category": "codegen", "harness": harness}))

    # --- 2. Bug Fixing & Refactoring (4 tasks) ---
    bugfix_specs = [
        (
            "bugfix_mutable_default_and_cycle",
            "Fix ALL bugs in the following Python code without changing the function signatures. Output only the fixed Python code block:\n```python\n"
            "def flatten_unique(nested, seen=[]):\n"
            "    out = []\n"
            "    for item in nested:\n"
            "        if isinstance(item, list):\n"
            "            out.extend(flatten_unique(item, seen))\n"
            "        elif item not in seen:\n"
            "            seen.append(item)\n"
            "            out.append(item)\n"
            "    return out\n"
            "```\nRequirements: (1) successive calls with default `seen` must NOT leak state across calls; "
            "(2) must preserve first-seen order; (3) must handle `bool` vs `int` distinction (`True` != `1`, `False` != `0`) properly!",
            """
            assert flatten_unique([1, [2, 1], 3]) == [1, 2, 3]
            assert flatten_unique([1, 2]) == [1, 2]
            res = flatten_unique([1, True, 0, False, [True, 1, 2]])
            assert len(res) == 5 and res[0] == 1 and res[1] is True and res[2] == 0 and res[3] is False and res[4] == 2
            """,
        ),
        (
            "bugfix_binary_search_rotated",
            "The function below fails on several rotated sorted arrays (including duplicates or 1–2 element arrays). "
            "Fix `search_rotated(nums: list[int], target: int) -> bool` so it works for all rotated non-decreasing arrays (including duplicates). Output only a Python code block:\n```python\n"
            "def search_rotated(nums: list[int], target: int) -> bool:\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return True\n"
            "        if nums[lo] <= nums[mid]:\n"
            "            if nums[lo] <= target < nums[mid]:\n"
            "                hi = mid - 1\n"
            "            else:\n"
            "                lo = mid + 1\n"
            "        else:\n"
            "            if nums[mid] < target <= nums[hi]:\n"
            "                lo = mid + 1\n"
            "            else:\n"
            "                hi = mid - 1\n"
            "    return False\n"
            "```",
            """
            assert search_rotated([], 1) is False
            assert search_rotated([5], 5) is True
            assert search_rotated([1, 0, 1, 1, 1], 0) is True
            assert search_rotated([1, 1, 1, 0, 1], 0) is True
            assert search_rotated([2, 5, 6, 0, 0, 1, 2], 0) is True
            assert search_rotated([2, 5, 6, 0, 0, 1, 2], 3) is False
            assert search_rotated([3, 1], 1) is True
            """,
        ),
        (
            "bugfix_sliding_rate_limiter",
            "Fix the bugs in `SlidingWindowLimiter` below so `allow(user_id, now_s)` enforces at most `max_calls` calls "
            "strictly within `[now_s - window_s, now_s]` (i.e. timestamps `<= now_s - window_s` expire and do NOT count, "
            "rejected calls must NOT consume quota, and users are isolated). Output only a Python code block:\n```python\n"
            "class SlidingWindowLimiter:\n"
            "    def __init__(self, max_calls: int, window_s: float):\n"
            "        self.max_calls = max_calls\n"
            "        self.window_s = window_s\n"
            "        self.events = []\n"
            "    def allow(self, user_id: str, now_s: float) -> bool:\n"
            "        self.events.append(now_s)\n"
            "        self.events = [t for t in self.events if now_s - t < self.window_s]\n"
            "        return len(self.events) <= self.max_calls\n"
            "```",
            """
            lim = SlidingWindowLimiter(2, 10.0)
            assert lim.allow("u1", 0.0) is True
            assert lim.allow("u1", 5.0) is True
            assert lim.allow("u1", 6.0) is False  # rejected: must NOT record 6.0!
            assert lim.allow("u2", 6.0) is True   # user isolation
            assert lim.allow("u1", 10.0) is True  # 0.0 expired at 10.0 (10.0 - 0.0 == 10.0)
            assert lim.allow("u1", 14.0) is False # 5.0 and 10.0 still active
            assert lim.allow("u1", 15.0) is True  # 5.0 expired; 6.0 was rejected so NOT blocking!
            """,
        ),
        (
            "bugfix_semver_sort",
            "Fix `sort_semver(versions: list[str]) -> list[str]` to sort SemVer 2.0.0 strings properly: "
            "numeric major.minor.patch, pre-release versions (e.g. `1.0.0-alpha.2` < `1.0.0-alpha.10` < `1.0.0-beta` < `1.0.0`) "
            "precede normal release, numeric pre-release identifiers compare numerically and have lower precedence than alphanumeric identifiers, "
            "and build metadata (`+...`) is ignored for precedence. Output only a Python code block:\n```python\n"
            "def sort_semver(versions: list[str]) -> list[str]:\n"
            "    return sorted(versions)\n"
            "```",
            """
            inp = ["1.0.0", "1.0.0-alpha.10", "1.0.0-alpha.2", "1.0.0-alpha", "1.0.0-beta", "0.9.10", "0.9.2", "1.0.0-1", "1.0.0-alpha.beta"]
            out = sort_semver(inp)
            assert out == ["0.9.2", "0.9.10", "1.0.0-1", "1.0.0-alpha", "1.0.0-alpha.2", "1.0.0-alpha.10", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0"], out
            """,
        ),
    ]
    for sid, prompt, harness in bugfix_specs:
        samples.append(Sample(id=sid, input=prompt, target="", metadata={"category": "bugfix", "harness": harness}))

    # --- 3. Strict Coding Tool-Call / JSON Schema Adherence (4 tasks) ---
    tool_schema_prompt = (
        "You are a coding agent router. Respond with ONLY a valid JSON object matching this exact schema "
        "(no extra keys, no markdown prose outside JSON):\n"
        '{"tool": "<one of: read_file | edit_file | grep_search | run_tests>", "args": { ... }}\n'
        "Tool parameter schemas:\n"
        "- read_file: {path: string, start_line: int, end_line: int}\n"
        "- edit_file: {path: string, target: string, replacement: string}\n"
        "- grep_search: {pattern: string, directory: string, case_sensitive: bool}\n"
        "- run_tests: {pytest_args: list[string], timeout_sec: int}\n\n"
    )
    tool_specs = [
        (
            "tool_read_slice",
            tool_schema_prompt + "User request: Open `inspection/common/qwen4_loader.py` from line 40 through line 95.",
            {"tool": "read_file", "required_args": {"path": "inspection/common/qwen4_loader.py", "start_line": 40, "end_line": 95}},
        ),
        (
            "tool_grep_case",
            tool_schema_prompt + "User request: Search case-insensitively inside `src/api` for the symbol `RateLimiter`.",
            {"tool": "grep_search", "required_args": {"pattern": "RateLimiter", "directory": "src/api", "case_sensitive": False}},
        ),
        (
            "tool_edit_exact",
            tool_schema_prompt + "User request: In `configs/sampling.yaml`, replace `temperature: 1.0` with `temperature: 0.7`.",
            {"tool": "edit_file", "required_args": {"path": "configs/sampling.yaml", "target": "temperature: 1.0", "replacement": "temperature: 0.7"}},
        ),
        (
            "tool_run_pytest",
            tool_schema_prompt + "User request: Run pytest on `tests/test_router.py` with `-q` and `-x`, using a 30 second timeout.",
            {"tool": "run_tests", "required_args": {"timeout_sec": 30}, "list_contains": ("pytest_args", ["tests/test_router.py", "-q", "-x"])},
        ),
    ]
    for sid, prompt, spec in tool_specs:
        samples.append(Sample(id=sid, input=prompt, target="", metadata={"category": "tool_json", "spec": spec}))

    # --- 4. Long-Context Multi-File Repo Retrieval (~22K tokens, 4 tasks) ---
    for i in range(4):
        prompt, ans = build_synthetic_repo(i)
        samples.append(
            Sample(
                id=f"repo_needle_{i}",
                input=prompt,
                target=ans,
                metadata={"category": "long_repo"},
            )
        )

    return samples


@scorer(metrics=[accuracy()])
def qwen4_coding_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        cat = state.metadata["category"]
        completion = state.output.completion or ""

        if cat in ("codegen", "bugfix"):
            code = extract_python_code(completion)
            ok, msg = run_python_tests_isolated(code, state.metadata["harness"])
            return Score(value=CORRECT if ok else INCORRECT, answer=code[:200], explanation=msg)

        if cat == "tool_json":
            spec = state.metadata["spec"]
            obj = extract_json_object(completion)
            if not obj or set(obj.keys()) != {"tool", "args"} or not isinstance(obj.get("args"), dict):
                return Score(value=INCORRECT, answer=completion[:200], explanation="Invalid top-level JSON structure")
            if obj["tool"] != spec["tool"]:
                return Score(value=INCORRECT, answer=str(obj), explanation=f"Wrong tool {obj['tool']} != {spec['tool']}")
            args = obj["args"]
            for k, v in spec["required_args"].items():
                if args.get(k) != v:
                    return Score(value=INCORRECT, answer=str(obj), explanation=f"Arg mismatch {k}: {args.get(k)!r} != {v!r}")
            if "list_contains" in spec:
                lk, req_items = spec["list_contains"]
                val = args.get(lk)
                if not isinstance(val, list) or not all(item in val for item in req_items):
                    return Score(value=INCORRECT, answer=str(obj), explanation=f"List mismatch {lk}: {val!r}")
            return Score(value=CORRECT, answer=json.dumps(obj), explanation="Exact tool JSON schema match")

        if cat == "long_repo":
            expected = target.text.strip()
            cleaned = completion.strip().strip("`\"'")
            ok = expected == cleaned or expected in completion
            return Score(
                value=CORRECT if ok else INCORRECT,
                answer=cleaned[:120],
                explanation=f"Expected {expected!r}",
            )

        return Score(value=INCORRECT, explanation=f"Unknown category {cat}")

    return score


def build_task(effort: str) -> Task:
    return Task(
        name=f"qwen4_coding_effort_{effort}",
        dataset=MemoryDataset(build_samples()),
        solver=[
            system_message("You are a precise senior software engineer. Follow output format instructions strictly."),
            generate(),
        ],
        scorer=qwen4_coding_scorer(),
    )


def save_pareto_chart(summary: list[dict], out_html: Path) -> None:
    efforts = [r["effort"] for r in summary]
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Pareto Frontier: Coding Accuracy vs. Mean Output Tokens",
            "Accuracy by Category Across Reasoning Effort Tiers",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=[r["mean_output_tokens"] for r in summary],
            y=[r["overall_acc"] * 100 for r in summary],
            mode="lines+markers+text",
            text=[f"{r['effort']} ({r['wall_s']:.0f}s)" for r in summary],
            textposition="top center",
            marker=dict(size=12, color="#00d2ff"),
            name="Pareto Frontier",
        ),
        row=1, col=1,
    )
    cats = ["codegen", "bugfix", "tool_json", "long_repo"]
    cat_colors = {"codegen": "#3498db", "bugfix": "#e74c3c", "tool_json": "#2ecc71", "long_repo": "#f39c12"}
    for c in cats:
        fig.add_trace(
            go.Bar(
                name=c,
                x=efforts,
                y=[r["by_category"].get(c, 0.0) * 100 for r in summary],
                marker_color=cat_colors[c],
            ),
            row=1, col=2,
        )
    fig.update_xaxes(title_text="Mean Completion Tokens / Sample", row=1, col=1)
    fig.update_yaxes(title_text="Overall Accuracy (%)", range=[0, 108], row=1, col=1)
    fig.update_yaxes(title_text="Category Accuracy (%)", range=[0, 108], row=1, col=2)
    fig.update_layout(
        title="Qwen4-35B-A3B Inspect AI Coding Suite — Reasoning Effort Pareto Frontier",
        template="plotly_dark",
        barmode="group",
        height=520,
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")


def main() -> int:
    core_iq4 = GGUF_DIR / "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    engram_q8 = GGUF_DIR / "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
    INSPECT_LOG_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LLAMA_DIR}:{CUDART_DIR}"
    log_path = VAULT / "tmp" / "inspect_llama_server.log"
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
        "-c", "40960",
    ]
    console.rule("[bold cyan]Experiment 2.2: Inspect AI Reasoning-Effort Coding Suite[/bold cyan]")
    console.print("Starting managed local llama-server (UD-IQ4_XS + engram-Q8_0 + built-in MTP n=3, 40K ctx)...")

    summary_rows: list[dict] = []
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
                time.sleep(1.0)

            # Clear stale logs so Inspect View displays only this verified sweep
            for old_f in INSPECT_LOG_DIR.glob("*.eval"):
                old_f.unlink()

            for effort in ("off", "low", "high", "xhigh"):
                console.print(f"\n[bold yellow]Running Inspect AI eval: reasoning_effort={effort}[/bold yellow]")
                t0 = time.perf_counter()
                tok_cap = {"off": 2048, "low": 2048, "high": 4096, "xhigh": 6144}[effort]
                cfg = GenerateConfig(
                    max_connections=1,
                    temperature=0.0 if effort == "off" else 0.6,
                    top_p=0.95,
                    max_tokens=tok_cap,
                    extra_body={
                        "chat_template_kwargs": {
                            "enable_thinking": effort != "off",
                            "reasoning_effort": effort,
                            "preserve_thinking": effort != "off",
                        }
                    },
                )
                model = get_model(
                    "openai/qwen4-daily",
                    base_url=f"http://127.0.0.1:{SERVER_PORT}/v1",
                    api_key="local-qwen4",
                    responses_api=False,
                    config=cfg,
                )
                logs = inspect_eval(
                    build_task(effort),
                    model=model,
                    log_dir=str(INSPECT_LOG_DIR),
                    display="plain",
                )
                wall_s = time.perf_counter() - t0
                eval_log = logs[0]

                by_cat_counts: dict[str, list[int]] = {}
                total_in_tok = 0
                total_out_tok = 0
                total_reason_chars = 0
                sample_details = []
                for s in eval_log.samples or []:
                    cat = s.metadata.get("category", "unknown")
                    sc = next(iter(s.scores.values())) if s.scores else None
                    passed = 1 if (sc and sc.value == CORRECT) else 0
                    by_cat_counts.setdefault(cat, []).append(passed)
                    usage = s.output.usage if s.output else None
                    in_t = (usage.input_tokens or 0) if usage else 0
                    out_t = (usage.output_tokens or 0) if usage else 0
                    total_in_tok += in_t
                    total_out_tok += out_t
                    # Count reasoning chars from raw response or ContentReasoning blocks
                    r_chars = 0
                    for ev in getattr(s, "events", None) or []:
                        if getattr(ev, "event", "") == "model" and getattr(ev, "call", None):
                            req = ev.call.request or {}
                            eb = req.get("extra_body") or req
                            assert (eb.get("chat_template_kwargs") or {}).get("reasoning_effort") == effort, (
                                f"chat_template_kwargs not forwarded! req keys={list(req.keys())}"
                            )
                            resp_choices = (ev.call.response or {}).get("choices") or []
                            if resp_choices:
                                rc = (resp_choices[0].get("message") or {}).get("reasoning_content") or ""
                                r_chars = max(r_chars, len(rc))
                            break
                    if r_chars == 0 and s.output and s.output.message and isinstance(s.output.message.content, list):
                        for blk in s.output.message.content:
                            if getattr(blk, "type", "") == "reasoning":
                                r_chars += len(getattr(blk, "reasoning", "") or "")
                    total_reason_chars += r_chars
                    sample_details.append({
                        "id": s.id,
                        "category": cat,
                        "passed": bool(passed),
                        "input_tokens": in_t,
                        "output_tokens": out_t,
                        "reasoning_chars": r_chars,
                        "explanation": sc.explanation if sc else "",
                    })

                n_samples = max(1, len(sample_details))
                overall_acc = sum(1 for d in sample_details if d["passed"]) / n_samples
                by_cat = {c: sum(v) / len(v) for c, v in by_cat_counts.items()}
                row = {
                    "effort": effort,
                    "log_file": str(eval_log.location),
                    "overall_acc": overall_acc,
                    "passed": sum(1 for d in sample_details if d["passed"]),
                    "total": len(sample_details),
                    "by_category": by_cat,
                    "wall_s": wall_s,
                    "total_input_tokens": total_in_tok,
                    "total_output_tokens": total_out_tok,
                    "mean_output_tokens": total_out_tok / n_samples,
                    "mean_reasoning_chars": total_reason_chars / n_samples,
                    "samples": sample_details,
                }
                summary_rows.append(row)
                cat_str = " | ".join(f"{c}={v*100:.0f}%" for c, v in by_cat.items())
                console.print(
                    f"  [bold green]{effort:5s}[/bold green]: {row['passed']}/{row['total']} ({overall_acc*100:.1f}%) | "
                    f"mean_out={row['mean_output_tokens']:.0f} tok | wall={wall_s:.1f}s | {cat_str}"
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

    out_json = EVAL_DIR / "exp2_2_effort_frontier.json"
    out_json.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "inspect_log_dir": str(INSPECT_LOG_DIR),
                "summary": summary_rows,
            },
            indent=2,
        )
    )
    save_pareto_chart(summary_rows, REPO_ROOT / "reports" / "phase2_effort_pareto.html")
    console.print(f"\n[bold green]Saved Experiment 2.2 results -> {out_json}[/bold green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
