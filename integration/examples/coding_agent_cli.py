#!/usr/bin/env python3
"""Self-contained local coding agent CLI powered by Qwen4-35B-A3B (`qwen4-daily`).

Features:
  - Workspace-confined tools: `list_files`, `grep_search`, `read_file`, plus optional
    `edit_file` (`--allow-write`) and `run_pytest` (`--allow-exec`).
  - Full `preserve_thinking=True` multi-turn chain-of-thought preservation across tool calls.
  - Malformed tool-call self-correction feedback and per-turn token/throughput telemetry.

Examples:
  uv run python integration/examples/coding_agent_cli.py \\
      --workspace . --task "Explain how gpu_guard.py protects VRAM and host swap."

  uv run python integration/examples/coding_agent_cli.py \\
      --workspace /tmp/my_sandbox --allow-write --allow-exec \\
      --task "Run pytest, diagnose the failing test, fix the bug, and re-run pytest."
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import fnmatch
import json
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from integration.qwen4_client import Qwen4Client, Qwen4Config, ReasoningEffort  # noqa: E402

console = Console()

IGNORED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
    ".mypy_cache",
    ".ipynb_checkpoints",
}


def _is_secret_env_file(path: Path) -> bool:
    name = path.name
    return name == ".env" or (name.startswith(".env.") and name != ".env.example")


class ToolExecutionRecord(BaseModel):
    turn: int
    tool_name: str
    arguments: dict[str, Any]
    ok: bool
    output_preview: str


class AgentRunResult(BaseModel):
    task: str
    workspace: str
    model: str
    reasoning_effort: str
    preserve_thinking: bool
    turns: int
    final_answer: str
    tool_history: list[ToolExecutionRecord] = Field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_latency_s: float = 0.0
    mean_decode_tok_per_s: float | None = None
    preserved_thinking_turns: int = 0
    success: bool = True


class WorkspaceTools:
    """Safe, workspace-confined tool executor for local coding-agent loops."""

    def __init__(
        self,
        workspace: Path | str,
        *,
        allow_write: bool = False,
        allow_exec: bool = False,
    ) -> None:
        self.root = Path(workspace).resolve()
        if not self.root.is_dir():
            raise ValueError(f"Workspace does not exist or is not a directory: {self.root}")
        self.allow_write = allow_write
        self.allow_exec = allow_exec

    def resolve_path(self, rel_or_abs: str) -> Path:
        raw = Path(rel_or_abs)
        candidate = (raw if raw.is_absolute() else (self.root / raw)).resolve()
        if not candidate.is_relative_to(self.root):
            raise PermissionError(
                f"Path escapes workspace boundary ({self.root}): {rel_or_abs!r}"
            )
        return candidate

    def openai_schemas(self) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List files inside the workspace matching a glob pattern (e.g. '*.py', 'configs/*').",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "glob_pattern": {
                                "type": "string",
                                "description": "Glob pattern relative to workspace root (default '*').",
                            },
                            "max_results": {
                                "type": "integer",
                                "description": "Maximum number of file paths to return (1..200).",
                            },
                        },
                        "required": [],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "grep_search",
                    "description": "Search text files in the workspace for a regex or literal pattern; returns `path:line: text`.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {
                                "type": "string",
                                "description": "Regular expression or literal string to search for.",
                            },
                            "path": {
                                "type": "string",
                                "description": "Optional relative file or subdirectory to scope the search (default '.').",
                            },
                            "max_matches": {
                                "type": "integer",
                                "description": "Maximum matches to return (default 40).",
                            },
                        },
                        "required": ["pattern"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a workspace text file with 1-based line numbers (max 250 lines per call).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Relative path to the file inside the workspace.",
                            },
                            "start_line": {
                                "type": "integer",
                                "description": "1-based start line (default 1).",
                            },
                            "end_line": {
                                "type": "integer",
                                "description": "1-based inclusive end line (default start_line + 149).",
                            },
                        },
                        "required": ["path"],
                        "additionalProperties": False,
                    },
                },
            },
        ]
        if self.allow_write:
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "description": "Replace an exact, unique target text snippet in a workspace file.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string", "description": "Relative file path."},
                                "target": {
                                    "type": "string",
                                    "description": "Exact existing substring to replace (must occur uniquely).",
                                },
                                "replacement": {
                                    "type": "string",
                                    "description": "Exact replacement text.",
                                },
                            },
                            "required": ["path", "target", "replacement"],
                            "additionalProperties": False,
                        },
                    },
                }
            )
        if self.allow_exec:
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": "run_pytest",
                        "description": "Run pytest on a test file or directory inside the workspace and return stdout/stderr + exit code.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "target": {
                                    "type": "string",
                                    "description": "Relative test file or directory path (default '.').",
                                }
                            },
                            "required": [],
                            "additionalProperties": False,
                        },
                    },
                }
            )
        return schemas

    def _iter_workspace_files(self, base: Path) -> list[Path]:
        found: list[Path] = []
        if base.is_file():
            return [] if _is_secret_env_file(base) else [base]
        for p in sorted(base.rglob("*")):
            if any(part in IGNORED_DIRS for part in p.relative_to(self.root).parts):
                continue
            if p.is_file() and not _is_secret_env_file(p):
                found.append(p)
        return found

    def list_files(self, glob_pattern: str = "*", max_results: int = 80) -> str:
        cap = max(1, min(int(max_results), 200))
        matches: list[str] = []
        for p in self._iter_workspace_files(self.root):
            rel = p.relative_to(self.root).as_posix()
            if fnmatch.fnmatch(rel, glob_pattern) or fnmatch.fnmatch(p.name, glob_pattern):
                matches.append(rel)
                if len(matches) >= cap:
                    break
        if not matches:
            return f"No files matched pattern {glob_pattern!r}."
        return "\n".join(matches)

    def grep_search(self, pattern: str, path: str = ".", max_matches: int = 40) -> str:
        target = self.resolve_path(path)
        cap = max(1, min(int(max_matches), 100))
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))

        hits: list[str] = []
        for fpath in self._iter_workspace_files(target):
            if fpath.stat().st_size > 1_000_000:
                continue
            try:
                text = fpath.read_text(encoding="utf-8", errors="strict")
            except UnicodeDecodeError:
                continue
            rel = fpath.relative_to(self.root).as_posix()
            for lineno, line in enumerate(text.splitlines(), start=1):
                if rx.search(line):
                    hits.append(f"{rel}:{lineno}: {line[:200]}")
                    if len(hits) >= cap:
                        return "\n".join(hits)
        return "\n".join(hits) if hits else f"No matches for {pattern!r} under {path!r}."

    def read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        fpath = self.resolve_path(path)
        if _is_secret_env_file(fpath):
            raise PermissionError(f"Reading secret environment file is blocked: {path}")
        if not fpath.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        s = max(1, int(start_line))
        e = min(total, int(end_line) if end_line is not None else s + 149)
        if e - s + 1 > 250:
            e = s + 249
        header = f"# {fpath.relative_to(self.root).as_posix()} (lines {s}-{e} of {total})"
        body = [f"{i:4d}: {lines[i - 1]}" for i in range(s, e + 1)]
        return "\n".join([header, *body])

    def edit_file(self, path: str, target: str, replacement: str) -> str:
        if not self.allow_write:
            raise PermissionError("Write tools are disabled (re-run with --allow-write).")
        fpath = self.resolve_path(path)
        if not fpath.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        original = fpath.read_text(encoding="utf-8")
        count = original.count(target)
        if count == 0:
            raise ValueError(f"Target snippet not found in {path}.")
        if count > 1:
            raise ValueError(
                f"Target snippet matched {count} times in {path}; provide a more specific snippet."
            )
        updated = original.replace(target, replacement, 1)
        fpath.write_text(updated, encoding="utf-8")
        return f"Successfully updated {fpath.relative_to(self.root).as_posix()} (1 replacement)."

    def run_pytest(self, target: str = ".") -> str:
        if not self.allow_exec:
            raise PermissionError("Test execution is disabled (re-run with --allow-exec).")
        resolved = self.resolve_path(target)
        cmd = [sys.executable, "-m", "pytest", "-q", str(resolved)]
        proc = subprocess.run(
            cmd,
            cwd=str(self.root),
            capture_output=True,
            text=True,
            timeout=60,
        )
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        if len(combined) > 4000:
            combined = combined[:4000] + "\n...[truncated]"
        return f"exit_code={proc.returncode}\n{combined}"

    def execute(self, name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        try:
            if name == "list_files":
                return True, self.list_files(
                    glob_pattern=str(arguments.get("glob_pattern", "*")),
                    max_results=int(arguments.get("max_results", 80)),
                )
            if name == "grep_search":
                return True, self.grep_search(
                    pattern=str(arguments["pattern"]),
                    path=str(arguments.get("path", ".")),
                    max_matches=int(arguments.get("max_matches", 40)),
                )
            if name == "read_file":
                return True, self.read_file(
                    path=str(arguments["path"]),
                    start_line=int(arguments.get("start_line", 1)),
                    end_line=(
                        int(arguments["end_line"])
                        if arguments.get("end_line") is not None
                        else None
                    ),
                )
            if name == "edit_file":
                return True, self.edit_file(
                    path=str(arguments["path"]),
                    target=str(arguments["target"]),
                    replacement=str(arguments["replacement"]),
                )
            if name == "run_pytest":
                return True, self.run_pytest(target=str(arguments.get("target", ".")))
            return False, f"Unknown tool: {name!r}"
        except Exception as exc:
            return False, f"ToolError ({type(exc).__name__}): {exc}"


SYSTEM_PROMPT = """You are a precise local coding assistant operating inside a workspace via tools.
Rules:
1. Always inspect real files with `list_files`, `grep_search`, and `read_file` before making claims.
2. Cite exact file paths and line numbers in your final answer.
3. If `edit_file` and `run_pytest` are available and the task asks to fix code, inspect tests and source first, apply a minimal targeted fix, and verify with `run_pytest` before answering.
4. Be concise, factual, and never fabricate file contents or test results."""


def run_coding_agent(
    task: str,
    workspace: Path | str,
    *,
    client: Qwen4Client | None = None,
    model: str | None = None,
    reasoning_effort: ReasoningEffort = "high",
    preserve_thinking: bool = True,
    allow_write: bool = False,
    allow_exec: bool = False,
    max_turns: int = 8,
    max_tokens: int = 2048,
    verbose: bool = True,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> AgentRunResult:
    """Run a multi-turn coding agent loop against local Qwen4 (`qwen4-daily`)."""
    def _emit(ev: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(ev)

    cli = client or Qwen4Client(Qwen4Config())
    tools = WorkspaceTools(workspace, allow_write=allow_write, allow_exec=allow_exec)
    schemas = tools.openai_schemas()

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    history: list[ToolExecutionRecord] = []
    total_prompt = 0
    total_completion = 0
    total_latency = 0.0
    decode_speeds: list[float] = []
    preserved_turns = 0
    final_answer = ""
    used_model = model or cli.config.default_model
    aborted = False

    _emit(
        {
            "type": "agent_start",
            "workspace": str(tools.root),
            "model": used_model,
            "reasoning_effort": reasoning_effort,
            "allow_write": allow_write,
            "allow_exec": allow_exec,
            "max_turns": max_turns,
        }
    )

    for turn in range(1, max_turns + 1):
        if cancel_event is not None and cancel_event.is_set():
            aborted = True
            final_answer = "(Aborted by user.)"
            break
        _emit({"type": "turn_start", "turn": turn, "max_turns": max_turns})
        resp = cli.chat(
            messages,
            model=used_model,
            preset="deterministic_coding" if reasoning_effort != "off" else "non_thinking",
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
            tools=schemas,
            tool_choice="auto",
            max_tokens=max_tokens,
        )
        total_prompt += resp.telemetry.prompt_tokens
        total_completion += resp.telemetry.completion_tokens
        total_latency += resp.telemetry.latency_s
        if resp.telemetry.decode_tok_per_s:
            decode_speeds.append(resp.telemetry.decode_tok_per_s)

        assistant_msg = resp.as_assistant_message(preserve_thinking=preserve_thinking)
        preserved = "reasoning_content" in assistant_msg
        if preserved:
            preserved_turns += 1
        messages.append(assistant_msg)

        _emit(
            {
                "type": "turn_response",
                "turn": turn,
                "reasoning_content": resp.reasoning_content,
                "content": resp.content,
                "preserved_thinking": preserved,
                "n_tool_calls": len(resp.tool_calls),
                "telemetry": resp.telemetry.model_dump(),
            }
        )

        if verbose:
            tps = f"{resp.telemetry.decode_tok_per_s:.1f} tok/s" if resp.telemetry.decode_tok_per_s else "n/a"
            console.print(
                f"[dim]Turn {turn}/{max_turns} | {resp.telemetry.completion_tokens} tok | "
                f"{resp.telemetry.latency_s:.2f}s ({tps}) | think={resp.telemetry.reasoning_chars} chars | "
                f"tool_calls={len(resp.tool_calls)}[/dim]"
            )

        if not resp.tool_calls:
            final_answer = resp.content.strip()
            break

        for tc in resp.tool_calls:
            if cancel_event is not None and cancel_event.is_set():
                aborted = True
                final_answer = "(Aborted by user.)"
                break
            _emit(
                {
                    "type": "tool_call",
                    "turn": turn,
                    "tool_name": tc.name,
                    "arguments": tc.arguments,
                    "parse_error": tc.parse_error,
                }
            )
            if tc.parse_error:
                ok = False
                out_text = f"Argument parse error: {tc.parse_error}. Retry with valid JSON object."
            else:
                ok, out_text = tools.execute(tc.name, tc.arguments)
            history.append(
                ToolExecutionRecord(
                    turn=turn,
                    tool_name=tc.name,
                    arguments=tc.arguments,
                    ok=ok,
                    output_preview=out_text[:300],
                )
            )
            _emit(
                {
                    "type": "tool_result",
                    "turn": turn,
                    "tool_name": tc.name,
                    "ok": ok,
                    "output": out_text[:4000],
                }
            )
            if verbose:
                status = "[green]OK[/green]" if ok else "[red]ERR[/red]"
                console.print(f"  {status} [cyan]{tc.name}[/cyan]({json.dumps(tc.arguments)})")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": out_text,
                }
            )
        if aborted:
            break
    else:
        final_answer = "(Reached max_turns without final response.)"

    mean_tps = round(sum(decode_speeds) / len(decode_speeds), 2) if decode_speeds else None
    result = AgentRunResult(
        task=task,
        workspace=str(tools.root),
        model=used_model,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
        turns=len({r.turn for r in history}) + (1 if final_answer else 0),
        final_answer=final_answer,
        tool_history=history,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_latency_s=round(total_latency, 3),
        mean_decode_tok_per_s=mean_tps,
        preserved_thinking_turns=preserved_turns,
        success=(not aborted) and bool(final_answer) and not final_answer.startswith("(Reached max_turns"),
    )
    _emit({"type": "agent_done", "result": result.model_dump()})
    if verbose:
        console.print(Panel(result.final_answer, title=f"Qwen4 Agent Answer ({used_model})", border_style="green"))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Local Qwen4-35B-A3B coding agent CLI")
    parser.add_argument("--task", required=True, help="Coding question or task to solve")
    parser.add_argument("--workspace", default=".", help="Workspace root directory (confined)")
    parser.add_argument("--model", default=None, help="Model alias on llama-swap (default: qwen4-daily)")
    parser.add_argument("--effort", default="high", choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--allow-write", action="store_true", help="Enable edit_file tool")
    parser.add_argument("--allow-exec", action="store_true", help="Enable run_pytest tool")
    parser.add_argument("--max-turns", type=int, default=8)
    args = parser.parse_args()

    res = run_coding_agent(
        task=args.task,
        workspace=args.workspace,
        model=args.model,
        reasoning_effort=args.effort,
        allow_write=args.allow_write,
        allow_exec=args.allow_exec,
        max_turns=args.max_turns,
        verbose=True,
    )
    return 0 if res.success else 1


if __name__ == "__main__":
    sys.exit(main())
