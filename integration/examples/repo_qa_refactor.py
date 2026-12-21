#!/usr/bin/env python3
"""Multi-file codebase Q&A and structured Pydantic refactoring runner for Qwen4-35B-A3B.

Packs selected repository files cleanly within Profile A (`qwen4-daily`, 64K ctx) or
Profile B (`qwen4-max`, 128K ctx) budgets and runs either:
  - `--mode qa`: Deep multi-file architecture & code Q&A with exact `file:line` citations.
  - `--mode refactor`: Strict Pydantic `RefactorPlan` with unified diff preview & optional `--apply`.

Examples:
  uv run python integration/examples/repo_qa_refactor.py \\
      --paths configs/ scripts/gpu_guard.py \\
      --mode qa --prompt "How do sampling.yaml and gpu_guard.py coordinate serving vs inspection?"

  uv run python integration/examples/repo_qa_refactor.py \\
      --paths integration/qwen4_client/config.py \\
      --mode refactor --prompt "Add a helper method summarize() to SamplingPreset."
"""

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from integration.qwen4_client import Qwen4Client, Qwen4Config, ReasoningEffort  # noqa: E402

console = Console()

SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules"}
TEXT_SUFFIXES = {
    ".py",
    ".yaml",
    ".yml",
    ".toml",
    ".md",
    ".sh",
    ".json",
    ".txt",
    ".Makefile",
    "",
}


class RefactorEdit(BaseModel):
    file_path: str = Field(description="Workspace-relative file path to modify")
    rationale: str = Field(description="Why this edit is required")
    target_snippet: str = Field(description="Exact verbatim existing text to replace")
    replacement_snippet: str = Field(description="Exact replacement text")


class RefactorPlan(BaseModel):
    summary: str = Field(description="Concise 1-2 sentence overview of the refactor")
    affected_files: list[str] = Field(description="List of relative file paths touched")
    risks: list[str] = Field(description="Key edge cases or compatibility risks to verify")
    edits: list[RefactorEdit] = Field(description="Ordered list of exact targeted file edits")


class PackedRepoContext(BaseModel):
    files: list[str]
    total_chars: int
    approx_tokens: int
    truncated_files: list[str] = Field(default_factory=list)
    context_text: str


def pack_repository_context(
    paths: list[Path | str],
    *,
    workspace_root: Path | str = ".",
    max_chars: int = 96_000,
) -> PackedRepoContext:
    """Collect and line-number source files within a safe character/token budget.

    Default `max_chars=96_000` (~24K tokens) fits comfortably inside Profile A (`qwen4-daily`,
    64K ctx) with ample room for `<think>` traces and structured output; raise to `240_000`
    for Profile B (`qwen4-max`, 128K ctx).
    """
    root = Path(workspace_root).resolve()
    candidates: list[Path] = []
    for raw in paths:
        p = Path(raw)
        resolved = (p if p.is_absolute() else root / p).resolve()
        if not resolved.is_relative_to(root):
            raise PermissionError(f"Path escapes workspace root {root}: {raw}")
        if resolved.is_file():
            if resolved.name == ".env" or (resolved.name.startswith(".env.") and resolved.name != ".env.example"):
                raise PermissionError(f"Packing secret environment file is blocked: {raw}")
            candidates.append(resolved)
        elif resolved.is_dir():
            for child in sorted(resolved.rglob("*")):
                if any(part in SKIP_DIRS for part in child.relative_to(root).parts):
                    continue
                if child.name == ".env" or (child.name.startswith(".env.") and child.name != ".env.example"):
                    continue
                if child.is_file() and (child.suffix.lower() in TEXT_SUFFIXES or child.name == "Makefile"):
                    candidates.append(child)

    seen: set[Path] = set()
    unique_files = [f for f in candidates if not (f in seen or seen.add(f))]

    blocks: list[str] = []
    included: list[str] = []
    truncated: list[str] = []
    used = 0
    for fpath in unique_files:
        try:
            text = fpath.read_text(encoding="utf-8", errors="strict")
        except UnicodeDecodeError:
            continue
        rel = fpath.relative_to(root).as_posix()
        numbered = "\n".join(f"{i:4d}: {line}" for i, line in enumerate(text.splitlines(), start=1))
        block = f"=== FILE: {rel} ===\n{numbered}\n"
        if used + len(block) > max_chars:
            truncated.append(rel)
            continue
        blocks.append(block)
        included.append(rel)
        used += len(block)

    joined = "\n".join(blocks)
    return PackedRepoContext(
        files=included,
        total_chars=len(joined),
        approx_tokens=max(1, len(joined) // 4),
        truncated_files=truncated,
        context_text=joined,
    )


def run_repo_qa(
    paths: list[Path | str],
    question: str,
    *,
    workspace_root: Path | str = ".",
    client: Qwen4Client | None = None,
    model: str | None = None,
    effort: ReasoningEffort = "high",
    max_chars: int = 96_000,
) -> tuple[str, PackedRepoContext, dict]:
    cli = client or Qwen4Client(Qwen4Config())
    packed = pack_repository_context(paths, workspace_root=workspace_root, max_chars=max_chars)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a senior staff engineer answering questions strictly from the provided "
                "line-numbered repository files. Cite exact `path:line` references for every claim."
            ),
        },
        {
            "role": "user",
            "content": f"{packed.context_text}\n\nQuestion:\n{question}",
        },
    ]
    resp = cli.chat(
        messages,
        model=model or cli.config.default_model,
        preset="deterministic_coding" if effort != "off" else "non_thinking",
        reasoning_effort=effort,
        max_tokens=2048,
    )
    return resp.content.strip(), packed, resp.telemetry.model_dump()


def run_repo_refactor(
    paths: list[Path | str],
    instruction: str,
    *,
    workspace_root: Path | str = ".",
    client: Qwen4Client | None = None,
    model: str | None = None,
    effort: ReasoningEffort = "high",
    max_chars: int = 96_000,
    apply_changes: bool = False,
) -> tuple[RefactorPlan, list[str], PackedRepoContext, dict]:
    cli = client or Qwen4Client(Qwen4Config())
    root = Path(workspace_root).resolve()
    packed = pack_repository_context(paths, workspace_root=root, max_chars=max_chars)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a careful refactoring assistant. Return a strict JSON RefactorPlan matching "
                "the schema. Every `target_snippet` MUST match the raw file text verbatim (do NOT "
                "include the leading `1234: ` line-number prefixes shown in the prompt)."
            ),
        },
        {
            "role": "user",
            "content": f"{packed.context_text}\n\nRefactoring instruction:\n{instruction}",
        },
    ]
    plan, resp = cli.structured_output(
        messages,
        RefactorPlan,
        model=model or cli.config.default_model,
        preset="deterministic_coding",
        reasoning_effort=effort,
        max_tokens=3072,
    )

    diffs: list[str] = []
    for edit in plan.edits:
        fpath = (root / edit.file_path).resolve()
        if not fpath.is_relative_to(root) or not fpath.is_file():
            diffs.append(f"# SKIP (missing or out-of-workspace): {edit.file_path}")
            continue
        orig = fpath.read_text(encoding="utf-8")
        if orig.count(edit.target_snippet) != 1:
            diffs.append(
                f"# SKIP (target matched {orig.count(edit.target_snippet)} times): {edit.file_path}"
            )
            continue
        new_text = orig.replace(edit.target_snippet, edit.replacement_snippet, 1)
        udiff = "".join(
            difflib.unified_diff(
                orig.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{edit.file_path}",
                tofile=f"b/{edit.file_path}",
            )
        )
        diffs.append(udiff)
        if apply_changes:
            fpath.write_text(new_text, encoding="utf-8")

    return plan, diffs, packed, resp.telemetry.model_dump()


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-file Repo Q&A & Structured Refactoring Runner")
    parser.add_argument("--paths", nargs="+", required=True, help="Files or directories to pack")
    parser.add_argument("--workspace", default=".", help="Workspace root directory")
    parser.add_argument("--mode", choices=["qa", "refactor"], default="qa")
    parser.add_argument("--prompt", required=True, help="Question or refactoring instruction")
    parser.add_argument("--model", default=None, help="qwen4-daily (64K) or qwen4-max (128K)")
    parser.add_argument("--effort", default="high", choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--max-chars", type=int, default=96_000)
    parser.add_argument("--apply", action="store_true", help="Apply refactor edits in-place")
    args = parser.parse_args()

    if args.mode == "qa":
        ans, packed, tel = run_repo_qa(
            args.paths,
            args.prompt,
            workspace_root=args.workspace,
            model=args.model,
            effort=args.effort,
            max_chars=args.max_chars,
        )
        console.print(
            f"[dim]Packed {len(packed.files)} files (~{packed.approx_tokens} tok) | "
            f"latency={tel['latency_s']}s | decode={tel['decode_tok_per_s']} tok/s[/dim]"
        )
        console.print(Panel(ans, title="Repo Q&A Answer", border_style="cyan"))
    else:
        plan, diffs, packed, tel = run_repo_refactor(
            args.paths,
            args.prompt,
            workspace_root=args.workspace,
            model=args.model,
            effort=args.effort,
            max_chars=args.max_chars,
            apply_changes=args.apply,
        )
        console.print(
            f"[dim]Packed {len(packed.files)} files (~{packed.approx_tokens} tok) | "
            f"latency={tel['latency_s']}s | decode={tel['decode_tok_per_s']} tok/s[/dim]"
        )
        console.print(Panel(plan.model_dump_json(indent=2), title="Structured RefactorPlan", border_style="green"))
        for d in diffs:
            console.print(d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
