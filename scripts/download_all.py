#!/usr/bin/env python3
"""SHA-pinned, resumable Hugging Face downloader targeting /mnt/data2/llm-store."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from rich.console import Console

console = Console()
REPO_ROOT = Path(__file__).resolve().parent.parent

# Load .env and set HF_HOME BEFORE importing huggingface_hub (which caches paths at import time)
load_dotenv(REPO_ROOT / ".env")
_VAULT = os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store")
os.environ.setdefault("HF_HOME", f"{_VAULT}/hf_cache")
os.environ.setdefault("HF_HUB_CACHE", f"{os.environ['HF_HOME']}/hub")
_DEFAULT_TOK = Path.home() / ".cache" / "huggingface" / "token"
if not os.environ.get("HF_TOKEN_PATH") and _DEFAULT_TOK.exists():
    os.environ["HF_TOKEN_PATH"] = str(_DEFAULT_TOK)

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError  # noqa: E402


def load_env_and_config() -> dict:
    with open(REPO_ROOT / "configs" / "models.yaml") as f:
        return yaml.safe_load(f)


def resolve_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    tok_path = Path(os.environ.get("HF_TOKEN_PATH", str(Path.home() / ".cache/huggingface/token")))
    if tok_path.exists():
        return tok_path.read_text().strip()
    return None


def download_gguf_files(cfg: dict, group: str) -> None:
    vault = Path(cfg["vault_root"])
    m = cfg["models"]["qwen4_gguf"]
    local_dir = vault / m["local_subdir"]
    local_dir.mkdir(parents=True, exist_ok=True)
    files = m["files"][group]
    console.rule(f"[bold cyan]Downloading GGUF group: {group} ({len(files)} files)[/bold cyan]")
    for rel_path in files:
        dest = local_dir / rel_path
        if dest.exists():
            console.print(f"  [green]EXISTS[/green] {rel_path} ({dest.stat().st_size / 1e9:.2f} GB)")
            continue
        console.print(f"  [yellow]FETCHING[/yellow] {m['repo_id']}@{m['revision'][:8]} :: {rel_path}")
        out = hf_hub_download(
            repo_id=m["repo_id"],
            filename=rel_path,
            revision=m["revision"],
            local_dir=str(local_dir),
            token=resolve_token(),
        )
        sz = Path(out).stat().st_size / 1e9
        console.print(f"  [green]DONE[/green]   {rel_path} ({sz:.2f} GB)")


def download_snapshot(
    repo_id: str,
    revision: str,
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
    gated: bool = False,
) -> bool:
    console.rule(f"[bold cyan]Snapshot: {repo_id}@{revision[:8]}[/bold cyan]")
    token = resolve_token()
    try:
        path = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=os.environ["HF_HUB_CACHE"],
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            token=token,
        )
        console.print(f"  [green]READY[/green] {repo_id} -> {path}")
        return True
    except (GatedRepoError, HfHubHTTPError) as exc:
        if gated and ("403" in str(exc) or "gated" in str(exc).lower()):
            console.print(
                f"  [bold yellow]SKIPPED (GATED LICENSE REQUIRED)[/bold yellow] {repo_id}\n"
                f"  Accept terms at: https://huggingface.co/{repo_id}\n"
                "  Then run: make download-gemma"
            )
            return False
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-fetch pinned Qwen4 & Gemma Scope 2 artifacts")
    parser.add_argument(
        "--bundle",
        choices=["phase1", "phase2", "fp8", "gemma", "gemma_scope", "all"],
        default="all",
    )
    args = parser.parse_args()
    cfg = load_env_and_config()
    console.print(f"HF_HOME={os.environ['HF_HOME']}")

    gated_pending: list[str] = []

    if args.bundle in ("phase1", "all"):
        download_gguf_files(cfg, "phase1_core")

    if args.bundle in ("phase2", "all"):
        download_gguf_files(cfg, "phase2_extras")

    if args.bundle in ("fp8", "all"):
        m = cfg["models"]["qwen4_fp8"]
        download_snapshot(m["repo_id"], m["revision"])

    if args.bundle in ("gemma_scope", "all"):
        m = cfg["models"]["gemma_scope_2_4b_it"]
        download_snapshot(
            m["repo_id"],
            m["revision"],
            allow_patterns=m.get("allow_patterns"),
        )

    if args.bundle in ("gemma", "all"):
        m = cfg["models"]["gemma3_4b_it"]
        ok = download_snapshot(m["repo_id"], m["revision"], gated=True)
        if not ok:
            gated_pending.append(m["repo_id"])

    console.rule("[bold green]Download Summary[/bold green]")
    if gated_pending:
        console.print(
            "[yellow]All open artifacts downloaded! Pending gated model(s):[/yellow] "
            + ", ".join(gated_pending)
        )
    else:
        console.print("[bold green]All requested bundles downloaded and verified![/bold green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
