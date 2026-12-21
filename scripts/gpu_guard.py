#!/usr/bin/env python3
"""GPU VRAM, host RAM, swap safety guard, and local serving lifecycle manager."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

import psutil
from rich.console import Console
from rich.table import Table

console = Console()


@dataclass
class GpuSnapshot:
    name: str
    total_mib: int
    used_mib: int
    free_mib: int
    processes: list[tuple[int, int, str]]  # (pid, used_mib, name)

    @property
    def total_gb(self) -> float:
        return self.total_mib * 1.048576 / 1000.0

    @property
    def used_gb(self) -> float:
        return self.used_mib * 1.048576 / 1000.0

    @property
    def free_gb(self) -> float:
        return self.free_mib * 1.048576 / 1000.0


def query_gpu() -> GpuSnapshot:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    name, total_s, used_s, free_s = [x.strip() for x in out.splitlines()[0].split(",")]

    proc_out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_gpu_memory,process_name",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    procs: list[tuple[int, int, str]] = []
    for line in proc_out.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            pid = int(parts[0])
            mem = int(parts[1]) if parts[1].isdigit() else 0
            procs.append((pid, mem, parts[2]))

    return GpuSnapshot(
        name=name,
        total_mib=int(total_s),
        used_mib=int(used_s),
        free_mib=int(free_s),
        processes=procs,
    )


def _ancestor_pids() -> set[int]:
    pids: set[int] = set()
    try:
        cur = psutil.Process(os.getpid())
        while cur is not None:
            pids.add(cur.pid)
            cur = cur.parent()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return pids


def find_serving_procs() -> list[psutil.Process]:
    targets = ("llama-swap", "llama-server", "open-webui")
    skip_pids = _ancestor_pids()
    found: list[psutil.Process] = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        if p.pid in skip_pids:
            continue
        name = (p.info.get("name") or "").lower()
        cmdline = p.info.get("cmdline") or []
        # Skip shell wrappers (bash -c ...) that only mention a target in a script body
        if name in ("bash", "sh", "zsh", "dash") and len(cmdline) >= 2 and cmdline[1] == "-c":
            continue
        exe_parts = [os.path.basename(arg).lower() for arg in cmdline[:3]]
        if any(t in name or any(t in part for part in exe_parts) for t in targets):
            found.append(p)
    return found


def stop_serving_procs(include_webui: bool = False) -> int:
    procs = find_serving_procs()
    if not include_webui:
        procs = [
            p
            for p in procs
            if "open-webui" not in " ".join(p.info.get("cmdline") or []).lower()
        ]
    if not procs:
        console.print("[dim]No active llama-swap / llama-server processes found.[/dim]")
        return 0

    for p in procs:
        console.print(f"[yellow]Sending SIGTERM to PID {p.pid} ({p.info.get('name')})...[/yellow]")
        try:
            p.send_signal(signal.SIGTERM)
        except psutil.NoSuchProcess:
            pass

    _, alive = psutil.wait_procs(procs, timeout=12)
    for p in alive:
        console.print(f"[red]Force-killing PID {p.pid}...[/red]")
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    time.sleep(1.0)
    return len(procs)


def print_status(gpu: GpuSnapshot) -> None:
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()

    table = Table(title="Workstation Resource Snapshot (ThinkStation P5)")
    table.add_column("Subsystem", style="bold cyan")
    table.add_column("Total")
    table.add_column("Used")
    table.add_column("Available / Free")
    table.add_column("Notes")

    table.add_row(
        f"GPU ({gpu.name})",
        f"{gpu.total_mib} MiB ({gpu.total_gb:.1f} GB)",
        f"{gpu.used_mib} MiB ({gpu.used_gb:.1f} GB)",
        f"[bold green]{gpu.free_mib} MiB ({gpu.free_gb:.1f} GB)[/bold green]",
        "Decimal GB matches HF file sizes",
    )
    table.add_row(
        "Host RAM (DDR5)",
        f"{vm.total / (1024**3):.1f} GiB",
        f"{vm.used / (1024**3):.1f} GiB",
        f"[bold green]{vm.available / (1024**3):.1f} GiB[/bold green]",
        "Safe budget: leave >= 16 GiB margin",
    )
    swap_free_mib = sw.free / (1024**2)
    swap_style = "bold red" if swap_free_mib < 1024 else "yellow"
    table.add_row(
        "Host Swap",
        f"{sw.total / (1024**3):.2f} GiB",
        f"{sw.used / (1024**3):.2f} GiB",
        f"[{swap_style}]{swap_free_mib:.0f} MiB[/{swap_style}]",
        "Tight swap: avoid >60 GiB RAM workloads",
    )
    console.print(table)

    serving = find_serving_procs()
    if serving:
        console.print("\n[bold]Active Local Serving Processes:[/bold]")
        for p in serving:
            cmd = " ".join(p.info.get("cmdline") or [])[:100]
            console.print(f"  PID {p.pid}: {cmd}")
    if gpu.processes:
        console.print("\n[bold]Active GPU Compute Processes:[/bold]")
        for pid, mem, pname in gpu.processes:
            console.print(f"  PID {pid}: {mem} MiB — {pname}")


def main() -> int:
    parser = argparse.ArgumentParser(description="GPU/RAM/swap safety guard for Qwen4 Lab")
    parser.add_argument(
        "--mode",
        choices=["status", "serve", "serve-max", "inspect", "inspect-sae", "stop"],
        default="status",
    )
    parser.add_argument(
        "--stop-serving",
        action="store_true",
        help="Stop llama-swap/llama-server before checking headroom",
    )
    args = parser.parse_args()

    if args.mode == "stop":
        stop_serving_procs(include_webui=True)
        print_status(query_gpu())
        return 0

    if args.stop_serving:
        stop_serving_procs(include_webui=False)

    gpu = query_gpu()
    vm = psutil.virtual_memory()
    avail_ram_gib = vm.available / (1024**3)
    print_status(gpu)

    if args.mode == "status":
        return 0

    # Safety thresholds (decimal GB for VRAM, GiB for RAM)
    thresholds = {
        "serve": (24.0, 28.0, "Profile A (qwen4-daily: UD-IQ4_XS + engram-Q8_0, 64K)"),
        "serve-max": (29.5, 48.0, "Profile B (qwen4-max: UD-Q4_K_XL + engram-BF16, 128K)"),
        "inspect": (19.5, 48.0, "Phase 3 White-Box FP8 (~17 GB VRAM + ~41 GiB RAM via native-FP8 loader)"),
        "inspect-sae": (14.0, 16.0, "Layer-4 SAE Sidecar (Gemma-3-4B-IT + Gemma Scope 2)"),
    }
    min_vram_gb, min_ram_gib, label = thresholds[args.mode]

    ok = True
    if gpu.free_gb < min_vram_gb:
        console.print(
            f"[bold red]VRAM GUARD FAILED for {label}:[/bold red] "
            f"free={gpu.free_gb:.1f} GB < required={min_vram_gb:.1f} GB. "
            "Close GPU-heavy browser/Electron windows or stop active servers."
        )
        ok = False
    if avail_ram_gib < min_ram_gib:
        console.print(
            f"[bold red]RAM GUARD FAILED for {label}:[/bold red] "
            f"available={avail_ram_gib:.1f} GiB < required={min_ram_gib:.1f} GiB "
            "(guarding against OOM killer on tight 4.5 GiB swap)."
        )
        ok = False

    if ok:
        console.print(f"[bold green]READY for {label}[/bold green]")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
