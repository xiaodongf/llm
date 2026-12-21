"""Safe process, GPU telemetry, and lab-job manager for the Qwen4 Dashboard."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import psutil
import yaml

from scripts.gpu_guard import find_serving_procs, query_gpu, stop_serving_procs

REPO_ROOT = Path(__file__).resolve().parent.parent
VAULT = Path(os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store"))
LLAMA_SWAP_BIN = VAULT / "bin" / "llama-swap"
UV_BIN = Path.home() / ".local" / "bin" / "uv"

# Allowlisted lab jobs runnable from the Inspection tab (never arbitrary shell commands)
LAB_JOBS: dict[str, dict[str, Any]] = {
    "bench": {
        "label": "Phase 1 Hardware Benchmarks",
        "cmd": ["make", "bench"],
        "requires_stop_serving": True,
        "min_vram_gb": 24.0,
        "description": "Benchmarks MTP, Engram Q8/BF16, 58K prefill, KV cache, and vision -> reports/phase1_benchmarks.md",
    },
    "test-unit": {
        "label": "Offline Unit Tests (pytest)",
        "cmd": ["make", "test-unit"],
        "requires_stop_serving": False,
        "min_vram_gb": 0.0,
        "description": "Fast offline pytest suite for Qwen4Client, WorkspaceTools, and Dashboard API",
    },
    "test-integration": {
        "label": "Phase 4 Live Integration & Tool Stress",
        "cmd": ["make", "test-integration"],
        "requires_stop_serving": False,
        "min_vram_gb": 0.0,
        "description": "Runs 10-case tool-calling stress test, live coding agent, Pydantic refactor & vision -> reports/phase4_integration.md",
    },
    "inspect-p2": {
        "label": "Phase 2 Behavioral Suite (KL + Inspect AI + MTP)",
        "cmd": ["make", "inspect-p2"],
        "requires_stop_serving": True,
        "min_vram_gb": 24.0,
        "description": "Runs Engram KL ablation, 16-task Inspect AI effort Pareto, and MTP entropy profiler",
    },
    "inspect-p3": {
        "label": "Phase 3 White-Box Qwen4 FP8 Dissection",
        "cmd": ["make", "inspect-p3"],
        "requires_stop_serving": True,
        "min_vram_gb": 19.5,
        "description": "Runs Exps 3.1-3.5 natively in FP8 (~17 GB VRAM + ~41 GiB RAM) -> reports/phase3_whitebox.md",
    },
    "inspect-sae": {
        "label": "Phase 3.6 Layer-4 Gemma Scope 2 SAE & circuit-tracer",
        "cmd": ["make", "inspect-sae"],
        "requires_stop_serving": True,
        "min_vram_gb": 14.0,
        "description": "Runs Gemma-3-4B-IT + 16k JumpReLU SAEs + 34-layer attribution graphs -> reports/phase3_sae_circuits.html",
    },
}


@dataclass
class ManagedJob:
    id: str
    job_key: str
    label: str
    status: str = "running"  # running | succeeded | failed | aborted
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    ended_at: str | None = None
    exit_code: int | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=1500))
    proc: subprocess.Popen[str] | None = None


def _query_gpu_extras() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,utilization.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "temp_c": int(float(parts[0])),
            "util_pct": int(float(parts[1])),
            "power_w": round(float(parts[2]), 1),
            "power_limit_w": round(float(parts[3]), 1),
        }
    except Exception:
        return {"temp_c": None, "util_pct": None, "power_w": None, "power_limit_w": None}


def _check_http_ok(url: str, timeout: float = 1.5) -> tuple[bool, Any]:
    try:
        r = httpx.get(url, timeout=timeout)
        if r.status_code == 200:
            try:
                return True, r.json()
            except Exception:
                return True, r.text[:200]
        return False, None
    except Exception:
        return False, None


def _detect_loaded_llama_model() -> str | None:
    """Detect which Qwen4 profile is currently resident in VRAM via llama-swap /running or cmdline."""
    ok, data = _check_http_ok("http://127.0.0.1:8080/running", timeout=1.0)
    if ok and isinstance(data, dict):
        running = data.get("running")
        if isinstance(running, list) and running:
            first = running[0]
            if isinstance(first, dict) and first.get("model"):
                return str(first["model"])
    for p in find_serving_procs():
        cmd = " ".join(p.info.get("cmdline") or [])
        if "llama-server" not in cmd:
            continue
        if "UD-Q4_K_XL" in cmd:
            return "qwen4-max"
        if "mmproj" in cmd:
            return "qwen4-vision"
        if "UD-IQ4_XS" in cmd:
            return "qwen4-daily"
    return None


def _disk_stats(path: Path) -> dict[str, Any]:
    try:
        du = shutil.disk_usage(path)
        return {
            "path": str(path),
            "total_gb": round(du.total / 1e9, 1),
            "used_gb": round(du.used / 1e9, 1),
            "free_gb": round(du.free / 1e9, 1),
            "used_pct": round(100.0 * du.used / max(1, du.total), 1),
        }
    except OSError:
        return {"path": str(path), "total_gb": 0, "used_gb": 0, "free_gb": 0, "used_pct": 0}


class ProcessManager:
    """Thread-safe controller for llama-swap, optional companion UIs, and allowlisted lab jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._swap_proc: subprocess.Popen[str] | None = None
        self._swap_logs: deque[str] = deque(maxlen=1500)
        self._webui_proc: subprocess.Popen[str] | None = None
        self._jupyter_proc: subprocess.Popen[str] | None = None
        self._jobs: dict[str, ManagedJob] = {}
        self._active_job_id: str | None = None

    def _stream_pipe(self, pipe: Any, sink: deque[str], label: str) -> None:
        try:
            for line in iter(pipe.readline, ""):
                ts = datetime.now().strftime("%H:%M:%S")
                sink.append(f"[{ts}] {line.rstrip()}")
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def hardware_status(self) -> dict[str, Any]:
        gpu = query_gpu()
        extras = _query_gpu_extras()
        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()

        swap_ok, swap_models = _check_http_ok("http://127.0.0.1:8080/v1/models", timeout=1.2)
        webui_ok, _ = _check_http_ok("http://127.0.0.1:3000/health", timeout=0.8)
        jupyter_ok, _ = _check_http_ok("http://127.0.0.1:8888/api", timeout=0.8)

        loaded_model = _detect_loaded_llama_model() if swap_ok else None
        configured_models = []
        if swap_ok and isinstance(swap_models, dict):
            configured_models = [
                m.get("id") for m in swap_models.get("data", []) if isinstance(m, dict)
            ]

        gpu_procs = []
        for pid, mem_mib, pname in gpu.processes:
            low = pname.lower()
            is_llm = ("llama-server" in low) or ("llama-swap" in low)
            short_name = Path(pname.split()[0]).name if pname else "unknown"
            if "trading-exp" in low:
                short_name = "trading-exp (python3)"
            elif "chrome" in low:
                short_name = "chrome (desktop/gpu)"
            gpu_procs.append(
                {
                    "pid": pid,
                    "used_mib": mem_mib,
                    "used_gb": round(mem_mib * 1.048576 / 1000.0, 2),
                    "name": short_name,
                    "raw_name": pname[:120],
                    "is_llm": is_llm,
                }
            )

        active_job = self._jobs.get(self._active_job_id) if self._active_job_id else None
        return {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "gpu": {
                "name": gpu.name,
                "total_mib": gpu.total_mib,
                "used_mib": gpu.used_mib,
                "free_mib": gpu.free_mib,
                "total_gb": round(gpu.total_gb, 2),
                "used_gb": round(gpu.used_gb, 2),
                "free_gb": round(gpu.free_gb, 2),
                **extras,
                "processes": gpu_procs,
            },
            "ram": {
                "total_gib": round(vm.total / (1024**3), 1),
                "used_gib": round(vm.used / (1024**3), 1),
                "available_gib": round(vm.available / (1024**3), 1),
                "used_pct": round(vm.percent, 1),
            },
            "swap": {
                "total_gib": round(sw.total / (1024**3), 2),
                "used_gib": round(sw.used / (1024**3), 2),
                "free_mib": round(sw.free / (1024**2), 0),
                "tight_warning": (sw.free / (1024**2)) < 1024,
            },
            "services": {
                "llama_swap": {
                    "running": swap_ok,
                    "url": "http://127.0.0.1:8080/v1",
                    "loaded_model": loaded_model,
                    "models": configured_models,
                },
                "open_webui": {
                    "running": webui_ok,
                    "url": "http://127.0.0.1:3000",
                },
                "jupyter": {
                    "running": jupyter_ok,
                    "url": "http://127.0.0.1:8888",
                },
            },
            "active_job": (
                {
                    "id": active_job.id,
                    "job_key": active_job.job_key,
                    "label": active_job.label,
                    "status": active_job.status,
                    "started_at": active_job.started_at,
                }
                if active_job and active_job.status == "running"
                else None
            ),
        }

    def start_llama_swap(self) -> dict[str, Any]:
        with self._lock:
            ok, _ = _check_http_ok("http://127.0.0.1:8080/v1/models", timeout=1.0)
            if ok:
                return {"ok": True, "already_running": True, "message": "llama-swap is already running on 127.0.0.1:8080."}

            if not LLAMA_SWAP_BIN.exists():
                return {"ok": False, "message": f"llama-swap binary missing at {LLAMA_SWAP_BIN}; run `make bootstrap`."}

            gpu = query_gpu()
            if gpu.free_gb < 22.0:
                return {
                    "ok": False,
                    "message": (
                        f"VRAM guard: only {gpu.free_gb:.1f} GB free (< 22.0 GB needed for qwen4-daily). "
                        "Stop heavy GPU processes or check active apps first."
                    ),
                }

            self._swap_logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] Starting llama-swap on 127.0.0.1:8080...")
            proc = subprocess.Popen(
                [
                    str(LLAMA_SWAP_BIN),
                    "-config",
                    str(REPO_ROOT / "configs" / "llama-swap.yaml"),
                    "-listen",
                    "127.0.0.1:8080",
                ],
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            self._swap_proc = proc
            threading.Thread(
                target=self._stream_pipe,
                args=(proc.stdout, self._swap_logs, "llama-swap"),
                daemon=True,
            ).start()

        # Wait up to 15s for proxy readiness outside lock
        for _ in range(30):
            ok, _ = _check_http_ok("http://127.0.0.1:8080/v1/models", timeout=1.0)
            if ok:
                return {"ok": True, "already_running": False, "message": "llama-swap started cleanly on 127.0.0.1:8080."}
            if proc.poll() is not None:
                tail = "\n".join(list(self._swap_logs)[-10:])
                return {"ok": False, "message": f"llama-swap exited early ({proc.returncode}):\n{tail}"}
            time.sleep(0.5)
        return {"ok": False, "message": "Timed out waiting for llama-swap on 127.0.0.1:8080."}

    def stop_llama_swap(self, include_webui: bool = False) -> dict[str, Any]:
        with self._lock:
            self._swap_logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] Stopping llama-swap / llama-server...")
            if self._swap_proc is not None and self._swap_proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self._swap_proc.pid), signal.SIGTERM)
                except OSError:
                    pass
            self._swap_proc = None
        stopped = stop_serving_procs(include_webui=include_webui)
        return {"ok": True, "stopped_count": stopped, "message": f"Stopped {stopped} local serving process(es)."}

    def toggle_companion(self, service: str, action: str) -> dict[str, Any]:
        if service == "open_webui":
            if action == "start":
                ok, _ = _check_http_ok("http://127.0.0.1:3000/health", timeout=0.8)
                if ok:
                    return {"ok": True, "message": "Open WebUI is already running at http://127.0.0.1:3000."}
                self._webui_proc = subprocess.Popen(
                    ["bash", str(REPO_ROOT / "scripts" / "start_webui.sh")],
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                return {"ok": True, "message": "Launching Open WebUI at http://127.0.0.1:3000 (takes ~8-15s to warm up)."}
            stop_serving_procs(include_webui=True)
            return {"ok": True, "message": "Stopped Open WebUI."}
        if service == "jupyter":
            if action == "start":
                ok, _ = _check_http_ok("http://127.0.0.1:8888/api", timeout=0.8)
                if ok:
                    return {"ok": True, "message": "JupyterLab is already running at http://127.0.0.1:8888."}
                self._jupyter_proc = subprocess.Popen(
                    [str(UV_BIN), "run", "jupyter", "lab", "--ip=127.0.0.1", "--port=8888", "--no-browser"],
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                return {"ok": True, "message": "Launching JupyterLab at http://127.0.0.1:8888."}
            if self._jupyter_proc and self._jupyter_proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self._jupyter_proc.pid), signal.SIGTERM)
                except OSError:
                    pass
                self._jupyter_proc = None
            return {"ok": True, "message": "Stopped JupyterLab."}
        return {"ok": False, "message": f"Unknown companion service: {service!r}"}

    def get_swap_logs(self, tail: int = 200) -> list[str]:
        return list(self._swap_logs)[-tail:]

    # ── Allowlisted Lab Jobs ────────────────────────────────────────────────

    def start_job(self, job_key: str, *, stop_serving_first: bool = False) -> dict[str, Any]:
        if job_key not in LAB_JOBS:
            raise ValueError(f"Unknown lab job {job_key!r}. Allowed: {sorted(LAB_JOBS)}")
        spec = LAB_JOBS[job_key]

        with self._lock:
            if self._active_job_id:
                cur = self._jobs.get(self._active_job_id)
                if cur and cur.status == "running":
                    return {"ok": False, "message": f"Job {cur.label!r} is already running (id={cur.id})."}

        if spec["requires_stop_serving"]:
            swap_ok, _ = _check_http_ok("http://127.0.0.1:8080/v1/models", timeout=0.8)
            if swap_ok:
                if not stop_serving_first:
                    return {
                        "ok": False,
                        "needs_stop_serving": True,
                        "message": f"{spec['label']} requires stopping llama-swap first to free GPU VRAM.",
                    }
                self.stop_llama_swap(include_webui=False)
            gpu = query_gpu()
            if gpu.free_gb < spec["min_vram_gb"]:
                return {
                    "ok": False,
                    "message": (
                        f"VRAM guard failed for {spec['label']}: "
                        f"free={gpu.free_gb:.1f} GB < required={spec['min_vram_gb']:.1f} GB."
                    ),
                }

        jid = f"job_{uuid.uuid4().hex[:10]}"
        job = ManagedJob(id=jid, job_key=job_key, label=spec["label"])
        job.logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] Running: {' '.join(spec['cmd'])}")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            spec["cmd"],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )
        job.proc = proc

        with self._lock:
            self._jobs[jid] = job
            self._active_job_id = jid

        def _watch() -> None:
            self._stream_pipe(proc.stdout, job.logs, jid)
            rc = proc.wait()
            job.exit_code = rc
            job.ended_at = datetime.now(UTC).isoformat()
            if job.status == "running":
                job.status = "succeeded" if rc == 0 else "failed"
            job.logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] Finished with exit_code={rc} ({job.status})")

        threading.Thread(target=_watch, daemon=True).start()
        return {"ok": True, "job_id": jid, "label": job.label, "status": job.status}

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        job = self._jobs.get(job_id)
        if not job:
            return None
        return {
            "id": job.id,
            "job_key": job.job_key,
            "label": job.label,
            "status": job.status,
            "started_at": job.started_at,
            "ended_at": job.ended_at,
            "exit_code": job.exit_code,
            "logs": list(job.logs),
        }

    def list_jobs(self) -> list[dict[str, Any]]:
        out = [
            {
                "id": j.id,
                "job_key": j.job_key,
                "label": j.label,
                "status": j.status,
                "started_at": j.started_at,
                "ended_at": j.ended_at,
                "exit_code": j.exit_code,
                "log_lines": len(j.logs),
            }
            for j in self._jobs.values()
        ]
        out.sort(key=lambda x: x["started_at"], reverse=True)
        return out

    def abort_job(self, job_id: str) -> dict[str, Any]:
        job = self._jobs.get(job_id)
        if not job:
            return {"ok": False, "message": "Job not found."}
        if job.proc and job.proc.poll() is None:
            job.status = "aborted"
            try:
                os.killpg(os.getpgid(job.proc.pid), signal.SIGTERM)
            except OSError:
                pass
            return {"ok": True, "message": f"Sent SIGTERM to job {job_id}."}
        return {"ok": True, "message": f"Job {job_id} already finished ({job.status})."}

    def vault_inventory(self) -> dict[str, Any]:
        models_cfg = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text()) or {}
        swap_cfg = yaml.safe_load((REPO_ROOT / "configs" / "llama-swap.yaml").read_text()) or {}

        profiles = []
        for pid, pdata in (swap_cfg.get("models") or {}).items():
            profiles.append(
                {
                    "id": pid,
                    "name": pdata.get("name", pid),
                    "description": pdata.get("description", ""),
                    "requires_vram_gb": 29.5 if pid == "qwen4-max" else 23.0,
                }
            )

        cached_repos = []
        for key, m in (models_cfg.get("models") or {}).items():
            cached_repos.append(
                {
                    "key": key,
                    "repo_id": m.get("repo_id", ""),
                    "revision": m.get("revision", ""),
                    "gated": bool(m.get("gated", False)),
                }
            )

        home_hf = Path.home() / ".cache" / "huggingface" / "hub"
        external_models = (
            sorted(p.name for p in home_hf.glob("models--*"))
            if home_hf.exists()
            else []
        )

        return {
            "vault_root": str(VAULT),
            "vault_disk": _disk_stats(VAULT),
            "root_disk": _disk_stats(Path("/")),
            "profiles": profiles,
            "pinned_models": cached_repos,
            "hf_isolation": {
                "project_hf_home": str(VAULT / "hf_cache"),
                "home_hf_untouched_models": external_models,
                "isolated": not any("Qwen4" in m or "gemma" in m for m in external_models),
            },
        }
