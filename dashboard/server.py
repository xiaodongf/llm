#!/usr/bin/env python3
"""FastAPI backend & single-port SPA server for the Qwen4 Local Workbench Dashboard.

Runs strictly on 127.0.0.1:8500 (zero-sudo) via:
  make dashboard
  # or: uv run uvicorn dashboard.server:app --host 127.0.0.1 --port 8500
"""

from __future__ import annotations

import asyncio
import difflib
import json
import os
import queue
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

load_dotenv(REPO_ROOT / ".env")

from dashboard.process_manager import LAB_JOBS, ProcessManager  # noqa: E402
from dashboard.session_store import SessionStore  # noqa: E402
from integration.examples.coding_agent_cli import (  # noqa: E402
    IGNORED_DIRS,
    _is_secret_env_file,
    run_coding_agent,
)
from integration.examples.repo_qa_refactor import (  # noqa: E402
    RefactorEdit,
    run_repo_qa,
    run_repo_refactor,
)
from integration.qwen4_client import (  # noqa: E402
    Qwen4Client,
    Qwen4Config,
    ReasoningEffort,
    load_presets,
)

REPORTS_DIR = REPO_ROOT / "reports"
FRONTEND_DIST = Path(__file__).resolve().parent / "frontend" / "dist"
VAULT = Path(os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store"))
EVAL_DIR = VAULT / "eval_logs"

DEFAULT_WORKSPACES = [
    str(REPO_ROOT),
    str(Path.home() / "workspace" / "trading-exp"),
]

# ── Request Models ──────────────────────────────────────────────────────────


class CreateSessionReq(BaseModel):
    title: str = "New Qwen4 Chat"
    model: str = "qwen4-daily"
    preset: str = "thinking_default"
    reasoning_effort: ReasoningEffort = "high"
    system_prompt: str = ""


class RenameSessionReq(BaseModel):
    title: str


class ChatMessageIn(BaseModel):
    role: str
    content: str = ""
    reasoning_content: str = ""
    image_data_url: str | None = None


class ChatStreamReq(BaseModel):
    session_id: str | None = None
    model: str = "qwen4-daily"
    preset: str = "thinking_default"
    reasoning_effort: ReasoningEffort = "high"
    preserve_thinking: bool = True
    temperature: float | None = None
    max_tokens: int = Field(default=2048, ge=64, le=16384)
    system_prompt: str = ""
    messages: list[ChatMessageIn]


class WarmupReq(BaseModel):
    model: str = "qwen4-daily"


class CompanionReq(BaseModel):
    service: str
    action: str


class AgentRunReq(BaseModel):
    task: str
    workspace: str = str(REPO_ROOT)
    model: str = "qwen4-daily"
    reasoning_effort: ReasoningEffort = "high"
    preserve_thinking: bool = True
    allow_write: bool = False
    allow_exec: bool = False
    max_turns: int = Field(default=8, ge=1, le=20)
    max_tokens: int = Field(default=2048, ge=256, le=8192)


class RepoQAReq(BaseModel):
    workspace: str = str(REPO_ROOT)
    paths: list[str]
    prompt: str
    model: str = "qwen4-daily"
    effort: ReasoningEffort = "high"
    max_chars: int = Field(default=96_000, ge=4000, le=300_000)


class RepoRefactorPlanReq(BaseModel):
    workspace: str = str(REPO_ROOT)
    paths: list[str]
    instruction: str
    model: str = "qwen4-daily"
    effort: ReasoningEffort = "high"
    max_chars: int = Field(default=96_000, ge=4000, le=300_000)


class RepoRefactorApplyReq(BaseModel):
    workspace: str
    edits: list[RefactorEdit]


class CompareEffortReq(BaseModel):
    prompt: str
    model: str = "qwen4-daily"
    efforts: list[ReasoningEffort] = Field(default_factory=lambda: ["off", "low", "high", "xhigh"])
    max_tokens: int = Field(default=1024, ge=128, le=4096)


class RunJobReq(BaseModel):
    job_key: str
    stop_serving_first: bool = False


# ── App Factory ─────────────────────────────────────────────────────────────


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def create_app(
    *,
    session_store: SessionStore | None = None,
    process_manager: ProcessManager | None = None,
    client: Qwen4Client | None = None,
) -> FastAPI:
    app = FastAPI(title="Qwen4 Local Workbench Dashboard", version="1.0.0")

    # Allow local Vite dev server during UI iteration only (localhost origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8500",
            "http://localhost:8500",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    store = session_store or SessionStore()
    pm = process_manager or ProcessManager()
    qwen_cli = client or Qwen4Client(Qwen4Config())
    active_agent_cancels: dict[str, threading.Event] = {}

    # ── System & Runtime Control ────────────────────────────────────────────

    @app.get("/api/system/status")
    def get_system_status() -> dict[str, Any]:
        return pm.hardware_status()

    @app.get("/api/system/models")
    def get_system_models() -> dict[str, Any]:
        presets = {k: v.model_dump() for k, v in load_presets().items()}
        inv = pm.vault_inventory()
        return {
            **inv,
            "presets": presets,
            "default_workspaces": [w for w in DEFAULT_WORKSPACES if Path(w).is_dir()],
            "lab_jobs": LAB_JOBS,
        }

    @app.post("/api/system/serve/start")
    def post_serve_start() -> dict[str, Any]:
        return pm.start_llama_swap()

    @app.post("/api/system/serve/stop")
    def post_serve_stop(include_webui: bool = False) -> dict[str, Any]:
        return pm.stop_llama_swap(include_webui=include_webui)

    @app.post("/api/system/warmup")
    def post_warmup(req: WarmupReq) -> dict[str, Any]:
        # Pre-check VRAM for qwen4-max
        status = pm.hardware_status()
        if not status["services"]["llama_swap"]["running"]:
            raise HTTPException(status_code=503, detail="llama-swap is stopped. Start serving first.")
        if req.model == "qwen4-max":
            loaded = status["services"]["llama_swap"]["loaded_model"]
            # If another model is loaded, llama-swap unloads it (~22 GB freed) before loading max
            effective_free = status["gpu"]["free_gb"] + (22.0 if loaded and loaded != "qwen4-max" else 0.0)
            if effective_free < 28.0:
                raise HTTPException(
                    status_code=409,
                    detail=f"Insufficient VRAM for qwen4-max (projected free {effective_free:.1f} GB < 28 GB). Close GPU-heavy apps first.",
                )
        try:
            resp = qwen_cli.chat(
                [{"role": "user", "content": "Reply with OK."}],
                model=req.model,
                preset="non_thinking",
                reasoning_effort="off",
                max_tokens=8,
            )
            return {
                "ok": True,
                "model": req.model,
                "latency_s": resp.telemetry.latency_s,
                "decode_tok_per_s": resp.telemetry.decode_tok_per_s,
            }
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Warmup failed for {req.model}: {exc}") from exc

    @app.post("/api/system/companion")
    def post_companion(req: CompanionReq) -> dict[str, Any]:
        return pm.toggle_companion(req.service, req.action)

    @app.get("/api/system/logs")
    def get_system_logs(tail: int = Query(default=200, ge=10, le=1500)) -> dict[str, Any]:
        return {"lines": pm.get_swap_logs(tail=tail)}

    # ── Sessions & Chat Streaming ───────────────────────────────────────────

    @app.get("/api/sessions")
    def list_sessions() -> dict[str, Any]:
        return {"sessions": store.list_sessions()}

    @app.post("/api/sessions")
    def create_session(req: CreateSessionReq) -> dict[str, Any]:
        return store.create_session(**req.model_dump())

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        try:
            doc = store.get_session(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if doc is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return doc

    @app.patch("/api/sessions/{session_id}")
    def rename_session(session_id: str, req: RenameSessionReq) -> dict[str, Any]:
        try:
            doc = store.rename_session(session_id, req.title)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if doc is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return doc

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str) -> dict[str, Any]:
        try:
            ok = store.delete_session(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"ok": True}

    @app.get("/api/sessions/{session_id}/export")
    def export_session(session_id: str) -> PlainTextResponse:
        try:
            md = store.export_markdown(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if md is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return PlainTextResponse(md, media_type="text/markdown")

    @app.post("/api/chat/stream")
    async def post_chat_stream(req: ChatStreamReq) -> StreamingResponse:
        oai_messages: list[dict[str, Any]] = []
        if req.system_prompt.strip():
            oai_messages.append({"role": "system", "content": req.system_prompt.strip()})

        has_image = False
        for m in req.messages:
            if m.role == "user" and m.image_data_url:
                has_image = True
                oai_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": m.content or "Describe this image."},
                            {"type": "image_url", "image_url": {"url": m.image_data_url}},
                        ],
                    }
                )
            elif m.role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": m.content}
                if req.preserve_thinking and m.reasoning_content:
                    entry["reasoning_content"] = m.reasoning_content
                oai_messages.append(entry)
            else:
                oai_messages.append({"role": m.role, "content": m.content})

        target_model = "qwen4-vision" if (has_image and req.model == "qwen4-daily") else req.model

        q: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

        def _worker() -> None:
            try:
                q.put(("meta", {"model": target_model, "preset": req.preset, "reasoning_effort": req.reasoning_effort}))
                final_resp = None
                for chunk in qwen_cli.stream_chat(
                    oai_messages,
                    model=target_model,
                    preset=req.preset,
                    reasoning_effort=req.reasoning_effort,
                    preserve_thinking=req.preserve_thinking,
                    temperature=req.temperature,
                    max_tokens=req.max_tokens,
                ):
                    if chunk.reasoning_delta:
                        q.put(("reasoning_delta", {"delta": chunk.reasoning_delta}))
                    if chunk.content_delta:
                        q.put(("content_delta", {"delta": chunk.content_delta}))
                    if chunk.done and chunk.final_response is not None:
                        final_resp = chunk.final_response

                if final_resp is not None:
                    # Persist into session if session_id provided
                    if req.session_id:
                        doc = store.get_session(req.session_id)
                        if doc is not None:
                            saved_msgs = [m.model_dump() for m in req.messages]
                            saved_msgs.append(
                                {
                                    "role": "assistant",
                                    "content": final_resp.content,
                                    "reasoning_content": final_resp.reasoning_content,
                                    "telemetry": final_resp.telemetry.model_dump(),
                                }
                            )
                            doc["messages"] = saved_msgs
                            doc["model"] = target_model
                            doc["preset"] = req.preset
                            doc["reasoning_effort"] = req.reasoning_effort
                            doc["system_prompt"] = req.system_prompt
                            if doc.get("title") == "New Qwen4 Chat" and req.messages:
                                first_user = next((m.content for m in req.messages if m.role == "user" and m.content.strip()), "")
                                if first_user:
                                    doc["title"] = first_user.strip().splitlines()[0][:56]
                            store.save_session(doc)
                    q.put(
                        (
                            "done",
                            {
                                "content": final_resp.content,
                                "reasoning_content": final_resp.reasoning_content,
                                "telemetry": final_resp.telemetry.model_dump(),
                            },
                        )
                    )
            except Exception as exc:
                q.put(("error", {"message": f"{type(exc).__name__}: {exc}"}))
            finally:
                q.put(None)

        threading.Thread(target=_worker, daemon=True).start()

        async def _gen():
            while True:
                item = await asyncio.to_thread(q.get)
                if item is None:
                    break
                ev, payload = item
                yield _sse(ev, payload)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    # ── Coding Agent Studio ─────────────────────────────────────────────────

    @app.get("/api/agent/runs")
    def list_agent_runs() -> dict[str, Any]:
        return {"runs": store.list_agent_runs()}

    @app.post("/api/agent/abort/{run_id}")
    def abort_agent_run(run_id: str) -> dict[str, Any]:
        ev = active_agent_cancels.get(run_id)
        if ev is not None:
            ev.set()
            return {"ok": True, "message": f"Abort signal sent to {run_id}."}
        return {"ok": False, "message": "Run not active."}

    @app.post("/api/agent/run")
    async def post_agent_run(req: AgentRunReq) -> StreamingResponse:
        ws = Path(req.workspace).expanduser().resolve()
        if not ws.is_dir():
            raise HTTPException(status_code=400, detail=f"Workspace directory not found: {ws}")

        run_id = f"agent_{uuid.uuid4().hex[:10]}"
        cancel_ev = threading.Event()
        active_agent_cancels[run_id] = cancel_ev
        q: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

        def _worker() -> None:
            events_log: list[dict[str, Any]] = []
            try:
                q.put(("run_id", {"run_id": run_id}))

                def _on_ev(ev: dict[str, Any]) -> None:
                    events_log.append(ev)
                    q.put((ev["type"], ev))

                res = run_coding_agent(
                    task=req.task,
                    workspace=ws,
                    client=qwen_cli,
                    model=req.model,
                    reasoning_effort=req.reasoning_effort,
                    preserve_thinking=req.preserve_thinking,
                    allow_write=req.allow_write,
                    allow_exec=req.allow_exec,
                    max_turns=req.max_turns,
                    max_tokens=req.max_tokens,
                    verbose=False,
                    on_event=_on_ev,
                    cancel_event=cancel_ev,
                )
                store.save_agent_run(run_id, {"request": req.model_dump(), "result": res.model_dump()})
            except Exception as exc:
                q.put(("error", {"message": f"{type(exc).__name__}: {exc}"}))
            finally:
                active_agent_cancels.pop(run_id, None)
                q.put(None)

        threading.Thread(target=_worker, daemon=True).start()

        async def _gen():
            while True:
                item = await asyncio.to_thread(q.get)
                if item is None:
                    break
                ev, payload = item
                yield _sse(ev, payload)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    # ── Repo Q&A & Structured Refactorer ────────────────────────────────────

    @app.get("/api/repo/tree")
    def get_repo_tree(workspace: str = Query(default=str(REPO_ROOT))) -> dict[str, Any]:
        root = Path(workspace).expanduser().resolve()
        if not root.is_dir():
            raise HTTPException(status_code=400, detail=f"Workspace directory not found: {root}")
        files: list[dict[str, Any]] = []
        for p in sorted(root.rglob("*")):
            rel_parts = p.relative_to(root).parts
            if any(part in IGNORED_DIRS for part in rel_parts):
                continue
            if not p.is_file() or _is_secret_env_file(p):
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if sz > 512_000:
                continue
            files.append(
                {
                    "path": p.relative_to(root).as_posix(),
                    "size_bytes": sz,
                    "approx_tokens": max(1, sz // 4),
                }
            )
            if len(files) >= 400:
                break
        return {"workspace": str(root), "files": files}

    @app.post("/api/repo/qa")
    async def post_repo_qa(req: RepoQAReq) -> dict[str, Any]:
        if not req.paths:
            raise HTTPException(status_code=400, detail="Select at least one file or directory.")
        try:
            ans, packed, tel = await asyncio.to_thread(
                run_repo_qa,
                req.paths,
                req.prompt,
                workspace_root=req.workspace,
                client=qwen_cli,
                model=req.model,
                effort=req.effort,
                max_chars=req.max_chars,
            )
            return {
                "answer": ans,
                "packed": {
                    "files": packed.files,
                    "approx_tokens": packed.approx_tokens,
                    "truncated_files": packed.truncated_files,
                },
                "telemetry": tel,
            }
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/repo/refactor/plan")
    async def post_repo_refactor_plan(req: RepoRefactorPlanReq) -> dict[str, Any]:
        if not req.paths:
            raise HTTPException(status_code=400, detail="Select at least one file or directory.")
        try:
            plan, diffs, packed, tel = await asyncio.to_thread(
                run_repo_refactor,
                req.paths,
                req.instruction,
                workspace_root=req.workspace,
                client=qwen_cli,
                model=req.model,
                effort=req.effort,
                max_chars=req.max_chars,
                apply_changes=False,
            )
            return {
                "plan": plan.model_dump(),
                "diffs": diffs,
                "packed": {
                    "files": packed.files,
                    "approx_tokens": packed.approx_tokens,
                    "truncated_files": packed.truncated_files,
                },
                "telemetry": tel,
            }
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/repo/refactor/apply")
    def post_repo_refactor_apply(req: RepoRefactorApplyReq) -> dict[str, Any]:
        root = Path(req.workspace).expanduser().resolve()
        if not root.is_dir():
            raise HTTPException(status_code=400, detail=f"Workspace directory not found: {root}")
        applied: list[dict[str, Any]] = []
        for edit in req.edits:
            fpath = (root / edit.file_path).resolve()
            if not fpath.is_relative_to(root):
                raise HTTPException(status_code=403, detail=f"Path escapes workspace: {edit.file_path}")
            if _is_secret_env_file(fpath):
                raise HTTPException(status_code=403, detail=f"Modifying secret env file blocked: {edit.file_path}")
            if not fpath.is_file():
                applied.append({"file_path": edit.file_path, "ok": False, "message": "File not found"})
                continue
            orig = fpath.read_text(encoding="utf-8")
            cnt = orig.count(edit.target_snippet)
            if cnt != 1:
                applied.append(
                    {"file_path": edit.file_path, "ok": False, "message": f"Target matched {cnt} times (must be 1)"}
                )
                continue
            updated = orig.replace(edit.target_snippet, edit.replacement_snippet, 1)
            udiff = "".join(
                difflib.unified_diff(
                    orig.splitlines(keepends=True),
                    updated.splitlines(keepends=True),
                    fromfile=f"a/{edit.file_path}",
                    tofile=f"b/{edit.file_path}",
                )
            )
            fpath.write_text(updated, encoding="utf-8")
            applied.append({"file_path": edit.file_path, "ok": True, "diff": udiff})
        return {"ok": all(x["ok"] for x in applied), "results": applied}

    # ── Deep Inspection Gallery, Live Effort Comparator & Lab Jobs ──────────

    @app.get("/api/inspection/catalog")
    def get_inspection_catalog() -> dict[str, Any]:
        charts = []
        if REPORTS_DIR.exists():
            for p in sorted(REPORTS_DIR.glob("*.html")):
                label = p.stem.replace("_", " ").title()
                phase = "Phase 2" if p.stem.startswith("phase2") else "Phase 3"
                charts.append(
                    {
                        "filename": p.name,
                        "label": label,
                        "phase": phase,
                        "url": f"/reports/{p.name}",
                        "size_kb": round(p.stat().st_size / 1024.0, 1),
                    }
                )
        md_reports = []
        if REPORTS_DIR.exists():
            for p in sorted(REPORTS_DIR.glob("*.md")):
                md_reports.append(
                    {
                        "filename": p.name,
                        "label": p.stem.replace("_", " ").title(),
                        "content": p.read_text(encoding="utf-8"),
                    }
                )
        return {
            "charts": charts,
            "reports": md_reports,
            "lab_jobs": LAB_JOBS,
            "recent_jobs": pm.list_jobs(),
        }

    @app.get("/reports/{filename}")
    def serve_report_file(filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".html"):
            raise HTTPException(status_code=400, detail="Invalid report filename")
        target = (REPORTS_DIR / filename).resolve()
        if not target.is_relative_to(REPORTS_DIR.resolve()) or not target.is_file():
            raise HTTPException(status_code=404, detail="Report chart not found")
        return FileResponse(target, media_type="text/html")

    @app.post("/api/inspection/compare-effort")
    async def post_compare_effort(req: CompareEffortReq) -> StreamingResponse:
        q: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

        def _worker() -> None:
            try:
                for eff in req.efforts:
                    q.put(("effort_start", {"effort": eff}))
                    preset = "non_thinking" if eff == "off" else "deterministic_coding"
                    final_resp = None
                    for ch in qwen_cli.stream_chat(
                        [{"role": "user", "content": req.prompt}],
                        model=req.model,
                        preset=preset,
                        reasoning_effort=eff,
                        preserve_thinking=(eff != "off"),
                        max_tokens=req.max_tokens,
                    ):
                        if ch.done and ch.final_response is not None:
                            final_resp = ch.final_response
                    if final_resp is not None:
                        q.put(
                            (
                                "effort_done",
                                {
                                    "effort": eff,
                                    "content": final_resp.content,
                                    "reasoning_content": final_resp.reasoning_content,
                                    "telemetry": final_resp.telemetry.model_dump(),
                                },
                            )
                        )
                q.put(("all_done", {"ok": True}))
            except Exception as exc:
                q.put(("error", {"message": f"{type(exc).__name__}: {exc}"}))
            finally:
                q.put(None)

        threading.Thread(target=_worker, daemon=True).start()

        async def _gen():
            while True:
                item = await asyncio.to_thread(q.get)
                if item is None:
                    break
                ev, payload = item
                yield _sse(ev, payload)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.post("/api/jobs/run")
    def post_run_job(req: RunJobReq) -> dict[str, Any]:
        try:
            return pm.start_job(req.job_key, stop_serving_first=req.stop_serving_first)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/jobs")
    def get_jobs() -> dict[str, Any]:
        return {"jobs": pm.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        data = pm.get_job(job_id)
        if data is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return data

    @app.post("/api/jobs/{job_id}/abort")
    def post_abort_job(job_id: str) -> dict[str, Any]:
        return pm.abort_job(job_id)

    # ── Serve Compiled React SPA ────────────────────────────────────────────

    if (FRONTEND_DIST / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        index_html = FRONTEND_DIST / "index.html"
        if index_html.is_file():
            # Serve exact static file in dist if requested (e.g. favicon.svg)
            if full_path:
                cand = (FRONTEND_DIST / full_path).resolve()
                if cand.is_relative_to(FRONTEND_DIST.resolve()) and cand.is_file():
                    return FileResponse(cand)
            return FileResponse(index_html)
        return PlainTextResponse(
            "Dashboard frontend not built yet. Run `make dashboard-build` first.",
            status_code=503,
        )

    return app


app = create_app()
