"""Offline FastAPI tests for dashboard/server.py, session_store.py, and security guards."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from dashboard.server import create_app
from dashboard.session_store import SessionStore
from integration.qwen4_client.types import Qwen4Response, StreamChunk, UsageTelemetry


class _FakeQwen4Client:
    """Deterministic offline stub for streaming & chat tests."""

    def stream_chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> Iterator[StreamChunk]:
        model = kwargs.get("model") or "qwen4-daily"
        effort = kwargs.get("reasoning_effort") or "high"
        yield StreamChunk(reasoning_delta="Checking step 1.", done=False)
        yield StreamChunk(content_delta="Hello ", done=False)
        yield StreamChunk(content_delta="from Qwen4!", done=False)
        final = Qwen4Response(
            content="Hello from Qwen4!",
            reasoning_content="Checking step 1.",
            telemetry=UsageTelemetry(
                model=model,
                preset=str(kwargs.get("preset", "thinking_default")),
                reasoning_effort=str(effort),
                prompt_tokens=20,
                completion_tokens=12,
                total_tokens=32,
                reasoning_chars=16,
                content_chars=17,
                latency_s=0.12,
                ttft_s=0.04,
                decode_tok_per_s=155.0,
            ),
        )
        yield StreamChunk(done=True, final_response=final)


def _make_client(tmp_path: Path) -> TestClient:
    store = SessionStore(root_dir=tmp_path / "dash_store")
    app = create_app(session_store=store, client=_FakeQwen4Client())  # type: ignore[arg-type]
    return TestClient(app)


def test_session_crud_and_export(tmp_path: Path):
    tc = _make_client(tmp_path)
    r = tc.post("/api/sessions", json={"title": "Test Session", "model": "qwen4-daily"})
    assert r.status_code == 200
    sid = r.json()["id"]

    # List & get
    assert any(s["id"] == sid for s in tc.get("/api/sessions").json()["sessions"])
    assert tc.get(f"/api/sessions/{sid}").json()["title"] == "Test Session"

    # Rename
    r2 = tc.patch(f"/api/sessions/{sid}", json={"title": "Renamed Chat"})
    assert r2.status_code == 200 and r2.json()["title"] == "Renamed Chat"

    # Reject traversal IDs
    assert tc.get("/api/sessions/bad..id").status_code == 400

    # Export Markdown
    exp = tc.get(f"/api/sessions/{sid}/export")
    assert exp.status_code == 200 and "# Renamed Chat" in exp.text

    # Delete
    assert tc.delete(f"/api/sessions/{sid}").status_code == 200
    assert tc.get(f"/api/sessions/{sid}").status_code == 404


def test_chat_stream_persists_session_and_auto_routes_vision(tmp_path: Path):
    tc = _make_client(tmp_path)
    sid = tc.post("/api/sessions", json={"title": "New Qwen4 Chat"}).json()["id"]

    resp = tc.post(
        "/api/chat/stream",
        json={
            "session_id": sid,
            "model": "qwen4-daily",
            "preset": "thinking_default",
            "reasoning_effort": "high",
            "messages": [{"role": "user", "content": "Explain DeltaNet briefly."}],
        },
    )
    assert resp.status_code == 200
    body = resp.text
    assert "event: reasoning_delta" in body
    assert "event: content_delta" in body
    assert "event: done" in body

    saved = tc.get(f"/api/sessions/{sid}").json()
    assert len(saved["messages"]) == 2
    assert saved["messages"][1]["content"] == "Hello from Qwen4!"
    assert saved["title"] == "Explain DeltaNet briefly."

    # Image message with qwen4-daily auto-routes to qwen4-vision
    resp_img = tc.post(
        "/api/chat/stream",
        json={
            "model": "qwen4-daily",
            "messages": [
                {"role": "user", "content": "What is in this image?", "image_data_url": "data:image/png;base64,AAAA"}
            ],
        },
    )
    assert resp_img.status_code == 200
    assert '"model": "qwen4-vision"' in resp_img.text


def test_repo_tree_and_refactor_apply_guards(tmp_path: Path):
    tc = _make_client(tmp_path)
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "app.py").write_text("x = 1\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET=abc\n", encoding="utf-8")

    tree = tc.get("/api/repo/tree", params={"workspace": str(ws)}).json()
    paths = [f["path"] for f in tree["files"]]
    assert "app.py" in paths
    assert ".env" not in paths

    # Block path traversal
    r_trav = tc.post(
        "/api/repo/refactor/apply",
        json={
            "workspace": str(ws),
            "edits": [
                {
                    "file_path": "../../etc/passwd",
                    "rationale": "bad",
                    "target_snippet": "root",
                    "replacement_snippet": "x",
                }
            ],
        },
    )
    assert r_trav.status_code == 403

    # Block .env edits
    r_env = tc.post(
        "/api/repo/refactor/apply",
        json={
            "workspace": str(ws),
            "edits": [
                {
                    "file_path": ".env",
                    "rationale": "bad",
                    "target_snippet": "abc",
                    "replacement_snippet": "xyz",
                }
            ],
        },
    )
    assert r_env.status_code == 403

    # Valid edit applies cleanly
    r_ok = tc.post(
        "/api/repo/refactor/apply",
        json={
            "workspace": str(ws),
            "edits": [
                {
                    "file_path": "app.py",
                    "rationale": "bump",
                    "target_snippet": "x = 1",
                    "replacement_snippet": "x = 2",
                }
            ],
        },
    )
    assert r_ok.status_code == 200 and r_ok.json()["ok"] is True
    assert (ws / "app.py").read_text(encoding="utf-8") == "x = 2\n"


def test_inspection_catalog_and_job_allowlist(tmp_path: Path):
    tc = _make_client(tmp_path)
    cat = tc.get("/api/inspection/catalog").json()
    assert len(cat["charts"]) >= 9
    assert len(cat["reports"]) >= 4

    # Serve valid HTML chart & block non-html/traversal
    chart_name = cat["charts"][0]["filename"]
    assert tc.get(f"/reports/{chart_name}").status_code == 200
    assert tc.get("/reports/phase1_benchmarks.md").status_code == 400

    # Reject unknown/arbitrary job keys
    assert tc.post("/api/jobs/run", json={"job_key": "rm -rf /"}).status_code == 400


def test_system_models_and_hf_isolation(tmp_path: Path):
    tc = _make_client(tmp_path)
    data = tc.get("/api/system/models").json()
    assert "thinking_default" in data["presets"]
    assert data["hf_isolation"]["isolated"] is True
    assert len(data["profiles"]) >= 3
