"""Persistent JSON session & agent-run storage under /mnt/data2/llm-store/dashboard."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _default_dashboard_dir() -> Path:
    vault = os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store")
    return Path(vault) / "dashboard"


class SessionStore:
    """Stores chat sessions and agent run traces as atomic JSON files."""

    def __init__(self, root_dir: Path | str | None = None) -> None:
        self.root = Path(root_dir) if root_dir is not None else _default_dashboard_dir()
        self.sessions_dir = self.root / "sessions"
        self.agents_dir = self.root / "agent_runs"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.agents_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_id(item_id: str) -> str:
        if not _SAFE_ID_RE.match(item_id):
            raise ValueError(f"Invalid session/run identifier: {item_id!r}")
        return item_id

    @staticmethod
    def _atomic_write(path: Path, data: dict[str, Any]) -> None:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)

    # ── Chat Sessions ───────────────────────────────────────────────────────

    def list_sessions(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for p in self.sessions_dir.glob("*.json"):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                msgs = raw.get("messages") or []
                items.append(
                    {
                        "id": raw["id"],
                        "title": raw.get("title") or "Untitled Chat",
                        "model": raw.get("model", "qwen4-daily"),
                        "preset": raw.get("preset", "thinking_default"),
                        "reasoning_effort": raw.get("reasoning_effort", "high"),
                        "message_count": len(msgs),
                        "updated_at": raw.get("updated_at", ""),
                        "created_at": raw.get("created_at", ""),
                    }
                )
            except (OSError, json.JSONDecodeError, KeyError):
                continue
        items.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
        return items

    def create_session(
        self,
        *,
        title: str = "New Qwen4 Chat",
        model: str = "qwen4-daily",
        preset: str = "thinking_default",
        reasoning_effort: str = "high",
        system_prompt: str = "",
    ) -> dict[str, Any]:
        sid = f"chat_{uuid.uuid4().hex[:12]}"
        now = datetime.now(UTC).isoformat()
        doc: dict[str, Any] = {
            "id": sid,
            "title": title.strip() or "New Qwen4 Chat",
            "model": model,
            "preset": preset,
            "reasoning_effort": reasoning_effort,
            "system_prompt": system_prompt,
            "messages": [],
            "created_at": now,
            "updated_at": now,
        }
        self._atomic_write(self.sessions_dir / f"{sid}.json", doc)
        return doc

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        sid = self._validate_id(session_id)
        p = self.sessions_dir / f"{sid}.json"
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def save_session(self, session: dict[str, Any]) -> dict[str, Any]:
        sid = self._validate_id(str(session["id"]))
        session["updated_at"] = datetime.now(UTC).isoformat()
        self._atomic_write(self.sessions_dir / f"{sid}.json", session)
        return session

    def rename_session(self, session_id: str, title: str) -> dict[str, Any] | None:
        doc = self.get_session(session_id)
        if doc is None:
            return None
        doc["title"] = title.strip()[:120] or doc["title"]
        return self.save_session(doc)

    def delete_session(self, session_id: str) -> bool:
        sid = self._validate_id(session_id)
        p = self.sessions_dir / f"{sid}.json"
        if p.exists():
            p.unlink()
            return True
        return False

    def export_markdown(self, session_id: str) -> str | None:
        doc = self.get_session(session_id)
        if doc is None:
            return None
        lines = [
            f"# {doc.get('title', 'Qwen4 Chat')}",
            "",
            f"- **Model:** `{doc.get('model', 'qwen4-daily')}` · **Preset:** `{doc.get('preset', '')}` · **Updated:** {doc.get('updated_at', '')}",
            "",
        ]
        if doc.get("system_prompt"):
            lines += ["## System Prompt", "", doc["system_prompt"], ""]
        for m in doc.get("messages", []):
            role = str(m.get("role", "user")).capitalize()
            lines.append(f"## {role}")
            lines.append("")
            if m.get("reasoning_content"):
                lines += [
                    "<details><summary>Thinking Trace</summary>",
                    "",
                    m["reasoning_content"],
                    "",
                    "</details>",
                    "",
                ]
            lines.append(m.get("content") or "")
            lines.append("")
        return "\n".join(lines)

    # ── Agent Runs ──────────────────────────────────────────────────────────

    def save_agent_run(self, run_id: str, record: dict[str, Any]) -> dict[str, Any]:
        rid = self._validate_id(run_id)
        payload = {"id": rid, "saved_at": datetime.now(UTC).isoformat(), **record}
        self._atomic_write(self.agents_dir / f"{rid}.json", payload)
        return payload

    def list_agent_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        for p in self.agents_dir.glob("*.json"):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                runs.append(raw)
            except (OSError, json.JSONDecodeError):
                continue
        runs.sort(key=lambda x: x.get("saved_at", ""), reverse=True)
        return runs[:limit]
