"""Typed response, tool-call, streaming, and telemetry models for Qwen4Client."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field


class UsageTelemetry(BaseModel):
    """Per-call token accounting, server timings, and wall-clock latency."""

    model: str
    preset: str
    reasoning_effort: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_chars: int = 0
    content_chars: int = 0
    latency_s: float = 0.0
    ttft_s: float | None = None
    prompt_tok_per_s: float | None = None
    decode_tok_per_s: float | None = None


class ToolCallRequest(BaseModel):
    """Parsed OpenAI function tool call emitted by Qwen4."""

    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    parse_error: str | None = None

    @classmethod
    def from_raw(cls, call_id: str, name: str, arguments_raw: str) -> ToolCallRequest:
        raw = arguments_raw or "{}"
        try:
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                return cls(
                    id=call_id,
                    name=name,
                    arguments_raw=raw,
                    arguments={},
                    parse_error=f"Expected JSON object for tool arguments, got {type(parsed).__name__}",
                )
            return cls(id=call_id, name=name, arguments_raw=raw, arguments=parsed, parse_error=None)
        except json.JSONDecodeError as exc:
            return cls(
                id=call_id,
                name=name,
                arguments_raw=raw,
                arguments={},
                parse_error=f"JSONDecodeError: {exc}",
            )


class Qwen4Response(BaseModel):
    """Normalized chat completion response with reasoning trace & multi-turn serialization."""

    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    finish_reason: str | None = None
    telemetry: UsageTelemetry

    def as_assistant_message(self, preserve_thinking: bool = True) -> dict[str, Any]:
        """Serialize as an OpenAI assistant message for multi-turn agent loops.

        When `preserve_thinking=True` and `reasoning_content` is non-empty, includes
        `reasoning_content` so Qwen4's Jinja template retains chain-of-thought across
        tool-calling turns without re-deriving intermediate plans.
        """
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": self.content if self.content else None,
        }
        if preserve_thinking and self.reasoning_content:
            msg["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_raw},
                }
                for tc in self.tool_calls
            ]
        return msg


class StreamChunk(BaseModel):
    """Incremental chunk yielded by `Qwen4Client.stream_chat`."""

    reasoning_delta: str = ""
    content_delta: str = ""
    done: bool = False
    final_response: Qwen4Response | None = None
