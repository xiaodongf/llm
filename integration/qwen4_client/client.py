"""Reusable typed Python client SDK for local Qwen/Qwen4-35B-A3B via llama-swap."""

from __future__ import annotations

import base64
import mimetypes
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TypeVar

import httpx
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from .config import Qwen4Config, ReasoningEffort, SamplingPreset, load_presets
from .types import Qwen4Response, StreamChunk, ToolCallRequest, UsageTelemetry

T = TypeVar("T", bound=BaseModel)

_THINK_RE = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def split_inline_thinking(content: str, reasoning_content: str = "") -> tuple[str, str]:
    """Extract `<think>...</think>` blocks if a backend returns inline thinking tags."""
    if reasoning_content:
        return content, reasoning_content
    if not content:
        return "", ""
    m = _THINK_RE.search(content)
    if not m:
        return content, ""
    think = m.group(1).strip()
    clean = (content[: m.start()] + content[m.end() :]).strip()
    return clean, think


def extract_json_payload(text: str) -> str:
    """Extract raw JSON object/array from a response, stripping optional Markdown fences."""
    s = (text or "").strip()
    m = _JSON_FENCE_RE.search(s)
    if m:
        s = m.group(1).strip()
    if s.startswith("{") or s.startswith("["):
        return s
    start_obj = s.find("{")
    end_obj = s.rfind("}")
    if start_obj != -1 and end_obj > start_obj:
        return s[start_obj : end_obj + 1]
    return s


def encode_image_data_url(image: Path | str | bytes, mime_type: str | None = None) -> str:
    """Encode a local image path or raw bytes into a base64 `data:` URI."""
    if isinstance(image, (Path, str)):
        p = Path(image)
        if not p.exists():
            raise FileNotFoundError(f"Image file not found: {p}")
        data = p.read_bytes()
        guessed, _ = mimetypes.guess_type(str(p))
        mime = mime_type or guessed or "image/png"
    else:
        data = bytes(image)
        mime = mime_type or "image/png"
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


class Qwen4Client:
    """Typed OpenAI-compatible client tailored to local Qwen4-35B-A3B on llama-swap."""

    def __init__(self, config: Qwen4Config | None = None) -> None:
        self.config = config or Qwen4Config()
        self.presets: dict[str, SamplingPreset] = load_presets(self.config.sampling_yaml_path)
        self._openai = OpenAI(
            base_url=self.config.base_url,
            api_key=self.config.api_key,
            timeout=self.config.timeout_s,
            max_retries=1,
        )

    @property
    def root_url(self) -> str:
        url = self.config.base_url.rstrip("/")
        return url[:-3] if url.endswith("/v1") else url

    def health(self, timeout_s: float = 5.0) -> dict[str, Any]:
        """Check local llama-swap reachability and list loaded/configured models."""
        try:
            r = httpx.get(f"{self.config.base_url.rstrip('/')}/models", timeout=timeout_s)
            r.raise_for_status()
            data = r.json()
            models = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
            return {"ok": True, "status_code": r.status_code, "models": models}
        except Exception as exc:
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "hint": "Start the local gateway with `make serve` (127.0.0.1:8080).",
            }

    def list_models(self) -> list[str]:
        info = self.health()
        if not info.get("ok"):
            raise RuntimeError(f"llama-swap unreachable at {self.config.base_url}: {info.get('error')}")
        return list(info["models"])

    def resolve_preset(
        self,
        preset: str | SamplingPreset = "thinking_default",
        *,
        reasoning_effort: ReasoningEffort | None = None,
        enable_thinking: bool | None = None,
        preserve_thinking: bool | None = None,
        temperature: float | None = None,
    ) -> SamplingPreset:
        """Resolve a named preset and apply any per-call overrides safely."""
        if isinstance(preset, SamplingPreset):
            base = preset.model_copy(deep=True)
        else:
            if preset not in self.presets:
                valid = ", ".join(sorted(self.presets))
                raise ValueError(f"Unknown preset {preset!r}. Available: {valid}")
            base = self.presets[preset].model_copy(deep=True)

        updates: dict[str, Any] = {}
        if reasoning_effort is not None:
            updates["reasoning_effort"] = reasoning_effort
            if enable_thinking is None:
                updates["enable_thinking"] = reasoning_effort != "off"
            if preserve_thinking is None:
                updates["preserve_thinking"] = reasoning_effort != "off"
        if enable_thinking is not None:
            updates["enable_thinking"] = enable_thinking
        if preserve_thinking is not None:
            updates["preserve_thinking"] = preserve_thinking
        if temperature is not None:
            updates["temperature"] = temperature

        merged = base.model_dump()
        merged.update(updates)
        return SamplingPreset(**merged)

    def _build_request_kwargs(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None,
        sp: SamplingPreset,
        max_tokens: int,
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        response_format: dict[str, Any] | None,
        extra_body: dict[str, Any] | None,
        stream: bool,
    ) -> dict[str, Any]:
        body = sp.to_extra_body()
        if extra_body:
            for k, v in extra_body.items():
                if k == "chat_template_kwargs" and isinstance(v, dict):
                    body["chat_template_kwargs"].update(v)
                else:
                    body[k] = v

        kwargs: dict[str, Any] = {
            "model": model or self.config.default_model,
            "messages": messages,
            "temperature": sp.temperature,
            "top_p": sp.top_p,
            "presence_penalty": sp.presence_penalty,
            "max_tokens": max_tokens,
            "extra_body": body,
            "stream": stream,
        }
        if tools is not None:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if response_format is not None:
            kwargs["response_format"] = response_format
        if stream:
            kwargs["stream_options"] = {"include_usage": True}
        return kwargs

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        preset: str | SamplingPreset = "thinking_default",
        reasoning_effort: ReasoningEffort | None = None,
        enable_thinking: bool | None = None,
        preserve_thinking: bool | None = None,
        temperature: float | None = None,
        max_tokens: int = 2048,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> Qwen4Response:
        """Execute a synchronous chat completion with full Qwen4 thinking & tool telemetry."""
        sp = self.resolve_preset(
            preset,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
            temperature=temperature,
        )
        req = self._build_request_kwargs(
            messages,
            model=model,
            sp=sp,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            extra_body=extra_body,
            stream=False,
        )

        t0 = time.perf_counter()
        raw = self._openai.chat.completions.create(**req)
        latency = time.perf_counter() - t0

        choice = raw.choices[0]
        msg = choice.message
        raw_reasoning = getattr(msg, "reasoning_content", None) or ""
        if not raw_reasoning and hasattr(msg, "model_extra") and isinstance(msg.model_extra, dict):
            raw_reasoning = msg.model_extra.get("reasoning_content") or ""
        content, reasoning = split_inline_thinking(msg.content or "", raw_reasoning)

        parsed_calls: list[ToolCallRequest] = []
        for tc in msg.tool_calls or []:
            parsed_calls.append(
                ToolCallRequest.from_raw(
                    call_id=tc.id or f"call_{len(parsed_calls)}",
                    name=tc.function.name,
                    arguments_raw=tc.function.arguments or "{}",
                )
            )

        usage = raw.usage
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0)

        # llama.cpp exposes exact prefill/decode tok/s inside `timings` when present
        timings = getattr(raw, "timings", None)
        if timings is None and hasattr(raw, "model_extra") and isinstance(raw.model_extra, dict):
            timings = raw.model_extra.get("timings")
        prompt_tps: float | None = None
        decode_tps: float | None = None
        if isinstance(timings, dict):
            if timings.get("prompt_per_second") is not None:
                prompt_tps = round(float(timings["prompt_per_second"]), 2)
            if timings.get("predicted_per_second") is not None:
                decode_tps = round(float(timings["predicted_per_second"]), 2)
        if decode_tps is None and completion_tokens > 0 and latency > 0:
            decode_tps = round(completion_tokens / latency, 2)

        telemetry = UsageTelemetry(
            model=req["model"],
            preset=sp.name,
            reasoning_effort=sp.reasoning_effort,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            reasoning_chars=len(reasoning),
            content_chars=len(content),
            latency_s=round(latency, 3),
            ttft_s=None,
            prompt_tok_per_s=prompt_tps,
            decode_tok_per_s=decode_tps,
        )
        return Qwen4Response(
            content=content,
            reasoning_content=reasoning,
            tool_calls=parsed_calls,
            finish_reason=choice.finish_reason,
            telemetry=telemetry,
        )

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        preset: str | SamplingPreset = "thinking_default",
        reasoning_effort: ReasoningEffort | None = None,
        enable_thinking: bool | None = None,
        preserve_thinking: bool | None = None,
        temperature: float | None = None,
        max_tokens: int = 2048,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        extra_body: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]:
        """Stream reasoning & content deltas with exact TTFT and final `Qwen4Response`."""
        sp = self.resolve_preset(
            preset,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
            temperature=temperature,
        )
        req = self._build_request_kwargs(
            messages,
            model=model,
            sp=sp,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            response_format=None,
            extra_body=extra_body,
            stream=True,
        )

        t0 = time.perf_counter()
        ttft: float | None = None
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        tc_acc: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        timings: dict[str, Any] | None = None

        stream = self._openai.chat.completions.create(**req)
        for event in stream:
            if getattr(event, "usage", None):
                prompt_tokens = int(event.usage.prompt_tokens or 0)
                completion_tokens = int(event.usage.completion_tokens or 0)
                total_tokens = int(event.usage.total_tokens or (prompt_tokens + completion_tokens))
            if hasattr(event, "model_extra") and isinstance(event.model_extra, dict):
                if event.model_extra.get("timings"):
                    timings = event.model_extra["timings"]
            if not event.choices:
                continue
            ch = event.choices[0]
            if ch.finish_reason:
                finish_reason = ch.finish_reason
            delta = ch.delta
            r_tok = getattr(delta, "reasoning_content", None) or ""
            if not r_tok and hasattr(delta, "model_extra") and isinstance(delta.model_extra, dict):
                r_tok = delta.model_extra.get("reasoning_content") or ""
            c_tok = delta.content or ""

            if delta.tool_calls:
                for dtc in delta.tool_calls:
                    idx = int(dtc.index)
                    slot = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if dtc.id:
                        slot["id"] = dtc.id
                    if dtc.function:
                        if dtc.function.name:
                            slot["name"] += dtc.function.name
                        if dtc.function.arguments:
                            slot["arguments"] += dtc.function.arguments

            if (r_tok or c_tok or delta.tool_calls) and ttft is None:
                ttft = time.perf_counter() - t0
            if r_tok:
                reasoning_parts.append(r_tok)
            if c_tok:
                content_parts.append(c_tok)
            if r_tok or c_tok:
                yield StreamChunk(reasoning_delta=r_tok, content_delta=c_tok, done=False)

        latency = time.perf_counter() - t0
        content, reasoning = split_inline_thinking("".join(content_parts), "".join(reasoning_parts))
        parsed_calls = [
            ToolCallRequest.from_raw(
                call_id=slot["id"] or f"call_{idx}",
                name=slot["name"],
                arguments_raw=slot["arguments"] or "{}",
            )
            for idx, slot in sorted(tc_acc.items())
        ]

        prompt_tps: float | None = None
        decode_tps: float | None = None
        if isinstance(timings, dict):
            if timings.get("prompt_per_second") is not None:
                prompt_tps = round(float(timings["prompt_per_second"]), 2)
            if timings.get("predicted_per_second") is not None:
                decode_tps = round(float(timings["predicted_per_second"]), 2)
        if decode_tps is None and completion_tokens > 0 and latency > 0:
            gen_time = max(latency - (ttft or 0.0), 1e-3)
            decode_tps = round(completion_tokens / gen_time, 2)

        final = Qwen4Response(
            content=content,
            reasoning_content=reasoning,
            tool_calls=parsed_calls,
            finish_reason=finish_reason,
            telemetry=UsageTelemetry(
                model=req["model"],
                preset=sp.name,
                reasoning_effort=sp.reasoning_effort,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                reasoning_chars=len(reasoning),
                content_chars=len(content),
                latency_s=round(latency, 3),
                ttft_s=round(ttft, 3) if ttft is not None else None,
                prompt_tok_per_s=prompt_tps,
                decode_tok_per_s=decode_tps,
            ),
        )
        yield StreamChunk(done=True, final_response=final)

    def structured_output(
        self,
        messages: list[dict[str, Any]],
        schema: type[T],
        *,
        model: str | None = None,
        preset: str | SamplingPreset = "deterministic_coding",
        reasoning_effort: ReasoningEffort | None = None,
        max_tokens: int = 2048,
        max_retries: int = 2,
    ) -> tuple[T, Qwen4Response]:
        """Generate a validated Pydantic object using llama.cpp JSON-schema grammar + retry."""
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "schema": schema.model_json_schema(),
                "strict": True,
            },
        }
        convo = list(messages)
        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            resp = self.chat(
                convo,
                model=model,
                preset=preset,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
                response_format=response_format,
            )
            payload = extract_json_payload(resp.content)
            try:
                parsed = schema.model_validate_json(payload)
                return parsed, resp
            except ValidationError as exc:
                last_err = exc
                if attempt >= max_retries:
                    break
                convo.append(resp.as_assistant_message(preserve_thinking=False))
                convo.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous JSON failed Pydantic validation for {schema.__name__}:\n"
                            f"{exc}\nReturn ONLY valid JSON matching the schema."
                        ),
                    }
                )
        raise RuntimeError(
            f"Failed to produce valid {schema.__name__} after {max_retries + 1} attempts: {last_err}"
        )

    def analyze_image(
        self,
        image: Path | str | bytes,
        prompt: str,
        *,
        mime_type: str | None = None,
        model: str | None = None,
        preset: str | SamplingPreset = "non_thinking",
        reasoning_effort: ReasoningEffort | None = None,
        max_tokens: int = 1024,
    ) -> Qwen4Response:
        """Send an image + prompt to Qwen4's native vision profile (`qwen4-vision`)."""
        data_url = encode_image_data_url(image, mime_type=mime_type)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
        return self.chat(
            messages,
            model=model or self.config.vision_model,
            preset=preset,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
        )
