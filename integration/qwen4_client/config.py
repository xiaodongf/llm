"""Configuration and official Qwen4 sampling presets for the local llama-swap client."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

ReasoningEffort = Literal["off", "low", "high", "xhigh"]

DEFAULT_PRESETS: dict[str, dict[str, Any]] = {
    "thinking_default": {
        "description": "Official Qwen4 thinking mode (reasoning_effort=high)",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "reasoning_effort": "high",
        "enable_thinking": True,
        "preserve_thinking": True,
    },
    "thinking_deep": {
        "description": "Maximum reasoning depth for hard refactoring / debugging (xhigh)",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "reasoning_effort": "xhigh",
        "enable_thinking": True,
        "preserve_thinking": True,
    },
    "thinking_fast": {
        "description": "Low-effort thinking for quick coding iterations",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "reasoning_effort": "low",
        "enable_thinking": True,
        "preserve_thinking": True,
    },
    "non_thinking": {
        "description": "Official Qwen4 non-thinking mode (fast direct answers)",
        "temperature": 0.7,
        "top_p": 0.80,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "reasoning_effort": "off",
        "enable_thinking": False,
        "preserve_thinking": False,
    },
    "deterministic_coding": {
        "description": "Low-variance preset for reproducible tool calls and strict JSON",
        "temperature": 0.1,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "reasoning_effort": "high",
        "enable_thinking": True,
        "preserve_thinking": True,
    },
}


class SamplingPreset(BaseModel):
    """Normalized Qwen4 sampling and thinking-control configuration."""

    name: str = "thinking_default"
    description: str = ""
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    reasoning_effort: ReasoningEffort = "high"
    enable_thinking: bool = True
    preserve_thinking: bool = True

    @model_validator(mode="after")
    def _enforce_qwen4_template_invariants(self) -> SamplingPreset:
        """Enforce Qwen4 Jinja template compatibility in llama.cpp.

        In llama.cpp b13559+, Qwen4's chat template rejects `reasoning_effort="off"`
        when `enable_thinking=True` (HTTP 500). Always align both flags cleanly.
        """
        if self.reasoning_effort == "off" or not self.enable_thinking:
            self.reasoning_effort = "off"
            self.enable_thinking = False
            self.preserve_thinking = False
        else:
            self.enable_thinking = True
        return self

    def to_extra_body(self) -> dict[str, Any]:
        """Return llama.cpp OpenAI-compatible `extra_body` payload."""
        return {
            "top_k": self.top_k,
            "min_p": self.min_p,
            "repeat_penalty": self.repetition_penalty,
            "chat_template_kwargs": {
                "enable_thinking": self.enable_thinking,
                "reasoning_effort": self.reasoning_effort,
                "preserve_thinking": self.preserve_thinking,
            },
        }


class Qwen4Config(BaseModel):
    """Connection & default model profile settings for local llama-swap."""

    base_url: str = Field(
        default_factory=lambda: os.environ.get("QWEN4_BASE_URL", "http://127.0.0.1:8080/v1")
    )
    api_key: str = Field(
        default_factory=lambda: os.environ.get("QWEN4_API_KEY", "local-qwen4")
    )
    default_model: str = Field(
        default_factory=lambda: os.environ.get("QWEN4_MODEL", "qwen4-daily")
    )
    vision_model: str = Field(
        default_factory=lambda: os.environ.get("QWEN4_VISION_MODEL", "qwen4-vision")
    )
    max_model: str = Field(
        default_factory=lambda: os.environ.get("QWEN4_MAX_MODEL", "qwen4-max")
    )
    timeout_s: float = 300.0
    sampling_yaml_path: Path | None = None


def _default_sampling_yaml() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "configs" / "sampling.yaml"


def load_presets(yaml_path: Path | str | None = None) -> dict[str, SamplingPreset]:
    """Load Qwen4 presets from `configs/sampling.yaml` with built-in fallbacks."""
    presets: dict[str, SamplingPreset] = {
        name: SamplingPreset(name=name, **cfg) for name, cfg in DEFAULT_PRESETS.items()
    }
    path = Path(yaml_path) if yaml_path is not None else _default_sampling_yaml()
    if path.exists():
        raw = yaml.safe_load(path.read_text()) or {}
        for name, cfg in raw.items():
            if not isinstance(cfg, dict):
                continue
            ctk = cfg.get("chat_template_kwargs") or {}
            effort = ctk.get("reasoning_effort", "high")
            enable = ctk.get("enable_thinking", effort != "off")
            preserve = ctk.get("preserve_thinking", enable)
            presets[name] = SamplingPreset(
                name=name,
                description=cfg.get("description", ""),
                temperature=float(cfg.get("temperature", 1.0)),
                top_p=float(cfg.get("top_p", 0.95)),
                top_k=int(cfg.get("top_k", 20)),
                min_p=float(cfg.get("min_p", 0.0)),
                presence_penalty=float(cfg.get("presence_penalty", 0.0)),
                repetition_penalty=float(cfg.get("repetition_penalty", 1.0)),
                reasoning_effort=effort,
                enable_thinking=bool(enable),
                preserve_thinking=bool(preserve),
            )
    return presets
