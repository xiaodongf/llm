"""Offline unit tests for integration/qwen4_client and coding-assistant workspace tools."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from integration.examples.coding_agent_cli import WorkspaceTools
from integration.examples.repo_qa_refactor import pack_repository_context
from integration.qwen4_client import (
    Qwen4Client,
    Qwen4Config,
    Qwen4Response,
    SamplingPreset,
    ToolCallRequest,
    UsageTelemetry,
    encode_image_data_url,
    extract_json_payload,
    load_presets,
    split_inline_thinking,
)


def test_load_presets_and_qwen4_off_invariant():
    presets = load_presets()
    assert {"thinking_default", "thinking_deep", "thinking_fast", "non_thinking", "deterministic_coding"} <= set(presets)

    # Non-thinking MUST disable enable_thinking and preserve_thinking to prevent llama.cpp 500
    nt = presets["non_thinking"]
    assert nt.reasoning_effort == "off"
    assert nt.enable_thinking is False
    assert nt.preserve_thinking is False

    # Even if a caller passes conflicting flags, validator fixes it cleanly
    forced = SamplingPreset(reasoning_effort="off", enable_thinking=True, preserve_thinking=True)
    assert forced.enable_thinking is False
    assert forced.preserve_thinking is False
    eb = forced.to_extra_body()
    assert eb["chat_template_kwargs"]["enable_thinking"] is False
    assert eb["chat_template_kwargs"]["reasoning_effort"] == "off"


def test_client_resolve_preset_overrides():
    cli = Qwen4Client(Qwen4Config())
    sp_off = cli.resolve_preset("thinking_default", reasoning_effort="off")
    assert sp_off.enable_thinking is False
    assert sp_off.reasoning_effort == "off"

    sp_xhigh = cli.resolve_preset("deterministic_coding", reasoning_effort="xhigh", temperature=0.2)
    assert sp_xhigh.enable_thinking is True
    assert sp_xhigh.preserve_thinking is True
    assert sp_xhigh.temperature == 0.2


def test_tool_call_parsing_and_error_capture():
    ok_tc = ToolCallRequest.from_raw("call_1", "read_file", '{"path": "README.md", "start_line": 1}')
    assert ok_tc.parse_error is None
    assert ok_tc.arguments == {"path": "README.md", "start_line": 1}

    bad_tc = ToolCallRequest.from_raw("call_2", "read_file", "{bad json")
    assert bad_tc.parse_error is not None
    assert bad_tc.arguments == {}

    non_obj = ToolCallRequest.from_raw("call_3", "read_file", "[1, 2, 3]")
    assert non_obj.parse_error is not None


def test_preserve_thinking_assistant_message_serialization():
    tel = UsageTelemetry(model="qwen4-daily", preset="deterministic_coding", reasoning_effort="high")
    resp = Qwen4Response(
        content="Done.",
        reasoning_content="Let me check the file first.",
        tool_calls=[ToolCallRequest.from_raw("c1", "list_files", '{"glob_pattern": "*.py"}')],
        telemetry=tel,
    )
    msg_keep = resp.as_assistant_message(preserve_thinking=True)
    assert msg_keep["reasoning_content"] == "Let me check the file first."
    assert len(msg_keep["tool_calls"]) == 1

    msg_drop = resp.as_assistant_message(preserve_thinking=False)
    assert "reasoning_content" not in msg_drop


def test_inline_thinking_and_json_extraction():
    clean, think = split_inline_thinking("<think>step 1\nstep 2</think>\nFinal answer")
    assert think == "step 1\nstep 2"
    assert clean == "Final answer"

    raw = 'Here is the JSON:\n```json\n{"a": 1, "b": "ok"}\n```'
    assert extract_json_payload(raw) == '{"a": 1, "b": "ok"}'


def test_encode_image_data_url():
    img = Image.new("RGB", (16, 16), color=(20, 40, 80))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    uri = encode_image_data_url(buf.getvalue(), mime_type="image/png")
    assert uri.startswith("data:image/png;base64,")
    assert len(uri) > 40


def test_workspace_tools_confinement_and_edit(tmp_path: Path):
    sample = tmp_path / "calc.py"
    sample.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET_TOKEN=do_not_expose\n", encoding="utf-8")

    # Read-only mode blocks write, exec, path traversal, and .env reads/greps
    ro = WorkspaceTools(tmp_path, allow_write=False, allow_exec=False)
    assert "calc.py" in ro.list_files("*.py")
    assert ".env" not in ro.list_files("*")
    assert "do_not_expose" not in ro.grep_search("SECRET_TOKEN")
    assert "calc.py:2:" in ro.grep_search("return a - b")
    assert "1: def add" in ro.read_file("calc.py")
    with pytest.raises(PermissionError):
        ro.resolve_path("../../etc/passwd")
    with pytest.raises(PermissionError):
        ro.read_file(".env")
    ok_w, err_w = ro.execute("edit_file", {"path": "calc.py", "target": "-", "replacement": "+"})
    assert not ok_w and "disabled" in err_w

    # Write mode applies unique targeted edit safely
    rw = WorkspaceTools(tmp_path, allow_write=True, allow_exec=False)
    ok_edit, msg = rw.execute(
        "edit_file",
        {"path": "calc.py", "target": "return a - b", "replacement": "return a + b"},
    )
    assert ok_edit and "Successfully updated" in msg
    assert "return a + b" in sample.read_text(encoding="utf-8")


def test_pack_repository_context(tmp_path: Path):
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n")
    (tmp_path / "b.py").write_text("z = 3\n")
    packed = pack_repository_context(["a.py", "b.py"], workspace_root=tmp_path)
    assert packed.files == ["a.py", "b.py"]
    assert "=== FILE: a.py ===" in packed.context_text
    assert "   1: x = 1" in packed.context_text
