"""Tests for BinaryReadGuardMiddleware."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import HumanMessage
from langgraph.prebuilt.tool_node import ToolCallRequest

from octop.infra.agents.middleware.binary_read_guard import (
    BinaryReadGuardMiddleware,
    _workspace_path,
    read_file_block_reason,
)


def test_blocks_inbound_pdf() -> None:
    reason = read_file_block_reason("inbound/01KWB9MG2Z570P7QB367KDJ75R.pdf")
    assert reason is not None
    assert "pdf" in reason.lower()
    assert "execute_shell_command" in reason


def test_allows_inbound_txt() -> None:
    assert read_file_block_reason("inbound/01JTEST.txt") is None


def test_allows_inbound_log() -> None:
    assert read_file_block_reason("inbound/1793071556_octop.log") is None


def test_allows_unlisted_text_suffix() -> None:
    assert read_file_block_reason("inbound/1793071556_app.conf") is None


def test_allows_text_suffix_labeled_octet_stream() -> None:
    assert (
        read_file_block_reason(
            "inbound/1793071556_app.conf",
            media_type="application/octet-stream",
        )
        is None
    )


def test_blocks_unlabeled_unknown_inbound_suffix() -> None:
    reason = read_file_block_reason(
        "inbound/payload.unknown",
        media_type="application/octet-stream",
    )
    assert reason is not None
    assert "inbound attachment" in reason


def test_blocks_inbound_without_suffix() -> None:
    assert read_file_block_reason("inbound/payload") is not None


def test_allows_unknown_inbound_suffix_with_text_media() -> None:
    assert read_file_block_reason("inbound/notes.go", media_type="text/x-go") is None


def test_allows_workspace_file_with_unknown_suffix() -> None:
    assert (
        read_file_block_reason(
            "src/payload.unknown",
            media_type="application/octet-stream",
        )
        is None
    )


def test_blocks_inbound_image() -> None:
    reason = read_file_block_reason("inbound/1793071556_shot.png")
    assert reason is not None
    assert "binary file" in reason


def test_blocks_binary_mime_with_an_unknown_extension() -> None:
    reason = read_file_block_reason(
        "inbound/1793071556_upload.dat",
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    assert reason is not None
    assert "binary attachment" in reason


def test_blocks_pdf_anywhere() -> None:
    assert read_file_block_reason("docs/report.pdf") is not None


def test_workspace_path_accepts_inbound_prefix() -> None:
    assert _workspace_path("inbound/1793159656_iron-man.pptx") == "inbound/1793159656_iron-man.pptx"


def test_allows_media_offload_cache_image() -> None:
    assert read_file_block_reason(".media-cache/6b240af5edc1.png", media_type="image/png") is None


def test_allows_absolute_media_offload_cache_image() -> None:
    assert (
        read_file_block_reason("/data/.octop/agents/Q66Y28/.media-cache/6b240af5edc1.png") is None
    )


def test_still_blocks_screenshot_outside_offload_cache() -> None:
    reason = read_file_block_reason("/data/.octop-browser/screenshots/octop-1795889723629.png")
    assert reason is not None
    assert "binary file" in reason


@pytest.mark.asyncio
async def test_offload_cache_read_reaches_read_file() -> None:
    request = ToolCallRequest(
        tool_call={
            "name": "read_file",
            "args": {"file_path": ".media-cache/6b240af5edc1.png"},
            "id": "call-1",
        },
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )
    handler = AsyncMock(return_value="ok")

    result = await BinaryReadGuardMiddleware().awrap_tool_call(request, handler)

    assert result == "ok"
    handler.assert_awaited_once()


def test_workspace_path_strips_virtual_prefix() -> None:
    assert (
        _workspace_path("/.octop/workspaces/C10WX7/inbound/1793159656_iron-man.pptx")
        == "inbound/1793159656_iron-man.pptx"
    )


@pytest.mark.asyncio
async def test_inbound_pptx_is_blocked_without_reading() -> None:
    request = ToolCallRequest(
        tool_call={
            "name": "read_file",
            "args": {"file_path": "inbound/1793159656_iron-man.pptx"},
            "id": "call-1",
        },
        tool=None,
        state={
            "messages": [
                HumanMessage(
                    content="看看",
                    additional_kwargs={
                        "octop_inbound_attachments": [
                            {
                                "workspace_path": "/.octop/workspaces/C10WX7/inbound/1793159656_iron-man.pptx",
                                "media_type": (
                                    "application/vnd.openxmlformats-officedocument"
                                    ".presentationml.presentation"
                                ),
                            }
                        ]
                    },
                )
            ]
        },
        runtime=None,  # type: ignore[arg-type]
    )
    handler = AsyncMock()

    result = await BinaryReadGuardMiddleware().awrap_tool_call(request, handler)

    handler.assert_not_awaited()
    assert getattr(result, "status", None) == "error"
    assert "binary" in str(getattr(result, "content", "")).lower()


@pytest.mark.asyncio
async def test_inbound_text_still_reaches_read_file() -> None:
    request = ToolCallRequest(
        tool_call={"name": "read_file", "args": {"file_path": "inbound/notes.txt"}, "id": "call-1"},
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )
    handler = AsyncMock(return_value="ok")

    result = await BinaryReadGuardMiddleware().awrap_tool_call(request, handler)

    assert result == "ok"
    assert handler.await_args.args[0] is request


def test_allows_image_inside_workspace(tmp_path: Path) -> None:
    shot = tmp_path / "shot.png"
    shot.write_bytes(b"IMG")
    assert read_file_block_reason(str(shot), workspace_dir=tmp_path) is None
    assert read_file_block_reason("shot.png", workspace_dir=tmp_path) is None


def test_allows_image_in_os_temp(tmp_path: Path) -> None:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
        handle.write(b"IMG")
        name = handle.name
    try:
        assert read_file_block_reason(name, workspace_dir=tmp_path) is None
    finally:
        Path(name).unlink(missing_ok=True)


def test_allows_browser_screenshot_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from octop_browser.settings import settings as browser_settings

    shots = tmp_path / "shots"
    shots.mkdir()
    png = shots / "octop-1.png"
    png.write_bytes(b"IMG")
    monkeypatch.setattr(browser_settings, "screenshots_dir", shots)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    assert read_file_block_reason(str(png), workspace_dir=workspace) is None


def test_blocks_image_outside_allowlist(tmp_path: Path) -> None:
    reason = read_file_block_reason("/home/freedom/not-allowed.png", workspace_dir=tmp_path)
    assert reason is not None
    assert "binary file" in reason


def test_blocks_pdf_inside_workspace(tmp_path: Path) -> None:
    doc = tmp_path / "report.pdf"
    doc.write_bytes(b"%PDF")
    assert read_file_block_reason(str(doc), workspace_dir=tmp_path) is not None


def test_image_still_blocked_without_workspace(tmp_path: Path) -> None:
    shot = tmp_path / "shot.png"
    shot.write_bytes(b"IMG")
    assert read_file_block_reason(str(shot)) is not None


@pytest.mark.asyncio
async def test_workspace_image_reaches_read_file(tmp_path: Path) -> None:
    shot = tmp_path / "shot.png"
    shot.write_bytes(b"IMG")
    request = ToolCallRequest(
        tool_call={"name": "read_file", "args": {"file_path": str(shot)}, "id": "call-1"},
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )
    handler = AsyncMock(return_value="ok")

    result = await BinaryReadGuardMiddleware(workspace_dir=tmp_path).awrap_tool_call(
        request, handler
    )

    assert result == "ok"
    handler.assert_awaited_once()
