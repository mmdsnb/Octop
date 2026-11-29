"""Unit tests for WorkspaceImageMaterializeMiddleware."""

from __future__ import annotations

import base64
import io
import tempfile
from typing import Any
from unittest.mock import MagicMock

import pytest
from deepagents.backends.local_shell import LocalShellBackend
from langchain_core.messages import HumanMessage, ToolMessage
from octop_harness.backends.workspace import BackendWorkspace
from PIL import Image

from octop.api.common.attachments import save_attachment
from octop.infra.agents.middleware.workspace_image import (
    _REHOMED_IMAGE_PREFIX,
    _TOOL_IMAGE_NOTE,
    WorkspaceImageMaterializeMiddleware,
)
from octop.infra.gateway.media.attachment_hints import (
    VISION_SAFE_MAX_SIDE,
    make_image_url_block,
    make_workspace_image_ref,
)

_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


@pytest.mark.asyncio
async def test_awrap_model_call_expands_workspace_image_ref() -> None:
    with tempfile.TemporaryDirectory() as ws_dir:
        workspace = BackendWorkspace(
            LocalShellBackend(root_dir=ws_dir, virtual_mode=False),
            ws_dir,
        )
        stored = await save_attachment(
            workspace,
            owner_id=1,
            filename="shot.png",
            media_type="image/png",
            data=_PNG,
        )
        ref = make_workspace_image_ref(workspace_path=stored.data_path, mime_type="image/png")
        human = HumanMessage(content=[{"type": "text", "text": "see"}, ref])
        captured: dict[str, Any] = {}

        async def handler(request: Any) -> Any:
            captured["messages"] = request.messages
            return MagicMock()

        request = MagicMock()
        request.messages = [human]
        request.override = lambda **kw: MagicMock(messages=kw["messages"])

        mw = WorkspaceImageMaterializeMiddleware(workspace=workspace)
        await mw.awrap_model_call(request, handler)

        expanded = captured["messages"][0].content[1]
        url = expanded["image_url"]["url"]
        assert url.startswith("data:image/png;base64,")
        assert base64.b64decode(url.split(",", 1)[1]) == _PNG
        # Original checkpoint message is unchanged.
        assert human.content[1]["image_url"]["url"].startswith("workspace://")


@pytest.mark.asyncio
async def test_text_only_message_is_not_copied() -> None:
    with tempfile.TemporaryDirectory() as ws_dir:
        workspace = BackendWorkspace(
            LocalShellBackend(root_dir=ws_dir, virtual_mode=False),
            ws_dir,
        )
        human = HumanMessage(content=[{"type": "text", "text": "hello"}])
        captured: dict[str, Any] = {}

        async def handler(request: Any) -> Any:
            captured["messages"] = request.messages
            return MagicMock()

        request = MagicMock()
        request.messages = [human]
        request.override = lambda **kw: MagicMock(messages=kw["messages"])

        mw = WorkspaceImageMaterializeMiddleware(workspace=workspace)
        await mw.awrap_model_call(request, handler)
        assert captured["messages"][0] is human


@pytest.mark.asyncio
async def test_historical_long_data_url_is_fitted_without_mutating_checkpoint() -> None:
    img = Image.new("RGB", (32, VISION_SAFE_MAX_SIDE + 1000), (20, 40, 60))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    raw = buf.getvalue()
    original = make_image_url_block(base64.b64encode(raw).decode(), "image/jpeg")
    human = HumanMessage(content=[{"type": "text", "text": "next"}, original])
    captured: dict[str, Any] = {}

    async def handler(request: Any) -> Any:
        captured["messages"] = request.messages
        return MagicMock()

    request = MagicMock()
    request.messages = [human]
    request.override = lambda **kw: MagicMock(messages=kw["messages"])

    with tempfile.TemporaryDirectory() as ws_dir:
        workspace = BackendWorkspace(
            LocalShellBackend(root_dir=ws_dir, virtual_mode=False),
            ws_dir,
        )
        mw = WorkspaceImageMaterializeMiddleware(workspace=workspace)
        await mw.awrap_model_call(request, handler)

    outgoing = captured["messages"][0].content[1]["image_url"]["url"]
    fitted = base64.b64decode(outgoing.split(",", 1)[1])
    with Image.open(io.BytesIO(fitted)) as out:
        assert max(out.size) <= VISION_SAFE_MAX_SIDE
    stored = human.content[1]["image_url"]["url"]
    assert stored == original["image_url"]["url"]
    assert stored != outgoing


def _tool_image_block() -> dict[str, Any]:
    return {
        "type": "image",
        "base64": base64.b64encode(_PNG).decode(),
        "mime_type": "image/png",
    }


def _model_request(messages: list[Any]) -> MagicMock:
    request = MagicMock()
    request.messages = messages
    request.override = lambda **kw: MagicMock(messages=kw["messages"])
    return request


def _workspace(ws_dir: str) -> BackendWorkspace:
    return BackendWorkspace(LocalShellBackend(root_dir=ws_dir, virtual_mode=False), ws_dir)


@pytest.mark.asyncio
async def test_tool_image_moves_into_trailing_user_message() -> None:
    image = _tool_image_block()
    tool = ToolMessage(
        content=[{"type": "text", "text": "shot.png"}, image],
        tool_call_id="call-1",
    )
    captured: dict[str, Any] = {}

    async def handler(request: Any) -> Any:
        captured["messages"] = request.messages
        return MagicMock()

    with tempfile.TemporaryDirectory() as ws_dir:
        mw = WorkspaceImageMaterializeMiddleware(workspace=_workspace(ws_dir))
        await mw.awrap_model_call(_model_request([tool]), handler)

    out = captured["messages"]
    sent_tool = out[0]
    assert isinstance(sent_tool, ToolMessage)
    assert sent_tool.tool_call_id == "call-1"
    assert sent_tool.content == [
        {"type": "text", "text": "shot.png"},
        {"type": "text", "text": _TOOL_IMAGE_NOTE},
    ]
    user = out[-1]
    assert isinstance(user, HumanMessage)
    assert user.content[0] == {"type": "text", "text": _REHOMED_IMAGE_PREFIX}
    assert user.content[1] == image
    # The checkpoint message keeps its image block, and nothing is appended twice.
    assert tool.content[1] == image
    assert len(tool.content) == 2
    assert len(out) == 2


@pytest.mark.asyncio
async def test_tool_image_only_content_becomes_note_string() -> None:
    tool = ToolMessage(content=[_tool_image_block()], tool_call_id="call-1")
    captured: dict[str, Any] = {}

    async def handler(request: Any) -> Any:
        captured["messages"] = request.messages
        return MagicMock()

    with tempfile.TemporaryDirectory() as ws_dir:
        mw = WorkspaceImageMaterializeMiddleware(workspace=_workspace(ws_dir))
        await mw.awrap_model_call(_model_request([tool]), handler)

    assert captured["messages"][0].content == _TOOL_IMAGE_NOTE
    assert isinstance(captured["messages"][-1], HumanMessage)


@pytest.mark.asyncio
async def test_text_only_tool_message_is_untouched() -> None:
    tool = ToolMessage(content="plain output", tool_call_id="call-1")
    captured: dict[str, Any] = {}

    async def handler(request: Any) -> Any:
        captured["messages"] = request.messages
        return MagicMock()

    with tempfile.TemporaryDirectory() as ws_dir:
        mw = WorkspaceImageMaterializeMiddleware(workspace=_workspace(ws_dir))
        await mw.awrap_model_call(_model_request([tool]), handler)

    assert captured["messages"] == [tool]
    assert captured["messages"][0] is tool


def test_sync_path_also_rehomes_tool_image() -> None:
    image = _tool_image_block()
    tool = ToolMessage(content=[image], tool_call_id="call-1")
    captured: dict[str, Any] = {}

    def handler(request: Any) -> Any:
        captured["messages"] = request.messages
        return MagicMock()

    with tempfile.TemporaryDirectory() as ws_dir:
        mw = WorkspaceImageMaterializeMiddleware(workspace=_workspace(ws_dir))
        mw.wrap_model_call(_model_request([tool]), handler)

    assert isinstance(captured["messages"][-1], HumanMessage)
    assert captured["messages"][-1].content[1] == image
