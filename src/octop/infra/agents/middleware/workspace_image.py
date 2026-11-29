"""Ephemeral vision-image preparation for model calls (plan B).

Checkpoint / history keep path-only ``workspace://`` refs or the original
inline bytes. This middleware expands refs and fits images that exceed the
vision byte or edge caps onto the model request only, so base64 and resized
copies never land in LangGraph state or the dashboard history payload.

It also re-homes image blocks found in tool messages into a trailing user
message: OpenAI chat-completions ``tool`` messages accept text parts only and
silently drop images, which is how ``read_file`` and browser screenshots
become invisible to the model.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import HumanMessage, ToolMessage

from octop.infra.gateway.media.attachment_hints import (
    expand_workspace_image_ref,
    expand_workspace_image_ref_sync,
    fit_inline_image_block,
    is_workspace_image_ref,
)

if TYPE_CHECKING:
    from octop_harness.backends.workspace import BackendWorkspace

_IMAGE_BLOCK_TYPES = frozenset({"image", "image_url", "input_image"})
# OpenAI chat-completions ``tool`` messages carry text parts only; image parts
# sent there are dropped by the provider (probed: a 900px image costs the same
# tokens as none). Anthropic's tool_result accepts images, but re-homing the
# block into a user message works on both protocols.
_TOOL_IMAGE_NOTE = "[image attached in the user message below]"
_REHOMED_IMAGE_PREFIX = "Images returned by the tool calls above:"


def _is_image_block(block: object) -> bool:
    return isinstance(block, dict) and str(block.get("type") or "") in _IMAGE_BLOCK_TYPES


def _same_blocks(prepared: Sequence[Any], original: Sequence[Any]) -> bool:
    """True when preparation returned each block object unchanged."""
    pairs = zip(prepared, original, strict=True)
    return all(new is old for new, old in pairs)


def _is_inline_data_image(block: object) -> bool:
    if not isinstance(block, dict):
        return False
    if str(block.get("type") or "") not in {"image", "image_url", "input_image"}:
        return False
    url_field = block.get("image_url")
    url = url_field.get("url") if isinstance(url_field, dict) else url_field
    return isinstance(url, str) and url.startswith("data:")


class WorkspaceImageMaterializeMiddleware(AgentMiddleware[Any, Any]):
    """Expand ``workspace://`` refs, fit oversized images, re-home tool images.

    Request-only: the checkpoint messages are copied, never mutated.
    """

    def __init__(self, *, workspace: BackendWorkspace) -> None:
        self._workspace = workspace

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        messages = self._expand_messages_sync(request.messages)
        return handler(request.override(messages=messages))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        messages = await self._expand_messages(request.messages)
        return await handler(request.override(messages=messages))

    def _prepare_block_sync(self, block: Any) -> Any:
        if isinstance(block, dict) and is_workspace_image_ref(block):
            return expand_workspace_image_ref_sync(block, workspace=self._workspace)
        if isinstance(block, dict):
            return fit_inline_image_block(block)
        return block

    async def _prepare_block(self, block: Any) -> Any:
        if isinstance(block, dict) and is_workspace_image_ref(block):
            return await expand_workspace_image_ref(block, workspace=self._workspace)
        # Pillow only for an inline data image; text blocks stay on the event loop.
        if _is_inline_data_image(block):
            return await asyncio.to_thread(fit_inline_image_block, block)
        return block

    def _split_tool_images(self, msg: Any, blocks: list[Any]) -> tuple[list[Any], list[Any]]:
        """Split prepared tool blocks into ``(kept, images)``; non-tool keeps all."""
        if not isinstance(msg, ToolMessage):
            return blocks, []
        kept: list[Any] = []
        images: list[Any] = []
        for block in blocks:
            (images if _is_image_block(block) else kept).append(block)
        return kept, images

    def _tool_message_without_images(self, msg: ToolMessage, kept: list[Any]) -> ToolMessage:
        note = {"type": "text", "text": _TOOL_IMAGE_NOTE}
        content: Any = [*kept, note] if kept else _TOOL_IMAGE_NOTE
        return msg.model_copy(update={"content": content})

    def _rehomed_user_message(self, images: list[Any]) -> HumanMessage:
        return HumanMessage(content=[{"type": "text", "text": _REHOMED_IMAGE_PREFIX}, *images])

    def _expand_messages_sync(self, messages: Sequence[Any]) -> list[Any]:
        out: list[Any] = []
        moved: list[Any] = []
        for msg in messages:
            content = getattr(msg, "content", None)
            if not isinstance(content, list):
                out.append(msg)
                continue
            new_blocks = [self._prepare_block_sync(block) for block in content]
            kept, images = self._split_tool_images(msg, new_blocks)
            if images:
                moved.extend(images)
                out.append(self._tool_message_without_images(msg, kept))
                continue
            if _same_blocks(new_blocks, content):
                out.append(msg)
                continue
            out.append(msg.model_copy(update={"content": new_blocks}))
        if moved:
            out.append(self._rehomed_user_message(moved))
        return out

    async def _expand_messages(self, messages: Sequence[Any]) -> list[Any]:
        out: list[Any] = []
        moved: list[Any] = []
        for msg in messages:
            content = getattr(msg, "content", None)
            if not isinstance(content, list):
                out.append(msg)
                continue
            new_blocks = [await self._prepare_block(block) for block in content]
            kept, images = self._split_tool_images(msg, new_blocks)
            if images:
                moved.extend(images)
                out.append(self._tool_message_without_images(msg, kept))
                continue
            if _same_blocks(new_blocks, content):
                out.append(msg)
                continue
            out.append(msg.model_copy(update={"content": new_blocks}))
        if moved:
            out.append(self._rehomed_user_message(moved))
        return out


__all__ = ["WorkspaceImageMaterializeMiddleware"]
