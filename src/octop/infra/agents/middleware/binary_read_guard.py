"""Block ``read_file`` on binary files and unlabeled inbound attachments."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command
from octop_harness.middleware.media_offload import DEFAULT_MEDIA_OFFLOAD_DIR

from octop.infra.gateway.media.backend_files import _abs_path_allowed, file_url_to_abs_path

logger = logging.getLogger(__name__)

_READ_FILE_TOOL = "read_file"
# Known binaries only. ``read_file`` would otherwise paste the raw bytes
# into the model context.
_BLOCKED_EXTENSIONS = frozenset(
    {
        ".pdf",
        ".doc",
        ".docx",
        ".xls",
        ".xlsx",
        ".ppt",
        ".pptx",
        ".zip",
        ".bin",
        ".gif",
        ".webp",
        ".jpg",
        ".jpeg",
        ".png",
    }
)
# ``read_file`` returns an image block for these, never raw bytes, so the
# guard's "bytes pasted into context" rationale does not apply to them.
_IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".heic", ".tif", ".tiff"}
)
_BINARY_MEDIA_TYPES = frozenset(
    {
        "application/pdf",
        "application/zip",
        "application/x-zip-compressed",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/msword",
        "application/vnd.ms-excel",
        "application/vnd.ms-powerpoint",
    }
)
# Inbound attachments outside this set need an explicit text MIME. ``.log``
# and ``.conf`` stay readable even when a browser labels them octet-stream.
_TEXT_EXTENSIONS = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".json",
        ".csv",
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".html",
        ".xml",
        ".yaml",
        ".yml",
        ".sql",
        ".sh",
        ".log",
        ".conf",
    }
)
_UNLABELED_MEDIA_TYPES = frozenset({"", "application/octet-stream"})


def _read_file_path_from_args(params: dict[str, Any]) -> str:
    for key in ("file_path", "path"):
        raw = params.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


def _extension(path: str) -> str:
    cleaned = path.split("?", 1)[0].split("#", 1)[0]
    return Path(cleaned).suffix.lower()


def _is_inbound_attachment(path: str) -> bool:
    normalized = path.replace("\\", "/").lower()
    return normalized.startswith("inbound/") or "/inbound/" in normalized


def _is_offload_cache_path(path: str) -> bool:
    normalized = path.replace("\\", "/").lstrip("/")
    marker = f"/{DEFAULT_MEDIA_OFFLOAD_DIR}/"
    return normalized.startswith(f"{DEFAULT_MEDIA_OFFLOAD_DIR}/") or marker in f"/{normalized}"


def _is_image(path: str, media_type: str) -> bool:
    return media_type.startswith("image/") or _extension(path) in _IMAGE_EXTENSIONS


def _image_read_allowed(path: str, *, workspace_dir: Path) -> bool:
    """Same allowlist the dashboard preview uses: workspace, OS temp, screenshots."""
    raw = path.strip()
    if raw.startswith("file://"):
        raw = file_url_to_abs_path(raw)
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = workspace_dir / candidate
    return _abs_path_allowed(str(candidate), workspace=workspace_dir)


def read_file_block_reason(
    path: str,
    *,
    media_type: str = "",
    workspace_dir: Path | None = None,
) -> str | None:
    """Return a rejection message when *path* must not be read via ``read_file``."""
    if not path:
        return None
    # MediaOffloadMiddleware replaces an inline image with a placeholder that
    # says "use read_file to retrieve bytes"; read_file then returns an image
    # block. Blocking the cache strands the image after the first model call.
    if _is_offload_cache_path(path):
        return None
    normalized_media_type = media_type.split(";", 1)[0].strip().lower()
    if (
        workspace_dir is not None
        and _is_image(path, normalized_media_type)
        and _image_read_allowed(path, workspace_dir=workspace_dir)
    ):
        return None
    if normalized_media_type in _BINARY_MEDIA_TYPES or normalized_media_type.startswith(
        ("image/", "audio/", "video/")
    ):
        return (
            f"read_file blocked for binary attachment `{path}`. "
            "Use execute_shell_command or the matching skill instead."
        )
    ext = _extension(path)
    if ext == ".pdf":
        return (
            f"read_file blocked for binary PDF `{path}`. "
            "Use execute_shell_command with the pdf skill (pdftotext, pdfplumber, etc.) instead."
        )
    if ext in _BLOCKED_EXTENSIONS:
        return (
            f"read_file blocked for binary file `{path}`. "
            "Use execute_shell_command or the matching skill instead."
        )
    if (
        _is_inbound_attachment(path)
        and ext not in _TEXT_EXTENSIONS
        and normalized_media_type in _UNLABELED_MEDIA_TYPES
    ):
        return (
            f"read_file blocked for inbound attachment `{path}`. "
            "Use execute_shell_command or the matching skill instead."
        )
    return None


def _workspace_path(path: str) -> str:
    """Return ``inbound/<name>`` for attachment paths.

    ``inbound/file.pptx`` and ``/.octop/workspaces/<id>/inbound/file.pptx``
    must compare equal. Search and split the same string: checking a
    slash-prefixed copy and then splitting the unprefixed path raises
    ``IndexError`` when the path already starts with ``inbound/``.
    """
    normalized = path.replace("\\", "/").lstrip("/")
    marker = "/inbound/"
    haystack = f"/{normalized}"
    if marker not in haystack:
        return normalized
    return "inbound/" + haystack.rsplit(marker, 1)[1]


def _attachment_media_type(request: ToolCallRequest, path: str) -> str:
    target = _workspace_path(path)
    state = getattr(request, "state", {}) or {}
    messages = state.get("messages") if isinstance(state, dict) else None
    for message in reversed(messages or []):
        if not isinstance(message, HumanMessage):
            continue
        extra = message.additional_kwargs or {}
        attachments = extra.get("octop_inbound_attachments")
        if not isinstance(attachments, list):
            continue
        for attachment in attachments:
            if not isinstance(attachment, dict):
                continue
            raw_path = attachment.get("workspace_path")
            if isinstance(raw_path, str) and _workspace_path(raw_path) == target:
                media_type = attachment.get("media_type")
                return media_type if isinstance(media_type, str) else ""
    return ""


class BinaryReadGuardMiddleware(AgentMiddleware[Any, Any]):
    """Reject read_file on binaries that would paste raw bytes into context.

    Images inside the preview allowlist pass: ``read_file`` returns an image
    block for them, which is how offloaded media is meant to be recovered.
    """

    def __init__(self, *, workspace_dir: Path | None = None) -> None:
        self._workspace_dir = workspace_dir

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        tool_call = request.tool_call
        tool_name = str(tool_call.get("name") or "")
        if tool_name != _READ_FILE_TOOL:
            return await handler(request)

        params = tool_call.get("args") or {}
        if not isinstance(params, dict):
            params = {}
        path = _read_file_path_from_args(params)
        reason = read_file_block_reason(
            path,
            media_type=_attachment_media_type(request, path),
            workspace_dir=self._workspace_dir,
        )
        if reason is None:
            return await handler(request)

        logger.info("BinaryReadGuard blocked read_file on %s", path)
        return ToolMessage(
            content=reason,
            tool_call_id=str(tool_call.get("id") or ""),
            status="error",
        )


__all__ = ["BinaryReadGuardMiddleware", "read_file_block_reason"]
