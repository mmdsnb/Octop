"""`octop acp-bridge` — lightweight ACP-over-stdio bridge to an existing Octop server.

Each bridge process binds to a single Octop expert (`--agent`) and forwards ACP
JSON-RPC sessions and prompts to an already-running Octop instance over HTTP/WS,
without spawning a second in-process ``OctopServer``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import mimetypes
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote
from uuid import uuid4

import acp
import click
import httpx
import websockets
from acp import AGENT_METHODS, Agent, RequestError
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    CloseSessionResponse,
    DeleteSessionRequest,
    DeleteSessionResponse,
    Implementation,
    InitializeResponse,
    ListSessionsResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PermissionOption,
    PromptCapabilities,
    PromptResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionConfigOptionBoolean,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionDeleteCapabilities,
    SessionInfo,
    SessionListCapabilities,
    SetSessionConfigOptionResponse,
    ToolCallUpdate,
    Usage,
)
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed, InvalidStatus

logger = logging.getLogger(__name__)

ACP_AGENT_META_KEY = "octop.agent"
ACP_ERROR_META_KEY = "octop.error"
HEARTBEAT_INTERVAL_SECONDS = 25.0
CANCEL_WAIT_TIMEOUT_SECONDS = 3.0
MODEL_CONFIG_ID = "model"


class _DropMethodNotFoundTraceback(logging.Filter):
    """Silence `Background task failed` tracebacks for -32601 replies.

    The JSON-RPC error already reached the client; the SDK's traceback only
    pollutes stderr for probing clients that ask for unsupported methods.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        return not (isinstance(exc, RequestError) and exc.code == -32601)


def _strip_bearer(raw: str | None) -> str | None:
    if not raw:
        return None
    text = raw.strip()
    if text.lower().startswith("bearer "):
        text = text[7:].strip()
    return text or None


def _read_token_file(path_str: str) -> str:
    path = Path(path_str).expanduser()
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read token file {path}: {exc}") from exc
    for line in content.splitlines():
        token = _strip_bearer(line)
        if token:
            return token
    raise ValueError(f"token file {path} is empty")


def _normalize_base_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if not cleaned.startswith(("http://", "https://")):
        raise ValueError(f"invalid --url {url!r}: must start with http:// or https://")
    return cleaned


def _http_to_ws_url(base_url: str) -> str:
    if base_url.startswith("https://"):
        return "wss://" + base_url[len("https://") :]
    if base_url.startswith("http://"):
        return "ws://" + base_url[len("http://") :]
    raise ValueError(f"unsupported URL scheme: {base_url!r}")


def _epoch_to_iso(raw: Any) -> str | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        ts = float(raw)
    except (TypeError, ValueError):
        return None
    if ts <= 0:
        return None
    # Heuristic: treat values >= 1e12 as milliseconds.
    if ts >= 1e12:
        ts /= 1000.0
    return datetime.fromtimestamp(ts, tz=UTC).isoformat()


def _try_parse_json(raw: str) -> tuple[bool, Any]:
    text = raw.strip()
    if not text:
        return False, None
    try:
        return True, json.loads(text)
    except ValueError:
        return False, None


def _normalize_hitl_request(raw: Any) -> dict[str, Any]:
    """Unwrap LangGraph Interrupt envelopes while preserving outer pending_id."""
    if not isinstance(raw, dict):
        return {}
    outer_pending = raw.get("pending_id")
    current: Any = raw
    for _ in range(3):
        if not isinstance(current, dict):
            break
        if isinstance(current.get("action_requests"), list):
            if outer_pending and not current.get("pending_id"):
                return {**current, "pending_id": outer_pending}
            return current
        nested = current.get("value")
        if isinstance(nested, dict):
            current = nested
            continue
        break
    return raw


def _parse_action_args(raw: Any) -> Any:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        ok, parsed = _try_parse_json(raw)
        if ok:
            return parsed
        return {"raw": raw}
    return raw if raw is not None else {}


def _extract_tool_call_id(messages: list[Any]) -> str | None:
    for item in messages:
        if not isinstance(item, dict):
            continue
        tid = item.get("tool_call_id") or item.get("toolCallId")
        if isinstance(tid, str) and tid.strip():
            return tid.strip()
    return None


def _extract_tool_result_output(messages: list[Any]) -> str:
    for item in messages:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if isinstance(content, list):
            text_parts: list[str] = []
            has_media = False
            for part in content:
                if isinstance(part, dict):
                    ptype = str(part.get("type") or "")
                    if ptype in ("image", "file", "audio", "video"):
                        has_media = True
                    text = part.get("text")
                    if isinstance(text, str) and text:
                        text_parts.append(text)
            if has_media:
                return json.dumps(content, ensure_ascii=False)
            if text_parts:
                return "\n".join(text_parts)
            if content:
                return json.dumps(content, ensure_ascii=False)
            continue
        if isinstance(content, dict):
            return json.dumps(content, ensure_ascii=False)
        if isinstance(content, str) and content:
            return content
        for key in ("output", "artifact", "result"):
            val = item.get(key)
            if isinstance(val, str) and val:
                return val
            if isinstance(val, (dict, list)):
                return json.dumps(val, ensure_ascii=False)
    return ""


def _is_tool_result_error(messages: list[Any]) -> bool:
    return any(isinstance(item, dict) and item.get("status") == "error" for item in messages)


def _guess_image_ext(mime_type: str) -> str:
    ext = mimetypes.guess_extension(mime_type.split(";", 1)[0].strip().lower())
    if ext == ".jpe":
        return ".jpg"
    return ext or ".png"


class OctopHttpError(RuntimeError):
    """HTTP failure returned by Octop API."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message


def _extract_http_error(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            detail = data.get("detail") or data.get("message") or data.get("error")
            if isinstance(detail, str) and detail.strip():
                return detail.strip()
            if isinstance(detail, dict):
                return json.dumps(detail, ensure_ascii=False)
    except ValueError:
        pass
    text = resp.text.strip()
    return text[:300] if text else resp.reason_phrase or "request failed"


class OctopClient:
    """Async HTTP/WS client for a running Octop server with token lifecycle management."""

    def __init__(
        self,
        *,
        base_url: str,
        token: str | None = None,
        token_file: str | None = None,
        username: str | None = None,
        password: str | None = None,
    ) -> None:
        self.base_url = _normalize_base_url(base_url)
        self.ws_base_url = _http_to_ws_url(self.base_url)
        self._token = _strip_bearer(token)
        self._token_file = token_file
        self._username = username
        self._password = password
        self._login_lock = asyncio.Lock()
        self._http = httpx.AsyncClient(
            base_url=self.base_url,
            trust_env=False,
            timeout=httpx.Timeout(30.0, read=None),
        )

    @property
    def can_relogin(self) -> bool:
        return bool(self._username and self._password)

    @property
    def current_token(self) -> str | None:
        return self._token

    async def aclose(self) -> None:
        await self._http.aclose()

    def _absorb_sliding_token(self, headers: httpx.Headers) -> None:
        fresh = _strip_bearer(headers.get("X-Octop-Access-Token"))
        if fresh and fresh != self._token:
            logger.debug("updated access token via sliding renewal header")
            self._token = fresh

    async def ensure_token(self) -> str:
        if self._token:
            return self._token
        if self._token_file:
            self._token = _read_token_file(self._token_file)
            return self._token
        if self.can_relogin:
            return await self.login()
        raise OctopHttpError(401, "no credentials configured")

    async def _login_locked(self) -> str:
        resp = await self._http.post(
            "/api/auth/login",
            json={"username": self._username, "password": self._password},
        )
        if resp.status_code != 200:
            raise OctopHttpError(resp.status_code, _extract_http_error(resp))
        data = resp.json()
        if data.get("mfa_required"):
            raise OctopHttpError(401, "MFA is enabled for this account; use --token instead")
        token = _strip_bearer(data.get("access_token"))
        if not token:
            raise OctopHttpError(502, "login response missing access_token")
        self._token = token
        return token

    async def login(self) -> str:
        if not self.can_relogin:
            raise OctopHttpError(401, "username and password are required to login")
        async with self._login_lock:
            token = await self._login_locked()
            logger.debug("authenticated with Octop via /api/auth/login")
            return token

    async def relogin_if_possible(self, failed_token: str | None = None) -> bool:
        if not self.can_relogin:
            return False
        async with self._login_lock:
            if failed_token and self._token and self._token != failed_token:
                return True
            await self._login_locked()
            logger.debug("re-authenticated with Octop after token rejection")
            return True

    async def request(
        self,
        method: str,
        path: str,
        *,
        retry_auth: bool = True,
        **kwargs: Any,
    ) -> httpx.Response:
        token = await self.ensure_token()
        raw_headers = kwargs.pop("headers", None)
        headers: dict[str, str] = dict(raw_headers) if isinstance(raw_headers, dict) else {}
        headers["Authorization"] = f"Bearer {token}"
        resp = await self._http.request(method, path, headers=headers, **kwargs)
        self._absorb_sliding_token(resp.headers)
        if resp.status_code == 401 and retry_auth and await self.relogin_if_possible(token):
            new_token = await self.ensure_token()
            headers["Authorization"] = f"Bearer {new_token}"
            resp = await self._http.request(method, path, headers=headers, **kwargs)
            self._absorb_sliding_token(resp.headers)
        if resp.status_code >= 400:
            raise OctopHttpError(resp.status_code, _extract_http_error(resp))
        return resp

    async def stream_sse(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any],
        retry_auth: bool = True,
    ) -> AsyncIterator[dict[str, Any]]:
        for attempt in range(2):
            token = await self.ensure_token()
            headers = {
                "Authorization": f"Bearer {token}",
                "Accept": "text/event-stream",
            }
            async with self._http.stream(
                method,
                path,
                headers=headers,
                json=json_body,
                timeout=httpx.Timeout(30.0, read=None),
            ) as resp:
                self._absorb_sliding_token(resp.headers)
                if (
                    resp.status_code == 401
                    and attempt == 0
                    and retry_auth
                    and await self.relogin_if_possible(token)
                ):
                    continue
                if resp.status_code >= 400:
                    await resp.aread()
                    raise OctopHttpError(resp.status_code, _extract_http_error(resp))
                data_lines: list[str] = []
                async for line in resp.aiter_lines():
                    if not line:
                        if data_lines:
                            payload = "\n".join(data_lines)
                            data_lines.clear()
                            parsed = _parse_sse_data(payload)
                            if parsed is not None:
                                yield parsed
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
                if data_lines:
                    parsed = _parse_sse_data("\n".join(data_lines))
                    if parsed is not None:
                        yield parsed
                return

    async def get_agent(self, agent_id: str) -> dict[str, Any] | None:
        try:
            resp = await self.request("GET", f"/api/agents/{quote(agent_id, safe='')}")
            data = resp.json()
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.debug("get_agent(%s) failed: %s", agent_id, exc)
            return None

    async def create_thread(self, agent_id: str, *, rebind: bool) -> dict[str, Any]:
        resp = await self.request(
            "POST",
            f"/api/agents/{quote(agent_id, safe='')}/threads",
            params={"rebind": "true" if rebind else "false"},
        )
        data = resp.json()
        if not isinstance(data, dict) or not data.get("thread_id"):
            raise OctopHttpError(502, "create_thread response missing thread_id")
        return data

    async def list_threads(self, agent_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        resp = await self.request(
            "GET",
            f"/api/agents/{quote(agent_id, safe='')}/threads",
            params={"limit": limit},
        )
        data = resp.json()
        if not isinstance(data, list):
            return []
        return [item for item in data if isinstance(item, dict)]

    async def get_history(
        self, agent_id: str, thread_id: str, *, limit: int = 100
    ) -> dict[str, Any]:
        resp = await self.request(
            "GET",
            f"/api/agents/{quote(agent_id, safe='')}/threads/{quote(thread_id, safe='')}/history",
            params={"limit": limit},
        )
        data = resp.json()
        return data if isinstance(data, dict) else {"messages": []}

    async def delete_thread(self, agent_id: str, thread_id: str) -> None:
        await self.request(
            "DELETE",
            f"/api/agents/{quote(agent_id, safe='')}/threads/{quote(thread_id, safe='')}",
        )

    async def upload_attachment(
        self,
        agent_id: str,
        *,
        data: bytes,
        filename: str,
        mime_type: str,
    ) -> dict[str, Any]:
        resp = await self.request(
            "POST",
            f"/api/agents/{quote(agent_id, safe='')}/upload",
            files={"file": (filename, data, mime_type)},
        )
        payload = resp.json()
        if not isinstance(payload, dict) or not payload.get("workspace_path"):
            raise OctopHttpError(502, "upload response missing workspace_path")
        return payload

    async def cancel_turn(self, agent_id: str, thread_id: str) -> None:
        with contextlib.suppress(Exception):
            await self.request(
                "POST",
                f"/api/agents/{quote(agent_id, safe='')}/threads/{quote(thread_id, safe='')}/cancel",
            )

    def ws_url(self, agent_id: str, token: str) -> str:
        return (
            f"{self.ws_base_url}/api/agents/{quote(agent_id, safe='')}/chat/ws"
            f"?token={quote(token, safe='')}"
        )


def _parse_sse_data(raw: str) -> dict[str, Any] | None:
    ok, parsed = _try_parse_json(raw)
    if ok and isinstance(parsed, dict):
        return parsed
    return None


@dataclass
class _ToolCallState:
    acp_id: str
    raw_id: str = ""
    name: str = ""
    display_name: str = ""
    args_buf: str = ""
    started: bool = False
    last_raw_input: Any = None
    closed: bool = False


class _StreamTranslator:
    """Translate Octop WS / SSE stream frames into ACP SessionUpdate objects."""

    def __init__(self) -> None:
        self.stream_text = ""
        self.active_turn_id: str | None = None
        self.saw_turn_started = False
        self.saw_turn_ended = False
        self.saw_done = False
        self.hitl_paused = False
        self.turn_failed = False
        self.turn_busy = False
        self.pending_hitl: dict[str, Any] | None = None
        self._entries: list[_ToolCallState] = []
        self._call_by_id: dict[str, _ToolCallState] = {}
        self._call_by_index: dict[int, _ToolCallState] = {}
        self._usage_by_call: dict[str, dict[str, int]] = {}
        self._anon_usage_seq = 0

    def reset_for_resume(self) -> None:
        """Prepare state before consuming an HITL resume SSE stream."""
        self.stream_text = ""
        self.saw_done = False
        self.hitl_paused = False
        self.pending_hitl = None

    def feed(self, frame: dict[str, Any]) -> list[Any]:
        ftype = str(frame.get("type") or "")
        if ftype == "turn.started":
            self.saw_turn_started = True
            tid = frame.get("turn_id")
            if isinstance(tid, str) and tid:
                self.active_turn_id = tid
            return []

        if ftype == "steer.admitted":
            self.saw_turn_started = True
            return []

        if ftype == "token":
            return self._handle_token(frame)

        if ftype == "reasoning":
            content = str(frame.get("content") or "")
            if not content:
                return []
            return [acp.update_agent_thought(acp.text_block(content))]

        if ftype == "tool_call_chunk":
            return self._handle_tool_call_chunk(frame)

        if ftype == "tool_result":
            return self._handle_tool_result(frame)

        if ftype == "usage":
            self._handle_usage(frame)
            return []

        if ftype == "attachment":
            return self._handle_attachment(frame)

        if ftype == "error":
            self.stream_text = ""
            message = str(frame.get("message") or "Unknown error")
            return [
                AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=acp.text_block(f"\nError: {message}"),
                    field_meta={ACP_ERROR_META_KEY: True},
                )
            ]

        if ftype == "turn.busy":
            self.stream_text = ""
            self.turn_busy = True
            return [
                AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=acp.text_block("\nError: thread is busy with another user's turn"),
                    field_meta={ACP_ERROR_META_KEY: True},
                )
            ]

        if ftype == "hitl_required":
            req = frame.get("request")
            if isinstance(req, dict):
                self.pending_hitl = _normalize_hitl_request(req)
            return []

        if ftype == "done":
            self.saw_done = True
            if frame.get("hitl_paused") is True:
                self.hitl_paused = True
            return []

        if ftype == "turn.ended":
            self.saw_turn_ended = True
            self.turn_failed = bool(frame.get("failed"))
            if frame.get("hitl_paused") is True:
                self.hitl_paused = True
            return []

        return []

    def _handle_token(self, frame: dict[str, Any]) -> list[Any]:
        content = str(frame.get("content") or "")
        if not content:
            return []
        if len(self.stream_text) >= 4 and content == self.stream_text:
            return []
        if len(self.stream_text) >= 4 and content.startswith(self.stream_text):
            delta = content[len(self.stream_text) :]
            self.stream_text = content
        else:
            delta = content
            self.stream_text += content
        if not delta:
            return []
        return [acp.update_agent_message(acp.text_block(delta))]

    def _resolve_tool_entry(self, raw_id: str, idx: int) -> _ToolCallState:
        if raw_id and raw_id in self._call_by_id:
            entry = self._call_by_id[raw_id]
            if not entry.closed:
                return entry

        by_idx = self._call_by_index.get(idx)
        if (
            by_idx is not None
            and not by_idx.closed
            and (not raw_id or not by_idx.raw_id or by_idx.raw_id == raw_id)
        ):
            if raw_id and not by_idx.raw_id:
                by_idx.raw_id = raw_id
                self._call_by_id[raw_id] = by_idx
            return by_idx

        acp_id = raw_id or f"idx-{idx}-{len(self._entries)}"
        if acp_id in self._call_by_id:
            acp_id = f"{acp_id}-{len(self._entries)}"
        entry = _ToolCallState(acp_id=acp_id, raw_id=raw_id)
        self._entries.append(entry)
        self._call_by_id[acp_id] = entry
        if raw_id:
            self._call_by_id[raw_id] = entry
        self._call_by_index[idx] = entry
        return entry

    def _handle_tool_call_chunk(self, frame: dict[str, Any]) -> list[Any]:
        self.stream_text = ""
        raw_id = str(frame.get("id") or "").strip()
        raw_idx = frame.get("index")
        idx = raw_idx if isinstance(raw_idx, int) else 0
        entry = self._resolve_tool_entry(raw_id, idx)

        prev_title = entry.display_name or entry.name or "tool"
        name = str(frame.get("name") or "").strip()
        display_name = str(frame.get("display_name") or "").strip()
        if name:
            entry.name = name
        if display_name:
            entry.display_name = display_name
        next_title = entry.display_name or entry.name or "tool"

        args_frag = frame.get("args")
        if isinstance(args_frag, dict):
            serialized = json.dumps(args_frag, ensure_ascii=False)
            entry.args_buf = serialized if not entry.args_buf else entry.args_buf + serialized
        elif isinstance(args_frag, str) and args_frag:
            entry.args_buf += args_frag
        elif args_frag is not None and str(args_frag):
            entry.args_buf += str(args_frag)

        ok, parsed = _try_parse_json(entry.args_buf)
        if not entry.started:
            entry.started = True
            if ok:
                entry.last_raw_input = parsed
            return [
                acp.start_tool_call(
                    entry.acp_id,
                    next_title,
                    status="in_progress",
                    raw_input=parsed if ok else None,
                )
            ]

        title_changed = next_title != prev_title and prev_title == "tool"
        input_changed = ok and parsed != entry.last_raw_input
        if not title_changed and not input_changed:
            return []
        if input_changed:
            entry.last_raw_input = parsed
        return [
            acp.update_tool_call(
                entry.acp_id,
                title=next_title if title_changed else None,
                raw_input=parsed if input_changed else None,
            )
        ]

    def _find_open_entry_for_result(self, tool_call_id: str | None) -> _ToolCallState | None:
        if tool_call_id:
            entry = self._call_by_id.get(tool_call_id)
            if entry is not None:
                return entry
            for candidate in reversed(self._entries):
                if candidate.raw_id == tool_call_id and not candidate.closed:
                    return candidate
        for candidate in reversed(self._entries):
            if not candidate.closed:
                return candidate
        return None

    def _handle_tool_result(self, frame: dict[str, Any]) -> list[Any]:
        self.stream_text = ""
        messages = frame.get("messages")
        if not isinstance(messages, list):
            messages = []
        tool_call_id = _extract_tool_call_id(messages)
        entry = self._find_open_entry_for_result(tool_call_id)
        updates: list[Any] = []
        if entry is None:
            fallback_id = tool_call_id or f"tool-{len(self._entries)}"
            fallback_name = "tool"
            for item in messages:
                if isinstance(item, dict) and item.get("name"):
                    fallback_name = str(item["name"])
                    break
            entry = _ToolCallState(
                acp_id=fallback_id,
                raw_id=tool_call_id or "",
                name=fallback_name,
                started=True,
            )
            self._entries.append(entry)
            self._call_by_id[fallback_id] = entry
            updates.append(acp.start_tool_call(entry.acp_id, fallback_name, status="in_progress"))

        raw_input_update: Any = None
        if entry.args_buf.strip() and entry.last_raw_input is None:
            ok, parsed = _try_parse_json(entry.args_buf)
            raw_input_update = parsed if ok else entry.args_buf
            entry.last_raw_input = raw_input_update

        output = _extract_tool_result_output(messages)
        is_err = _is_tool_result_error(messages)
        entry.closed = True
        updates.append(
            acp.update_tool_call(
                entry.acp_id,
                status="failed" if is_err else "completed",
                content=[acp.tool_content(acp.text_block(output or "(no output)"))],
                raw_input=raw_input_update,
                raw_output=output,
            )
        )
        return updates

    def _handle_usage(self, frame: dict[str, Any]) -> None:
        raw_usage = frame.get("usage")
        if not isinstance(raw_usage, dict):
            return
        call_id = frame.get("call_id")
        if isinstance(call_id, str) and call_id.strip():
            key = call_id.strip()
        else:
            key = f"_anon_{self._anon_usage_seq}"
            self._anon_usage_seq += 1

        parsed: dict[str, int] = {}
        for field_name in (
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "thought_tokens",
            "cached_read_tokens",
            "cached_write_tokens",
        ):
            val = raw_usage.get(field_name)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
                parsed[field_name] = int(val)
        if parsed:
            self._usage_by_call[key] = parsed

    def _handle_attachment(self, frame: dict[str, Any]) -> list[Any]:
        filename = str(frame.get("filename") or "").strip()
        url = str(frame.get("preview_url") or frame.get("url") or "").strip()
        kind = str(frame.get("kind") or "file").strip() or "file"
        if not filename and not url:
            return []
        self.stream_text = ""
        if filename and url:
            note = f"\n[{kind}: {filename} ({url})]\n"
        elif filename:
            note = f"\n[{kind}: {filename}]\n"
        else:
            note = f"\n[{kind}: {url}]\n"
        return [acp.update_agent_message(acp.text_block(note))]

    def build_acp_usage(self) -> Usage | None:
        if not self._usage_by_call:
            return None
        inp = sum(u.get("input_tokens", 0) for u in self._usage_by_call.values())
        out = sum(u.get("output_tokens", 0) for u in self._usage_by_call.values())
        tot = sum(u.get("total_tokens", 0) for u in self._usage_by_call.values())
        if tot == 0 and (inp > 0 or out > 0):
            tot = inp + out
        thought = sum(u.get("thought_tokens", 0) for u in self._usage_by_call.values())
        cached_read = sum(u.get("cached_read_tokens", 0) for u in self._usage_by_call.values())
        cached_write = sum(u.get("cached_write_tokens", 0) for u in self._usage_by_call.values())
        return Usage(
            input_tokens=inp,
            output_tokens=out,
            total_tokens=tot,
            thought_tokens=thought or None,
            cached_read_tokens=cached_read or None,
            cached_write_tokens=cached_write or None,
        )


@dataclass
class _ActivePromptState:
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    ws: ClientConnection | None = None


def _install_session_delete_route(conn: Any, agent: Any) -> bool:
    """Expose `session/delete` until the ACP SDK's `build_agent_router` registers it."""
    router = getattr(getattr(conn, "_conn", None), "_handler", None)
    routes = getattr(router, "_requests", None)
    if router is None or not isinstance(routes, dict):
        return False
    if AGENT_METHODS["session_delete"] in routes:
        return True
    try:
        router.route_request(
            AGENT_METHODS["session_delete"],
            DeleteSessionRequest,
            agent,
            "delete_session",
        )
        return True
    except Exception:
        logger.debug("session/delete route not installed", exc_info=True)
        return False


class OctopBridgeACPAgent:
    """ACP Agent implementation backed by a remote/local Octop HTTP + WS instance."""

    def __init__(
        self,
        client: OctopClient,
        *,
        agent_id: str,
        rebind: bool = False,
        hitl_mode: str = "ask",
        replay_history: bool = True,
    ) -> None:
        self._client = client
        self._agent_id = agent_id
        self._rebind = rebind
        self._hitl_mode = hitl_mode
        self._replay_history = replay_history
        self._conn: Any = None
        self._session_delete_supported = False
        self._sessions: dict[str, dict[str, Any]] = {}
        self._active_prompts: dict[str, _ActivePromptState] = {}

    def on_connect(self, conn: Any) -> None:
        self._conn = conn
        self._session_delete_supported = _install_session_delete_route(conn, self)

    def _model_config_options(
        self,
    ) -> list[SessionConfigOptionSelect | SessionConfigOptionBoolean]:
        return [
            SessionConfigOptionSelect(
                id=MODEL_CONFIG_ID,
                name="Model",
                category="model",
                type="select",
                current_value=self._agent_id,
                options=[
                    SessionConfigSelectOption(
                        value=self._agent_id,
                        name=f"octop-{self._agent_id}",
                    )
                ],
            )
        ]

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: Any | None = None,
        client_info: Any | None = None,
        **kwargs: Any,
    ) -> InitializeResponse:
        del client_capabilities, kwargs
        logger.info("ACP initialize: version=%s client=%s", protocol_version, client_info)
        agent_row = await self._client.get_agent(self._agent_id)
        title = None
        if isinstance(agent_row, dict):
            raw_name = agent_row.get("name")
            if isinstance(raw_name, str) and raw_name.strip():
                title = raw_name.strip()
        if not title:
            title = f"Octop ({self._agent_id})"
        return InitializeResponse(
            protocol_version=protocol_version,
            agent_capabilities=AgentCapabilities(
                load_session=True,
                prompt_capabilities=PromptCapabilities(image=True),
                session_capabilities=SessionCapabilities(
                    list=SessionListCapabilities(),
                    close=SessionCloseCapabilities(),
                    delete=SessionDeleteCapabilities() if self._session_delete_supported else None,
                ),
            ),
            agent_info=Implementation(
                name=f"octop-{self._agent_id}",
                title=title,
                version="0.1.0",
            ),
        )

    async def new_session(self, cwd: str, **kwargs: Any) -> NewSessionResponse:
        del kwargs
        try:
            data = await self._client.create_thread(self._agent_id, rebind=self._rebind)
        except OctopHttpError as exc:
            raise self._map_http_error(exc) from exc
        thread_id = str(data["thread_id"])
        self._sessions[thread_id] = {"cwd": cwd, "session_key": data.get("session_key")}
        logger.info("ACP new_session: agent=%s thread=%s cwd=%s", self._agent_id, thread_id, cwd)
        return NewSessionResponse(
            session_id=thread_id,
            config_options=self._model_config_options(),
            field_meta={ACP_AGENT_META_KEY: self._agent_id},
        )

    async def list_sessions(
        self,
        cwd: str | None = None,
        cursor: str | None = None,
        **kwargs: Any,
    ) -> ListSessionsResponse:
        del cursor, kwargs
        try:
            rows = await self._client.list_threads(self._agent_id, limit=50)
        except OctopHttpError as exc:
            raise self._map_http_error(exc) from exc
        default_cwd = cwd if cwd and Path(cwd).is_absolute() else "/"
        sessions: list[SessionInfo] = []
        for row in rows:
            tid = str(row.get("thread_id") or "").strip()
            if not tid:
                continue
            raw_title = row.get("title")
            title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else tid
            updated_at = _epoch_to_iso(row.get("last_active") or row.get("created_at"))
            sessions.append(
                SessionInfo(
                    session_id=tid,
                    cwd=default_cwd,
                    title=title,
                    updated_at=updated_at,
                )
            )
        return ListSessionsResponse(sessions=sessions)

    async def load_session(self, cwd: str, session_id: str, **kwargs: Any) -> LoadSessionResponse:
        del kwargs
        try:
            history = await self._client.get_history(self._agent_id, session_id, limit=100)
        except OctopHttpError as exc:
            raise self._map_http_error(exc, resource=session_id) from exc

        self._sessions[session_id] = {"cwd": cwd}
        logger.info("ACP load_session: agent=%s thread=%s cwd=%s", self._agent_id, session_id, cwd)

        if self._replay_history and self._conn is not None:
            messages = history.get("messages")
            if isinstance(messages, list):
                await self._replay_messages(session_id, messages)

        return LoadSessionResponse(
            config_options=self._model_config_options(),
            field_meta={ACP_AGENT_META_KEY: self._agent_id},
        )

    async def close_session(self, session_id: str, **kwargs: Any) -> CloseSessionResponse:
        del kwargs
        logger.info("ACP close_session: session=%s", session_id)
        if session_id in self._active_prompts:
            await self.cancel(session_id)
        self._sessions.pop(session_id, None)
        return CloseSessionResponse()

    async def delete_session(self, session_id: str, **kwargs: Any) -> DeleteSessionResponse:
        del kwargs
        logger.info("ACP delete_session: session=%s", session_id)
        if session_id in self._active_prompts:
            await self.cancel(session_id)
        self._sessions.pop(session_id, None)
        deadline = asyncio.get_running_loop().time() + CANCEL_WAIT_TIMEOUT_SECONDS
        while True:
            try:
                await self._client.delete_thread(self._agent_id, session_id)
                return DeleteSessionResponse()
            except OctopHttpError as exc:
                # 409 = THREAD_TURN_ACTIVE: give a just-cancelled turn a moment to wind down.
                if exc.status_code != 409 or asyncio.get_running_loop().time() >= deadline:
                    raise self._map_http_error(exc, resource=session_id) from exc
            await asyncio.sleep(0.2)

    async def set_config_option(
        self,
        config_id: str,
        session_id: str,
        value: str | bool,
        **kwargs: Any,
    ) -> SetSessionConfigOptionResponse:
        del kwargs
        if config_id != MODEL_CONFIG_ID or value != self._agent_id:
            raise RequestError.invalid_params({"configId": config_id, "value": value})
        logger.debug(
            "ACP set_config_option: session=%s model=%s (single-expert bridge)",
            session_id,
            value,
        )
        return SetSessionConfigOptionResponse(config_options=self._model_config_options())

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        del kwargs
        logger.info("ACP cancel: session=%s", session_id)
        state = self._active_prompts.get(session_id)
        if state is not None:
            state.cancel_event.set()
            ws = state.ws
            if ws is not None:
                try:
                    await ws.send(json.dumps({"type": "cancel", "thread_id": session_id}))
                    return
                except Exception:
                    logger.debug("WS cancel send failed for %s; falling back to REST", session_id)
        await self._client.cancel_turn(self._agent_id, session_id)

    async def prompt(self, prompt: Any, session_id: str, **kwargs: Any) -> PromptResponse:
        del kwargs
        text, images = await self._prepare_prompt_inputs(prompt)
        if not text and not images:
            return PromptResponse(stop_reason="end_turn")

        state = _ActivePromptState()
        self._active_prompts[session_id] = state
        translator = _StreamTranslator()

        try:
            turn_payload = self._build_user_turn_payload(session_id, text, images)
            await self._run_ws_turn(session_id, turn_payload, state, translator)

            while (
                translator.hitl_paused
                and translator.pending_hitl
                and not state.cancel_event.is_set()
            ):
                approved = await self._prompt_hitl_loop(
                    session_id=session_id,
                    request=translator.pending_hitl,
                    state=state,
                    translator=translator,
                )
                if not approved:
                    break
        except Exception as exc:
            logger.exception("ACP prompt error: session=%s", session_id)
            await self._emit_error_chunk(session_id, str(exc))
        finally:
            self._active_prompts.pop(session_id, None)

        stop_reason: Literal["end_turn", "cancelled"] = (
            "cancelled" if state.cancel_event.is_set() else "end_turn"
        )
        return PromptResponse(stop_reason=stop_reason, usage=translator.build_acp_usage())

    async def _prepare_prompt_inputs(self, prompt: Any) -> tuple[str, list[dict[str, str]]]:
        text_parts: list[str] = []
        uploaded_images: list[dict[str, str]] = []

        for block in prompt or []:
            btype = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
            if btype == "text":
                t = block.get("text", "") if isinstance(block, dict) else getattr(block, "text", "")
                if t:
                    text_parts.append(str(t))
            elif btype == "resource":
                res = (
                    block.get("resource")
                    if isinstance(block, dict)
                    else getattr(block, "resource", None)
                )
                res_text = (
                    res.get("text", "") if isinstance(res, dict) else getattr(res, "text", None)
                )
                if res_text:
                    text_parts.append(str(res_text))
            elif btype == "resource_link":
                uri = block.get("uri", "") if isinstance(block, dict) else getattr(block, "uri", "")
                name = (
                    block.get("name", "") if isinstance(block, dict) else getattr(block, "name", "")
                )
                if uri:
                    label = f"{name} ({uri})" if name else str(uri)
                    text_parts.append(label)
            elif btype == "image":
                raw_data = (
                    block.get("data", "") if isinstance(block, dict) else getattr(block, "data", "")
                )
                mime_type = (
                    block.get("mime_type") or block.get("mimeType")
                    if isinstance(block, dict)
                    else getattr(block, "mime_type", None)
                ) or "image/png"
                if raw_data:
                    raw_bytes = base64.b64decode(str(raw_data))
                    filename = f"acp-{uuid4().hex[:8]}{_guess_image_ext(str(mime_type))}"
                    uploaded = await self._client.upload_attachment(
                        self._agent_id,
                        data=raw_bytes,
                        filename=filename,
                        mime_type=str(mime_type),
                    )
                    uploaded_images.append(
                        {
                            "type": "image",
                            "workspace_path": str(uploaded["workspace_path"]),
                            "media_type": str(uploaded.get("media_type") or mime_type),
                            "filename": str(uploaded.get("filename") or filename),
                        }
                    )

        return "\n".join(text_parts).strip(), uploaded_images

    def _build_user_turn_payload(
        self,
        session_id: str,
        text: str,
        images: list[dict[str, str]],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "user_turn",
            "thread_id": session_id,
        }
        if images:
            blocks: list[dict[str, Any]] = []
            if text:
                blocks.append({"type": "text", "text": text})
            blocks.extend(images)
            payload["messages"] = [{"role": "user", "content": blocks}]
            if text:
                payload["text"] = text
        else:
            payload["text"] = text
        if self._hitl_mode == "allow_all":
            payload["hitl_policy"] = {"mode": "allow_all"}
        return payload

    async def _run_ws_turn(
        self,
        session_id: str,
        turn_payload: dict[str, Any],
        state: _ActivePromptState,
        translator: _StreamTranslator,
    ) -> None:
        for attempt in range(2):
            token = await self._client.ensure_token()
            ws_url = self._client.ws_url(self._agent_id, token)
            try:
                async with websockets.connect(ws_url, proxy=None, max_size=None) as ws:
                    state.ws = ws
                    heartbeat_task = asyncio.create_task(self._ws_heartbeat(ws))
                    try:
                        await ws.send(json.dumps(turn_payload, ensure_ascii=False))
                        await self._consume_ws_frames(ws, session_id, state, translator)
                        return
                    finally:
                        state.ws = None
                        heartbeat_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await heartbeat_task
            except InvalidStatus as exc:
                if (
                    exc.response.status_code == 401
                    and attempt == 0
                    and await self._client.relogin_if_possible(token)
                ):
                    continue
                raise OctopHttpError(exc.response.status_code, str(exc)) from exc
            except ConnectionClosed as exc:
                if (
                    exc.code == 4001
                    and attempt == 0
                    and not translator.saw_turn_started
                    and await self._client.relogin_if_possible(token)
                ):
                    continue
                if state.cancel_event.is_set():
                    return
                raise

    async def _ws_heartbeat(self, ws: ClientConnection) -> None:
        while True:
            await asyncio.sleep(HEARTBEAT_INTERVAL_SECONDS)
            await ws.send(json.dumps({"type": "ping"}))

    async def _consume_ws_frames(
        self,
        ws: ClientConnection,
        session_id: str,
        state: _ActivePromptState,
        translator: _StreamTranslator,
    ) -> None:
        cancel_deadline: float | None = None
        loop = asyncio.get_running_loop()
        while True:
            timeout: float | None = None
            if state.cancel_event.is_set():
                if cancel_deadline is None:
                    cancel_deadline = loop.time() + CANCEL_WAIT_TIMEOUT_SECONDS
                remaining = cancel_deadline - loop.time()
                if remaining <= 0:
                    return
                timeout = remaining
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
            except TimeoutError:
                return
            except ConnectionClosed:
                if state.cancel_event.is_set() or translator.saw_turn_ended or translator.saw_done:
                    return
                raise

            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            try:
                frame = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(frame, dict):
                continue

            for update in translator.feed(frame):
                await self._send_session_update(session_id, update)

            if translator.saw_turn_ended or translator.turn_busy:
                return
            if translator.saw_done and not translator.saw_turn_started:
                return

    async def _prompt_hitl_loop(
        self,
        *,
        session_id: str,
        request: dict[str, Any],
        state: _ActivePromptState,
        translator: _StreamTranslator,
    ) -> bool:
        action_requests = request.get("action_requests")
        if not isinstance(action_requests, list) or not action_requests:
            await self._emit_error_chunk(
                session_id,
                "Pending approval required in Octop Web UI (no action_requests details).",
            )
            return False

        tool_call = self._build_permission_tool_call(action_requests)
        options = [
            PermissionOption(option_id="approve", name="Approve", kind="allow_once"),
            PermissionOption(option_id="reject", name="Reject", kind="reject_once"),
        ]

        decision_type: str | None = None
        if self._conn is not None and hasattr(self._conn, "request_permission"):
            perm_task = asyncio.create_task(
                self._conn.request_permission(
                    session_id=session_id,
                    tool_call=tool_call,
                    options=options,
                )
            )
            cancel_task = asyncio.create_task(state.cancel_event.wait())
            try:
                _done, pending = await asyncio.wait(
                    {perm_task, cancel_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                if state.cancel_event.is_set():
                    await self._client.cancel_turn(self._agent_id, session_id)
                    return False
                resp = perm_task.result()
                outcome = getattr(resp, "outcome", None)
                if getattr(outcome, "outcome", None) == "selected":
                    decision_type = (
                        "approve" if getattr(outcome, "option_id", None) == "approve" else "reject"
                    )
                else:
                    decision_type = "reject"
            except Exception as exc:
                logger.warning("request_permission unavailable or failed: %s", exc)
                await self._emit_error_chunk(
                    session_id,
                    "Tool execution requires approval; please review it in the Octop web console.",
                )
                return False
        else:
            await self._emit_error_chunk(
                session_id,
                "Tool execution requires approval; please review it in the Octop web console.",
            )
            return False

        decisions = (
            [{"type": "approve"} for _ in action_requests]
            if decision_type == "approve"
            else [
                {"type": "reject", "message": "Rejected from ACP client"} for _ in action_requests
            ]
        )
        pending_id = (
            str(request["pending_id"]).strip()
            if isinstance(request.get("pending_id"), str) and request["pending_id"].strip()
            else None
        )
        body: dict[str, Any] = {"thread_id": session_id, "decisions": decisions}
        if pending_id:
            body["pending_id"] = pending_id

        translator.reset_for_resume()
        async for frame in self._client.stream_sse(
            "POST",
            f"/api/agents/{quote(self._agent_id, safe='')}/chat/hitl/resume",
            json_body=body,
        ):
            if state.cancel_event.is_set():
                await self._client.cancel_turn(self._agent_id, session_id)
                return False
            for update in translator.feed(frame):
                await self._send_session_update(session_id, update)
            if translator.saw_done:
                break
        return True

    @staticmethod
    def _build_permission_tool_call(action_requests: list[Any]) -> ToolCallUpdate:
        first = action_requests[0] if isinstance(action_requests[0], dict) else {}
        names = [
            str(item.get("name") or "tool") for item in action_requests if isinstance(item, dict)
        ]
        title = f"Approve {', '.join(names)}" if names else "Approve tool call"
        desc = first.get("description")
        if isinstance(desc, str) and desc.strip() and len(action_requests) == 1:
            title = desc.strip()
        raw_input = (
            _parse_action_args(first.get("args"))
            if len(action_requests) == 1
            else [
                {
                    "name": item.get("name"),
                    "args": _parse_action_args(item.get("args")),
                }
                for item in action_requests
                if isinstance(item, dict)
            ]
        )
        return ToolCallUpdate(
            tool_call_id=f"hitl-{uuid4().hex[:8]}",
            title=title,
            raw_input=raw_input,
        )

    async def _replay_messages(self, session_id: str, messages: list[Any]) -> None:
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "")
            content = msg.get("content")
            blocks = (
                content
                if isinstance(content, list)
                else ([{"type": "text", "text": str(content)}] if content else [])
            )
            if role == "user":
                texts = [
                    str(b.get("text") or "")
                    for b in blocks
                    if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
                ]
                joined = "\n".join(texts).strip()
                if joined:
                    await self._send_session_update(
                        session_id,
                        acp.update_user_message_text(joined),
                    )
            elif role == "assistant":
                for block in blocks:
                    if not isinstance(block, dict):
                        continue
                    btype = str(block.get("type") or "")
                    if btype == "thinking":
                        thought = str(block.get("thinking") or block.get("text") or "")
                        if thought:
                            await self._send_session_update(
                                session_id,
                                acp.update_agent_thought_text(thought),
                            )
                    elif btype == "text":
                        text = str(block.get("text") or "")
                        if text:
                            await self._send_session_update(
                                session_id,
                                acp.update_agent_message_text(text),
                            )
                    elif btype == "tool_use":
                        call_id = str(block.get("id") or uuid4().hex[:8])
                        name = str(block.get("name") or "tool")
                        await self._send_session_update(
                            session_id,
                            acp.start_tool_call(
                                call_id,
                                name,
                                status="completed",
                                raw_input=block.get("input"),
                            ),
                        )
            elif role == "tool":
                for block in blocks:
                    if not isinstance(block, dict) or block.get("type") != "tool_result":
                        continue
                    call_id = str(block.get("id") or "").strip()
                    if not call_id:
                        continue
                    output = str(block.get("output") or "")
                    is_err = bool(block.get("error_code"))
                    await self._send_session_update(
                        session_id,
                        acp.update_tool_call(
                            call_id,
                            status="failed" if is_err else "completed",
                            content=[acp.tool_content(acp.text_block(output or "(no output)"))],
                            raw_output=output,
                        ),
                    )

    async def _send_session_update(self, session_id: str, update: Any) -> None:
        if self._conn is None:
            return
        await self._conn.session_update(session_id=session_id, update=update)

    async def _emit_error_chunk(self, session_id: str, message: str) -> None:
        with contextlib.suppress(Exception):
            await self._send_session_update(
                session_id,
                AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=acp.text_block(f"Error: {message}"),
                    field_meta={ACP_ERROR_META_KEY: True},
                ),
            )

    @staticmethod
    def _map_http_error(exc: OctopHttpError, *, resource: str | None = None) -> RequestError:
        if exc.status_code == 401:
            return RequestError.auth_required({"detail": exc.message})
        if exc.status_code == 404:
            return RequestError.resource_not_found(resource)
        if exc.status_code in (400, 403, 422):
            return RequestError.invalid_params({"status": exc.status_code, "detail": exc.message})
        return RequestError.internal_error({"status": exc.status_code, "detail": exc.message})


def _acp_agent_cls(
    client: OctopClient,
    *,
    agent_id: str,
    rebind: bool,
    hitl_mode: str,
    replay_history: bool,
) -> type[Any]:
    """Build concrete ACP agent class with implementation-first MRO."""

    class _BridgeAgent(OctopBridgeACPAgent, Agent):  # type: ignore[misc]
        def __init__(self) -> None:
            OctopBridgeACPAgent.__init__(
                self,
                client,
                agent_id=agent_id,
                rebind=rebind,
                hitl_mode=hitl_mode,
                replay_history=replay_history,
            )

    return _BridgeAgent


async def _run_acp_bridge(
    *,
    base_url: str,
    agent_id: str,
    token: str | None,
    token_file: str | None,
    username: str | None,
    password: str | None,
    rebind: bool,
    hitl_mode: str,
    replay_history: bool,
    debug: bool,
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )
    drop_filter = _DropMethodNotFoundTraceback()
    root_logger = logging.getLogger()
    root_logger.addFilter(drop_filter)
    for handler in root_logger.handlers:
        handler.addFilter(drop_filter)
    client = OctopClient(
        base_url=base_url,
        token=token,
        token_file=token_file,
        username=username,
        password=password,
    )
    try:
        agent_cls = _acp_agent_cls(
            client,
            agent_id=agent_id,
            rebind=rebind,
            hitl_mode=hitl_mode,
            replay_history=replay_history,
        )
        await acp.run_agent(agent_cls(), use_unstable_protocol=True)
    finally:
        await client.aclose()


def _resolve_credentials(
    *,
    token: str | None,
    token_file: str | None,
    username: str | None,
    password: str | None,
) -> str | None:
    cleaned_token = _strip_bearer(token)
    has_token = bool(cleaned_token)
    has_token_file = False
    if token_file:
        try:
            _read_token_file(token_file)
            has_token_file = True
        except ValueError as exc:
            click.echo(f"error: {exc}", err=True)
            raise SystemExit(2) from exc
    has_login = bool(username and password)
    if not (has_token or has_token_file or has_login):
        click.echo(
            "error: credentials required — provide --token, --token-file, or --username and --password.",
            err=True,
        )
        raise SystemExit(2)
    return cleaned_token


@click.command("acp-bridge")
@click.option(
    "--url",
    default="http://127.0.0.1:8088",
    envvar="OCTOP_URL",
    show_default=True,
    help="Running Octop server URL (http:// or https://).",
)
@click.option(
    "--agent",
    "agent_id",
    default=None,
    help="Target Octop agent ID (defaults to root --agent / OCTOP_AGENT / CLI state).",
)
@click.option(
    "--token",
    default=None,
    envvar="OCTOP_TOKEN",
    help="Octop Bearer JWT.",
)
@click.option(
    "--token-file",
    default=None,
    envvar="OCTOP_TOKEN_FILE",
    help="Path to file containing an Octop Bearer JWT.",
)
@click.option(
    "--username",
    default=None,
    envvar="OCTOP_USERNAME",
    help="Octop username for /api/auth/login.",
)
@click.option(
    "--password",
    default=None,
    envvar="OCTOP_PASSWORD",
    help="Octop password for /api/auth/login.",
)
@click.option(
    "--rebind",
    is_flag=True,
    default=False,
    help="Rebind the dashboard active thread when creating a new ACP session.",
)
@click.option(
    "--hitl-mode",
    type=click.Choice(["ask", "allow_all"]),
    default="ask",
    show_default=True,
    help="Tool approval mode sent on user_turn.",
)
@click.option(
    "--no-replay-history",
    is_flag=True,
    default=False,
    help="Do not replay historical messages during session/load.",
)
@click.option("--debug", is_flag=True, default=False, help="Enable debug logging to stderr.")
def acp_bridge_cmd(
    url: str,
    agent_id: str | None,
    token: str | None,
    token_file: str | None,
    username: str | None,
    password: str | None,
    rebind: bool,
    hitl_mode: str,
    no_replay_history: bool,
    debug: bool,
) -> None:
    """Bridge an existing Octop server expert as an ACP agent over stdio."""
    from octop.cli.support.ctx import require_agent

    aid = require_agent(agent_id).strip()
    if not aid:
        click.echo("error: --agent must not be empty", err=True)
        raise SystemExit(2)

    try:
        normalized_url = _normalize_base_url(url)
    except ValueError as exc:
        click.echo(f"error: {exc}", err=True)
        raise SystemExit(2) from exc

    cleaned_token = _resolve_credentials(
        token=token,
        token_file=token_file,
        username=username,
        password=password,
    )

    try:
        asyncio.run(
            _run_acp_bridge(
                base_url=normalized_url,
                agent_id=aid,
                token=cleaned_token,
                token_file=token_file,
                username=username,
                password=password,
                rebind=rebind,
                hitl_mode=hitl_mode,
                replay_history=not no_replay_history,
                debug=debug,
            )
        )
    except click.ClickException:
        raise
    except KeyboardInterrupt:
        raise SystemExit(0) from None
