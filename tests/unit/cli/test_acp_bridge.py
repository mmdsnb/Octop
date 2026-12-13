"""Unit and stdio E2E tests for `octop acp-bridge`."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import socket
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import acp
import pytest
import pytest_asyncio
import uvicorn
from acp import Client
from acp.schema import AllowedOutcome, RequestPermissionResponse
from click.testing import CliRunner
from fastapi import FastAPI, Header, HTTPException, Query, Request, WebSocket
from fastapi.responses import JSONResponse, Response, StreamingResponse

from octop.cli.commands import acp_bridge as bridge
from octop.cli.main import cli

# ---------------------------------------------------------------------------
# Unit tests: CLI registry, help & validation
# ---------------------------------------------------------------------------


def test_acp_bridge_help_loads() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["acp-bridge", "--help"])
    assert result.exit_code == 0, result.output
    assert "--url" in result.output
    assert "--token-file" in result.output
    assert "--hitl-mode" in result.output


def test_acp_bridge_missing_agent_and_credentials_exit_2_clean_stdout(tmp_path: Path) -> None:
    env = {**os.environ, "OCTOP_HOME": str(tmp_path)}
    env.pop("OCTOP_AGENT", None)
    env.pop("OCTOP_TOKEN", None)
    env.pop("OCTOP_TOKEN_FILE", None)
    env.pop("OCTOP_USERNAME", None)
    env.pop("OCTOP_PASSWORD", None)

    missing_agent = subprocess.run(
        [sys.executable, "-c", "from octop.cli.main import cli; cli()", "acp-bridge"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_agent.returncode == 2
    assert missing_agent.stdout == ""
    assert "--agent" in missing_agent.stderr

    missing_creds = subprocess.run(
        [
            sys.executable,
            "-c",
            "from octop.cli.main import cli; cli()",
            "acp-bridge",
            "--agent",
            "ERJHCH",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_creds.returncode == 2
    assert missing_creds.stdout == ""
    assert "credentials required" in missing_creds.stderr


def test_resolve_credentials_strip_bearer_and_token_file(tmp_path: Path) -> None:
    assert (
        bridge._resolve_credentials(
            token="Bearer abc.def.ghi",
            token_file=None,
            username=None,
            password=None,
        )
        == "abc.def.ghi"
    )

    token_file = tmp_path / "tok.txt"
    token_file.write_text("\nBearer file-jwt-123\n", encoding="utf-8")
    assert (
        bridge._resolve_credentials(
            token=None,
            token_file=str(token_file),
            username=None,
            password=None,
        )
        is None
    )
    assert bridge._read_token_file(str(token_file)) == "file-jwt-123"


def test_method_not_found_traceback_filter() -> None:
    flt = bridge._DropMethodNotFoundTraceback()

    def _record(exc: BaseException) -> logging.LogRecord:
        return logging.LogRecord(
            "acp.connection",
            logging.ERROR,
            __file__,
            1,
            "Background task failed",
            (),
            (type(exc), exc, exc.__traceback__),
        )

    missing = bridge.RequestError.method_not_found("session/delete")
    assert flt.filter(_record(missing)) is False
    internal = bridge.RequestError.internal_error({"detail": "boom"})
    assert flt.filter(_record(internal)) is True


# ---------------------------------------------------------------------------
# Unit tests: _StreamTranslator
# ---------------------------------------------------------------------------


def test_translator_token_dedup_and_short_repeat() -> None:
    tr = bridge._StreamTranslator()

    u1 = tr.feed({"type": "token", "content": "哈"})
    u2 = tr.feed({"type": "token", "content": "哈"})
    assert [u.content.text for u in u1] == ["哈"]
    assert [u.content.text for u in u2] == ["哈"]

    u3 = tr.feed({"type": "token", "content": "，世界"})
    assert [u.content.text for u in u3] == ["，世界"]
    assert tr.stream_text == "哈哈，世界"

    assert tr.feed({"type": "token", "content": "哈哈，世界"}) == []

    u4 = tr.feed({"type": "token", "content": "哈哈，世界！"})
    assert [u.content.text for u in u4] == ["！"]
    assert tr.stream_text == "哈哈，世界！"


def test_translator_reasoning_and_split_tool_calls_with_fallback() -> None:
    tr = bridge._StreamTranslator()

    thought = tr.feed({"type": "reasoning", "content": "thinking step"})
    assert len(thought) == 1
    assert thought[0].session_update == "agent_thought_chunk"
    assert thought[0].content.text == "thinking step"

    s1 = tr.feed(
        {
            "type": "tool_call_chunk",
            "id": "call_1",
            "name": "shell",
            "args": '{"cmd": ',
            "index": 0,
        }
    )
    assert len(s1) == 1
    assert s1[0].session_update == "tool_call"
    assert s1[0].tool_call_id == "call_1"
    assert s1[0].title == "shell"
    assert s1[0].status == "in_progress"
    assert s1[0].raw_input is None

    s2 = tr.feed(
        {
            "type": "tool_call_chunk",
            "id": "call_1",
            "name": "",
            "args": '"ls -la"}',
            "index": 0,
        }
    )
    assert len(s2) == 1
    assert s2[0].session_update == "tool_call_update"
    assert s2[0].tool_call_id == "call_1"
    assert s2[0].raw_input == {"cmd": "ls -la"}

    r1 = tr.feed(
        {
            "type": "tool_result",
            "messages": [{"tool_call_id": "call_1", "content": "file1.txt"}],
        }
    )
    assert len(r1) == 1
    assert r1[0].status == "completed"
    assert r1[0].raw_output == "file1.txt"

    s3 = tr.feed(
        {
            "type": "tool_call_chunk",
            "id": "",
            "name": "read_file",
            "args": "{bad_json",
            "index": 0,
        }
    )
    assert len(s3) == 1
    assert s3[0].status == "in_progress"

    r2 = tr.feed(
        {
            "type": "tool_result",
            "messages": [{"status": "error", "content": [{"type": "text", "text": "not found"}]}],
        }
    )
    assert len(r2) == 1
    assert r2[0].status == "failed"
    assert r2[0].raw_input == "{bad_json"
    assert r2[0].raw_output == "not found"


def test_translator_usage_dedup_and_sum() -> None:
    tr = bridge._StreamTranslator()
    tr.feed(
        {
            "type": "usage",
            "call_id": "c1",
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        }
    )
    tr.feed(
        {
            "type": "usage",
            "call_id": "c1",
            "usage": {"input_tokens": 10, "output_tokens": 8, "total_tokens": 18},
        }
    )
    tr.feed(
        {
            "type": "usage",
            "call_id": "c2",
            "usage": {"input_tokens": 20, "output_tokens": 4, "total_tokens": 24},
        }
    )
    usage = tr.build_acp_usage()
    assert usage is not None
    assert usage.input_tokens == 30
    assert usage.output_tokens == 12
    assert usage.total_tokens == 42


# ---------------------------------------------------------------------------
# Mock Octop HTTP/WS/SSE Server for auth + stdio E2E tests
# ---------------------------------------------------------------------------


class _FakeOctopServerState:
    def __init__(self) -> None:
        self.valid_tokens: set[str] = {"valid-jwt-1"}
        self.login_calls = 0
        self.thread_seq = 0
        self.created_threads: list[dict[str, Any]] = []
        self.received_turns: list[dict[str, Any]] = []
        self.ws_cancellations: list[str] = []
        self.rest_cancellations: list[str] = []
        self.uploaded_files: list[dict[str, Any]] = []
        self.hitl_resumes: list[dict[str, Any]] = []
        self.deleted_threads: list[str] = []
        self.renew_header_token: str | None = None
        self.threads: dict[str, dict[str, Any]] = {
            "thr_existing": {
                "thread_id": "thr_existing",
                "title": "Previous Session",
                "last_active": 1796800000,
                "created_at": 1796790000,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "hello before"}]},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "old thought"},
                            {"type": "text", "text": "old reply"},
                            {
                                "type": "tool_use",
                                "id": "hist_tc_1",
                                "name": "shell",
                                "input": {"cmd": "pwd"},
                            },
                        ],
                    },
                    {
                        "role": "tool",
                        "content": [
                            {
                                "type": "tool_result",
                                "id": "hist_tc_1",
                                "name": "shell",
                                "output": "/workspace",
                            }
                        ],
                    },
                ],
            }
        }


def _build_fake_octop_app(state: _FakeOctopServerState) -> FastAPI:
    app = FastAPI()

    def _require_bearer(authorization: str | None) -> str:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="missing bearer")
        token = authorization[7:].strip()
        if token not in state.valid_tokens:
            raise HTTPException(status_code=401, detail="token rejected")
        return token

    def _maybe_add_renew(resp: JSONResponse) -> JSONResponse:
        if state.renew_header_token:
            resp.headers["X-Octop-Access-Token"] = state.renew_header_token
        return resp

    @app.post("/api/auth/login")
    async def login(body: dict[str, Any]) -> dict[str, Any]:
        state.login_calls += 1
        if body.get("username") != "admin" or body.get("password") != "secret":
            raise HTTPException(status_code=401, detail="invalid credentials")
        tok = f"login-jwt-{state.login_calls}"
        state.valid_tokens.add(tok)
        return {"access_token": tok, "token_type": "Bearer", "expires_in": 3600}

    @app.get("/api/agents/{agent_id}")
    async def get_agent(
        agent_id: str, authorization: str | None = Header(default=None)
    ) -> JSONResponse:
        _require_bearer(authorization)
        return _maybe_add_renew(JSONResponse({"agent_id": agent_id, "name": f"Expert {agent_id}"}))

    @app.post("/api/agents/{agent_id}/threads", status_code=201)
    async def create_thread(
        agent_id: str,
        rebind: bool = Query(default=True),
        authorization: str | None = Header(default=None),
    ) -> JSONResponse:
        _require_bearer(authorization)
        state.thread_seq += 1
        tid = f"thr_{state.thread_seq}"
        state.created_threads.append({"agent_id": agent_id, "thread_id": tid, "rebind": rebind})
        state.threads[tid] = {
            "thread_id": tid,
            "title": "New Chat",
            "last_active": 1796800100 + state.thread_seq,
            "created_at": 1796800100 + state.thread_seq,
            "messages": [],
        }
        return _maybe_add_renew(
            JSONResponse({"thread_id": tid, "session_key": f"{agent_id}:dashboard:1:dm"})
        )

    @app.get("/api/agents/{agent_id}/threads")
    async def list_threads(
        agent_id: str, authorization: str | None = Header(default=None)
    ) -> JSONResponse:
        del agent_id
        _require_bearer(authorization)
        rows = [
            {
                "thread_id": t["thread_id"],
                "title": t["title"],
                "last_active": t["last_active"],
                "created_at": t["created_at"],
            }
            for t in state.threads.values()
        ]
        return _maybe_add_renew(JSONResponse(rows))

    @app.get("/api/agents/{agent_id}/threads/{thread_id}/history")
    async def get_history(
        agent_id: str, thread_id: str, authorization: str | None = Header(default=None)
    ) -> JSONResponse:
        del agent_id
        _require_bearer(authorization)
        row = state.threads.get(thread_id)
        if row is None:
            raise HTTPException(status_code=404, detail="thread not found")
        return _maybe_add_renew(JSONResponse({"thread_id": thread_id, "messages": row["messages"]}))

    @app.delete("/api/agents/{agent_id}/threads/{thread_id}", status_code=204)
    async def delete_thread(
        agent_id: str, thread_id: str, authorization: str | None = Header(default=None)
    ) -> Response:
        del agent_id
        _require_bearer(authorization)
        if thread_id not in state.threads:
            raise HTTPException(status_code=404, detail="thread not found")
        state.threads.pop(thread_id)
        state.deleted_threads.append(thread_id)
        return Response(status_code=204)

    @app.post("/api/agents/{agent_id}/upload")
    async def upload_file(agent_id: str, request: Request) -> JSONResponse:
        _require_bearer(request.headers.get("authorization"))
        form = await request.form()
        uploaded = form["file"]
        raw = await uploaded.read()  # type: ignore[union-attr]
        filename = getattr(uploaded, "filename", None) or "upload.bin"
        content_type = getattr(uploaded, "content_type", None) or "image/png"
        wp = f"inbound/{filename}"
        state.uploaded_files.append(
            {
                "agent_id": agent_id,
                "filename": filename,
                "content_type": content_type,
                "size": len(raw),
                "workspace_path": wp,
            }
        )
        return _maybe_add_renew(
            JSONResponse(
                {
                    "path": wp,
                    "workspace_path": wp,
                    "filename": filename,
                    "media_type": content_type,
                }
            )
        )

    @app.post("/api/agents/{agent_id}/threads/{thread_id}/cancel")
    async def cancel_rest(
        agent_id: str, thread_id: str, authorization: str | None = Header(default=None)
    ) -> dict[str, Any]:
        del agent_id
        _require_bearer(authorization)
        state.rest_cancellations.append(thread_id)
        return {"ok": True}

    @app.post("/api/agents/{agent_id}/chat/hitl/resume")
    async def hitl_resume(
        agent_id: str, request: Request, authorization: str | None = Header(default=None)
    ) -> StreamingResponse:
        del agent_id
        _require_bearer(authorization)
        body = await request.json()
        state.hitl_resumes.append(body)

        async def sse_gen() -> AsyncIterator[str]:
            decision = (body.get("decisions") or [{}])[0].get("type")
            yield (
                "event: chunk\ndata: "
                + json.dumps(
                    {
                        "type": "tool_result",
                        "messages": [
                            {"tool_call_id": "hitl_call_1", "content": f"decision={decision}"}
                        ],
                    }
                )
                + "\n\n"
            )
            yield (
                "event: chunk\ndata: "
                + json.dumps({"type": "token", "content": f"Resumed ({decision})"})
                + "\n\n"
            )
            yield "event: chunk\ndata: " + json.dumps({"type": "done"}) + "\n\n"

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    @app.websocket("/api/agents/{agent_id}/chat/ws")
    async def chat_ws(
        websocket: WebSocket, agent_id: str, token: str | None = Query(default=None)
    ) -> None:
        del agent_id
        await websocket.accept()
        if not token or token not in state.valid_tokens:
            await websocket.close(code=4001, reason="auth: invalid token")
            return

        raw = await websocket.receive_text()
        payload = json.loads(raw)
        state.received_turns.append(payload)
        tid = str(payload.get("thread_id") or "")
        text = str(payload.get("text") or "")

        if text == "SCENARIO_PREFLIGHT_ERR":
            await websocket.send_text(
                json.dumps({"type": "error", "message": "empty or invalid turn"})
            )
            await websocket.send_text(json.dumps({"type": "done"}))
            await asyncio.sleep(0.05)
            return

        await websocket.send_text(
            json.dumps({"type": "turn.started", "turn_id": "turn_1", "thread_id": tid})
        )

        if text == "SCENARIO_RICH":
            frames = [
                {"type": "user", "content": text, "thread_id": tid},
                {"type": "reasoning", "content": "analyzing..."},
                {"type": "token", "content": "Checking "},
                {"type": "token", "content": "Checking "},
                {"type": "tool_call_chunk", "id": "tc1", "name": "shell", "args": '{"cmd":'},
                {"type": "tool_call_chunk", "id": "tc1", "name": "", "args": ' "echo ok"}'},
                {
                    "type": "tool_result",
                    "messages": [{"tool_call_id": "tc1", "content": "ok\n"}],
                },
                {"type": "token", "content": "Done!"},
                {
                    "type": "usage",
                    "call_id": "llm_1",
                    "usage": {"input_tokens": 12, "output_tokens": 6, "total_tokens": 18},
                },
                {"type": "done"},
                {"type": "turn.ended", "turn_id": "turn_1", "thread_id": tid},
            ]
            for frame in frames:
                await websocket.send_text(json.dumps(frame))
        elif text == "SCENARIO_IMAGE":
            msgs = payload.get("messages") or []
            blocks = msgs[0].get("content") if msgs else []
            img_paths = [
                b.get("workspace_path")
                for b in blocks
                if isinstance(b, dict) and b.get("type") == "image"
            ]
            await websocket.send_text(
                json.dumps({"type": "token", "content": f"Image at {img_paths}"})
            )
            await websocket.send_text(json.dumps({"type": "done"}))
            await websocket.send_text(
                json.dumps({"type": "turn.ended", "turn_id": "turn_1", "thread_id": tid})
            )
        elif text == "SCENARIO_CANCEL":
            await websocket.send_text(json.dumps({"type": "token", "content": "Working..."}))
            while True:
                msg = json.loads(await websocket.receive_text())
                if msg.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
                    continue
                if msg.get("type") == "cancel":
                    state.ws_cancellations.append(str(msg.get("thread_id") or ""))
                    await websocket.send_text(
                        json.dumps({"type": "turn.ended", "turn_id": "turn_1", "thread_id": tid})
                    )
                    break
        elif text == "SCENARIO_HITL":
            await websocket.send_text(json.dumps({"type": "token", "content": "Need approval "}))
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "tool_call_chunk",
                        "id": "hitl_call_1",
                        "name": "shell",
                        "args": '{"cmd": "rm -rf /tmp/x"}',
                    }
                )
            )
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "hitl_required",
                        "request": {
                            "pending_id": "pend_123",
                            "value": {
                                "action_requests": [
                                    {
                                        "name": "shell",
                                        "args": {"cmd": "rm -rf /tmp/x"},
                                        "description": "Execute shell rm -rf /tmp/x",
                                    }
                                ]
                            },
                        },
                    }
                )
            )
            await websocket.send_text(json.dumps({"type": "done", "hitl_paused": True}))
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "turn.ended",
                        "turn_id": "turn_1",
                        "thread_id": tid,
                        "hitl_paused": True,
                    }
                )
            )
        else:
            await websocket.send_text(json.dumps({"type": "token", "content": f"Echo: {text}"}))
            await websocket.send_text(json.dumps({"type": "done"}))
            await websocket.send_text(
                json.dumps({"type": "turn.ended", "turn_id": "turn_1", "thread_id": tid})
            )

        await asyncio.sleep(0.05)

    return app


@pytest_asyncio.fixture
async def fake_octop() -> AsyncIterator[tuple[str, _FakeOctopServerState]]:
    state = _FakeOctopServerState()
    app = _build_fake_octop_app(state)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    serve_task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        server.should_exit = True
        with contextlib.suppress(Exception):
            await asyncio.wait_for(serve_task, timeout=5.0)
        sock.close()


# ---------------------------------------------------------------------------
# Unit tests: OctopClient auth lifecycle (sliding renew & 401/4001 re-login)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_client_login_sliding_renew_and_401_relogin(
    fake_octop: tuple[str, _FakeOctopServerState],
) -> None:
    base_url, state = fake_octop
    client = bridge.OctopClient(base_url=base_url, username="admin", password="secret")
    try:
        agent = await client.get_agent("ERJHCH")
        assert agent is not None
        assert agent["name"] == "Expert ERJHCH"
        assert state.login_calls == 1
        assert client.current_token == "login-jwt-1"

        state.valid_tokens.add("renewed-jwt-2")
        state.renew_header_token = "renewed-jwt-2"
        await client.list_threads("ERJHCH")
        assert client.current_token == "renewed-jwt-2"

        state.renew_header_token = None
        state.valid_tokens.discard("renewed-jwt-2")
        threads = await client.list_threads("ERJHCH")
        assert len(threads) >= 1
        assert state.login_calls == 2
        assert client.current_token == "login-jwt-2"
    finally:
        await client.aclose()


# ---------------------------------------------------------------------------
# Real stdio JSON-RPC E2E tests via `octop acp-bridge`
# ---------------------------------------------------------------------------


class _RecordingClient(Client):
    """Test ACP client implementation (implementation-first MRO)."""

    def __init__(self) -> None:
        self.updates: list[tuple[str, Any]] = []
        self.permission_requests: list[dict[str, Any]] = []
        self.permission_choice = "approve"
        self.first_token_event = asyncio.Event()

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        del kwargs
        self.updates.append((session_id, update))
        if getattr(update, "session_update", None) == "agent_message_chunk":
            self.first_token_event.set()

    async def request_permission(
        self,
        session_id: str,
        tool_call: Any,
        options: list[Any],
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        del kwargs
        self.permission_requests.append(
            {
                "session_id": session_id,
                "title": getattr(tool_call, "title", None),
                "raw_input": getattr(tool_call, "raw_input", None),
                "options": [getattr(o, "option_id", None) for o in options],
            }
        )
        return RequestPermissionResponse(
            outcome=AllowedOutcome(outcome="selected", option_id=self.permission_choice)
        )


@pytest.mark.asyncio
async def test_stdio_e2e_full_lifecycle(
    fake_octop: tuple[str, _FakeOctopServerState],
    tmp_path: Path,
) -> None:
    base_url, state = fake_octop
    client = _RecordingClient()
    env = {**os.environ, "OCTOP_HOME": str(tmp_path)}
    cwd_str = str(tmp_path)

    async with acp.spawn_agent_process(
        client,
        sys.executable,
        "-c",
        "from octop.cli.main import cli; cli()",
        "acp-bridge",
        "--url",
        base_url,
        "--agent",
        "ERJHCH",
        "--username",
        "admin",
        "--password",
        "secret",
        env=env,
    ) as (conn, _proc):
        init_resp = await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
        assert init_resp.agent_info is not None
        assert init_resp.agent_info.title == "Expert ERJHCH"
        assert init_resp.agent_capabilities is not None
        assert init_resp.agent_capabilities.load_session is True
        assert init_resp.agent_capabilities.prompt_capabilities is not None
        assert init_resp.agent_capabilities.prompt_capabilities.image is True
        assert init_resp.agent_capabilities.session_capabilities is not None
        assert init_resp.agent_capabilities.session_capabilities.list is not None
        assert init_resp.agent_capabilities.session_capabilities.close is not None
        assert init_resp.agent_capabilities.session_capabilities.delete is not None

        new_resp = await conn.new_session(cwd=cwd_str)
        sid = new_resp.session_id
        assert sid == "thr_1"
        assert state.created_threads[-1]["rebind"] is False

        model_options = [opt for opt in (new_resp.config_options or []) if opt.category == "model"]
        assert len(model_options) == 1
        assert model_options[0].id == "model"
        assert model_options[0].current_value == "ERJHCH"
        assert [(o.value, o.name) for o in model_options[0].options] == [("ERJHCH", "octop-ERJHCH")]

        cfg_resp = await conn.set_config_option(config_id="model", session_id=sid, value="ERJHCH")
        cfg_models = [opt for opt in (cfg_resp.config_options or []) if opt.category == "model"]
        assert cfg_models and cfg_models[0].current_value == "ERJHCH"

        list_resp = await conn.list_sessions(cwd=cwd_str)
        listed_ids = {s.session_id for s in list_resp.sessions}
        assert {"thr_existing", sid} <= listed_ids

        client.updates.clear()
        load_resp = await conn.load_session(cwd=cwd_str, session_id="thr_existing")
        load_models = [opt for opt in (load_resp.config_options or []) if opt.category == "model"]
        assert load_models and load_models[0].current_value == "ERJHCH"
        for _ in range(20):
            if len(client.updates) >= 5:
                break
            await asyncio.sleep(0.01)
        replayed_kinds = [getattr(u, "session_update", None) for _, u in client.updates]
        assert "user_message_chunk" in replayed_kinds
        assert "agent_thought_chunk" in replayed_kinds
        assert "agent_message_chunk" in replayed_kinds
        assert "tool_call" in replayed_kinds
        assert "tool_call_update" in replayed_kinds

        extra_resp = await conn.new_session(cwd=cwd_str)
        extra_sid = extra_resp.session_id
        assert extra_sid in state.threads
        # ACP SDK 0.11.0 has no client helper for session/delete yet; send it raw.
        delete_result = await conn._conn.send_request("session/delete", {"sessionId": extra_sid})
        assert delete_result == {}
        assert state.deleted_threads == [extra_sid]
        assert extra_sid not in state.threads

        client.updates.clear()
        rich_resp = await conn.prompt(
            session_id=sid,
            prompt=[acp.text_block("SCENARIO_RICH")],
        )
        await asyncio.sleep(0.02)
        assert rich_resp.stop_reason == "end_turn"
        assert rich_resp.usage is not None
        assert rich_resp.usage.total_tokens == 18

        rich_updates = [u for _, u in client.updates]
        thoughts = [
            u.content.text
            for u in rich_updates
            if getattr(u, "session_update", None) == "agent_thought_chunk"
        ]
        texts = "".join(
            u.content.text
            for u in rich_updates
            if getattr(u, "session_update", None) == "agent_message_chunk"
        )
        tool_updates = [
            u
            for u in rich_updates
            if getattr(u, "session_update", None) in ("tool_call", "tool_call_update")
        ]
        assert thoughts == ["analyzing..."]
        assert texts == "Checking Done!"
        assert any(getattr(u, "raw_input", None) == {"cmd": "echo ok"} for u in tool_updates)
        assert any(
            getattr(u, "status", None) == "completed" and getattr(u, "raw_output", None) == "ok\n"
            for u in tool_updates
        )

        client.updates.clear()
        png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake-png").decode("ascii")
        img_resp = await conn.prompt(
            session_id=sid,
            prompt=[
                acp.text_block("SCENARIO_IMAGE"),
                acp.image_block(png_b64, "image/png"),
            ],
        )
        await asyncio.sleep(0.02)
        assert img_resp.stop_reason == "end_turn"
        assert len(state.uploaded_files) == 1
        wp = state.uploaded_files[0]["workspace_path"]
        img_texts = "".join(
            u.content.text
            for _, u in client.updates
            if getattr(u, "session_update", None) == "agent_message_chunk"
        )
        assert wp in img_texts

        client.updates.clear()
        client.first_token_event.clear()
        prompt_task = asyncio.create_task(
            conn.prompt(session_id=sid, prompt=[acp.text_block("SCENARIO_CANCEL")])
        )
        await asyncio.wait_for(client.first_token_event.wait(), timeout=5.0)
        await conn.cancel(session_id=sid)
        cancel_resp = await asyncio.wait_for(prompt_task, timeout=5.0)
        assert cancel_resp.stop_reason == "cancelled"
        assert state.ws_cancellations == [sid]

        client.updates.clear()
        client.permission_requests.clear()
        client.permission_choice = "approve"
        hitl_resp = await conn.prompt(
            session_id=sid,
            prompt=[acp.text_block("SCENARIO_HITL")],
        )
        await asyncio.sleep(0.02)
        assert hitl_resp.stop_reason == "end_turn"
        assert len(client.permission_requests) == 1
        assert client.permission_requests[0]["raw_input"] == {"cmd": "rm -rf /tmp/x"}
        assert len(state.hitl_resumes) == 1
        assert state.hitl_resumes[0]["pending_id"] == "pend_123"
        assert state.hitl_resumes[0]["decisions"] == [{"type": "approve"}]
        hitl_texts = "".join(
            u.content.text
            for _, u in client.updates
            if getattr(u, "session_update", None) == "agent_message_chunk"
        )
        assert "Need approval " in hitl_texts
        assert "Resumed (approve)" in hitl_texts

        client.updates.clear()
        err_resp = await asyncio.wait_for(
            conn.prompt(session_id=sid, prompt=[acp.text_block("SCENARIO_PREFLIGHT_ERR")]),
            timeout=5.0,
        )
        await asyncio.sleep(0.02)
        assert err_resp.stop_reason == "end_turn"
        err_texts = "".join(
            u.content.text
            for _, u in client.updates
            if getattr(u, "session_update", None) == "agent_message_chunk"
        )
        assert "empty or invalid turn" in err_texts

        state.valid_tokens.clear()
        ws_relogin_resp = await conn.prompt(
            session_id=sid,
            prompt=[acp.text_block("after-expire")],
        )
        assert ws_relogin_resp.stop_reason == "end_turn"
        assert state.login_calls >= 2

        close_resp = await conn.close_session(session_id=sid)
        assert close_resp is not None
