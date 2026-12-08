"""Regression tests for cancelled stream accounting across AgentManager and GlobalProcessor."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from octop_gateway.models import (
    ChannelSubject,
    InboundMessage,
    MessageEventType,
    TextContent,
)

from octop.config import OctopConfig
from octop.infra.agents.manager import AgentManager
from octop.infra.db.migrate import run_migrations
from octop.infra.db.pool import SqlitePool
from octop.infra.db.services import build_shared_services
from octop.infra.gateway.process.processor import GlobalProcessor
from octop.infra.gateway.slash.dispatcher import SlashDispatcher
from octop.infra.gateway.ws import WS_CHANNEL_ID
from octop.infra.utils.paths import PathLayout


def _build_manager(tmp_path: Path) -> AgentManager:
    paths = PathLayout(tmp_path / ".octop")
    paths.ensure_root()
    db = SqlitePool(paths.db)
    run_migrations(db)
    services = build_shared_services(db=db, paths=paths, config=OctopConfig())
    return AgentManager(repos=services.repos, paths=services.paths)


class _CancellableHarness:
    """Fake HarnessAgentManager whose stream stops cleanly without raising on cancel."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.cancel_calls: list[tuple[str, str]] = []

    async def stream(self, _agent_id: str, _req: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        self.cancelled.clear()
        self.started.set()
        yield {"type": "token", "content": "partial"}
        await self.cancelled.wait()

    def cancel(self, agent_id: str, thread_id: str) -> None:
        self.cancel_calls.append((agent_id, thread_id))
        self.cancelled.set()

    def get_thread_model(self, _agent_id: str, _thread_id: str) -> str | None:
        return None

    def get_agent(self, _agent_id: str) -> Any:
        return SimpleNamespace(agent=SimpleNamespace(pop_file_changes=lambda _tid: None))


@pytest.mark.asyncio
async def test_agent_manager_tracks_active_cancel_stream_without_stale_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _build_manager(tmp_path)
    harness = _CancellableHarness()
    manager._harness_manager = harness  # type: ignore[assignment]  # noqa: SLF001
    monkeypatch.setattr(manager, "_prepare_stream_request", lambda _aid, req: req)
    monkeypatch.setattr(manager, "_stream_model_label", lambda *_args: "mock/model")
    monkeypatch.setattr(
        "octop.infra.agents.manager.attach_managed_turn",
        AsyncMock(return_value=None),
    )

    # Idle cancel_stream before any stream starts must not poison the next turn.
    manager.cancel_stream("agent-1", "thread-1")
    assert manager.consume_stream_cancelled("agent-1", "thread-1") is False

    collected: list[dict[str, Any]] = []

    async def _run_turn() -> None:
        async for chunk in manager.stream("agent-1", {"thread_id": "thread-1"}):
            collected.append(chunk)

    task = asyncio.create_task(_run_turn())
    await harness.started.wait()
    manager.cancel_stream("agent-1", "thread-1")
    await task

    assert collected == [{"type": "token", "content": "partial"}]
    assert harness.cancel_calls == [("agent-1", "thread-1"), ("agent-1", "thread-1")]
    assert manager.consume_stream_cancelled("agent-1", "thread-1") is True
    assert manager.consume_stream_cancelled("agent-1", "thread-1") is False


def _processor_for_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[GlobalProcessor, AgentManager, _CancellableHarness, AsyncMock, AsyncMock]:
    manager = _build_manager(tmp_path)
    harness = _CancellableHarness()
    manager._harness_manager = harness  # type: ignore[assignment]  # noqa: SLF001
    monkeypatch.setattr(manager, "_prepare_stream_request", lambda _aid, req: req)
    monkeypatch.setattr(manager, "_stream_model_label", lambda *_args: "mock/model")
    monkeypatch.setattr(
        "octop.infra.agents.manager.attach_managed_turn",
        AsyncMock(return_value=None),
    )

    agent_row = SimpleNamespace(
        user_id=1,
        config_json=json.dumps({"enable_trajectory": False}),
        system_prompt=None,
        name="bot",
        default_model=None,
    )
    agent_repo = MagicMock()
    agent_repo.get = MagicMock(return_value=agent_row)
    monkeypatch.setattr(manager, "merge_turn_mcp_servers", MagicMock(return_value=None))
    monkeypatch.setattr(manager, "prepare_chat_mcp", AsyncMock(return_value=[]))

    thread_registry = MagicMock()
    thread_registry.get_or_create_by_key = AsyncMock(return_value="thread-1")
    thread_registry.get_thread = MagicMock(return_value=None)

    processor = GlobalProcessor(
        agent_manager=manager,
        thread_registry=thread_registry,
        audit_repo=MagicMock(),
        agent_repo=agent_repo,
        user_repo=MagicMock(),
        connector_repo=MagicMock(),
        dispatcher=SlashDispatcher(),
        usage_repo=MagicMock(),
        gateway=None,
        trajectory_service=None,
    )
    incomplete_spy = AsyncMock()
    usage_spy = AsyncMock()
    monkeypatch.setattr(processor, "_persist_incomplete_turn", incomplete_spy)
    monkeypatch.setattr(processor, "_arecord_turn_usage", usage_spy)
    monkeypatch.setattr(processor, "_atouch_thread_after_turn", AsyncMock())
    monkeypatch.setattr(processor, "_record_turn_history", AsyncMock())
    return processor, manager, harness, incomplete_spy, usage_spy


def _dashboard_msg() -> InboundMessage:
    return InboundMessage(
        channel_id=WS_CHANNEL_ID,
        channel_type="dashboard",
        tenant_id="agent-1",
        channel_subject=ChannelSubject(subject_id="1"),
        content=[TextContent(text="hello")],
        metadata={"session_key": "sk", "thread_id": "thread-1"},
    )


@pytest.mark.asyncio
async def test_iter_turn_chunks_marks_cancelled_stream_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processor, manager, harness, incomplete_spy, usage_spy = _processor_for_cancel(
        tmp_path, monkeypatch
    )

    chunks: list[dict[str, Any]] = []

    async def _collect() -> None:
        async for chunk in processor.iter_turn_chunks(_dashboard_msg()):
            chunks.append(chunk)

    task = asyncio.create_task(_collect())
    await asyncio.wait_for(harness.started.wait(), timeout=2.0)
    manager.cancel_stream("agent-1", "thread-1")
    await asyncio.wait_for(task, timeout=2.0)

    assert all(c.get("type") != "error" for c in chunks)
    done = chunks[-1]
    assert done["type"] == "done"
    assert "duration_ms" not in done
    incomplete_spy.assert_awaited_once()
    usage_spy.assert_not_awaited()


@pytest.mark.asyncio
async def test_processor_call_marks_cancelled_stream_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processor, manager, harness, incomplete_spy, usage_spy = _processor_for_cancel(
        tmp_path, monkeypatch
    )
    msg = InboundMessage(
        channel_id="feishu-1",
        channel_type="feishu",
        tenant_id="agent-1",
        channel_subject=ChannelSubject(subject_id="u1"),
        content=[TextContent(text="hello")],
        metadata={"session_key": "sk", "thread_id": "thread-1"},
    )

    events = []

    async def _collect() -> None:
        async for ev in processor(msg):
            events.append(ev)

    task = asyncio.create_task(_collect())
    await asyncio.wait_for(harness.started.wait(), timeout=2.0)
    manager.cancel_stream("agent-1", "thread-1")
    await asyncio.wait_for(task, timeout=2.0)

    assert all(ev.type != MessageEventType.ERROR for ev in events)
    assert events[-1].type == MessageEventType.COMPLETED
    incomplete_spy.assert_awaited_once()
    usage_spy.assert_not_awaited()
