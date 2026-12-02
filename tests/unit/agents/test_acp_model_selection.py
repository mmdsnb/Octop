"""Managed experts can pick the model their ACP runner publishes."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from octop.infra.agents.acp.turn import attach_managed_turn
from octop.infra.agents.settings import acp_host


def _option(option_id: str, kind: str, **fields: Any) -> SimpleNamespace:
    return SimpleNamespace(id=option_id, kind=kind, **fields)


def test_parse_model_options_reads_the_model_select() -> None:
    session = SimpleNamespace(
        config_options=[
            _option("mode", "select", category="mode", options=[]),
            _option(
                "model",
                "select",
                name="Model",
                current_value="gpt-5",
                options=[
                    SimpleNamespace(
                        value="opencode/big-pickle",
                        name="Big Pickle",
                        description="fast",
                    ),
                    SimpleNamespace(value="gpt-5", name="GPT-5"),
                ],
            ),
        ]
    )
    models, current = acp_host._model_options_from_session(session)
    assert [item["value"] for item in models] == ["opencode/big-pickle", "gpt-5"]
    assert models[0] == {
        "value": "opencode/big-pickle",
        "name": "Big Pickle",
        "description": "fast",
    }
    # Missing description falls back to an empty string.
    assert models[1]["name"] == "GPT-5"
    assert models[1]["description"] == ""
    assert current == "gpt-5"


def test_parse_model_options_accepts_a_dict_session() -> None:
    session = {
        "config_options": [
            {
                "id": "fast-model",
                "category": "model",
                "options": [{"value": "auto", "name": "Auto"}],
            }
        ]
    }
    models, current = acp_host._model_options_from_session(session)
    assert models == [{"value": "auto", "name": "Auto", "description": ""}]
    assert current is None


def test_parse_model_options_without_a_model_option() -> None:
    session = SimpleNamespace(
        config_options=[_option("speed", "select", category="speed", options=[])]
    )
    assert acp_host._model_options_from_session(session) == ([], None)


@pytest.mark.asyncio
async def test_runner_models_are_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, list[str], dict[str, str]]] = []

    async def read(command: str, args: list[str], env: dict[str, str]) -> dict[str, Any]:
        calls.append((command, args, env))
        return {
            "ok": True,
            "models": [{"value": "gpt-5", "name": "GPT-5", "description": ""}],
            "current": "gpt-5",
            "reason": "ok",
        }

    acp_host._model_cache.clear()
    monkeypatch.setattr(
        acp_host, "_resolve_launch", lambda spec, command, args: ("opencode", ["acp"])
    )
    monkeypatch.setattr(acp_host, "_host_env", lambda env: {"HOME": "/tmp"})
    monkeypatch.setattr(acp_host, "_missing_binary", lambda **_: None)
    monkeypatch.setattr(acp_host, "_read_model_options", read)

    first = await acp_host.acp_runner_models(runner="opencode")
    second = await acp_host.acp_runner_models(runner="opencode")
    assert first["ok"] is True
    assert second["models"] == first["models"]
    assert len(calls) == 1
    acp_host._model_cache.clear()


@pytest.mark.asyncio
async def test_probe_keeps_models_when_agent_teardown_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import acp

    class Conn:
        async def initialize(self, **_: Any) -> SimpleNamespace:
            return SimpleNamespace(protocol_version=acp.PROTOCOL_VERSION)

        async def new_session(self, cwd: str) -> SimpleNamespace:
            return SimpleNamespace(
                config_options=[
                    _option(
                        "model",
                        "select",
                        category="model",
                        current_value="gpt-5",
                        options=[SimpleNamespace(value="gpt-5", name="GPT-5")],
                    )
                ]
            )

    class Agent:
        async def __aenter__(self) -> tuple[Conn, Any]:
            return Conn(), SimpleNamespace()

        async def __aexit__(self, *_: Any) -> bool:
            # The ACP SDK can raise this while tearing the runner down even
            # though session/new already returned the catalog.
            raise RuntimeError("mssage queue already closed")

    monkeypatch.setattr(acp, "spawn_agent_process", lambda *a, **k: Agent())
    result = await acp_host._read_model_options("acpw", ["acp"], {})
    assert result["ok"] is True
    assert [m["value"] for m in result["models"]] == ["gpt-5"]
    assert result["current"] == "gpt-5"


def _manager(stored: dict[str, Any]) -> Any:
    class Manager:
        _config = SimpleNamespace(
            bind_host="127.0.0.1",
            port=8000,
            tls=SimpleNamespace(enabled=False, cert_file="", key_file=""),
        )

        def get_row(self, agent_id: str) -> SimpleNamespace:
            return SimpleNamespace(kind="managed", config_json=None)

        def get_config(self, agent_id: str) -> dict[str, Any]:
            return stored

    return Manager()


@pytest.mark.asyncio
async def test_turn_model_comes_from_the_request() -> None:
    request: dict[str, Any] = {
        "user": "7",
        "model": "god_openai_compatible/gpt-5",
        "configurable": {"locale": "zh"},
    }
    await attach_managed_turn(_manager({"managed_model": "stored-model"}), "m1", request)
    assert request["configurable"]["acp_model"] == "god_openai_compatible/gpt-5"


@pytest.mark.asyncio
async def test_turn_model_falls_back_to_the_expert_default() -> None:
    request: dict[str, Any] = {"user": "7", "configurable": {"locale": "zh"}}
    await attach_managed_turn(_manager({"managed_model": "stored-model"}), "m1", request)
    assert request["configurable"]["acp_model"] == "stored-model"


@pytest.mark.asyncio
async def test_turn_leaves_the_model_unset_without_a_choice() -> None:
    request: dict[str, Any] = {"user": "7", "configurable": {"locale": "zh"}}
    await attach_managed_turn(_manager({}), "m1", request)
    assert "acp_model" not in request["configurable"]


@pytest.mark.asyncio
async def test_turn_carries_the_conversation_title() -> None:
    class Repo:
        def get(self, thread_id: str) -> SimpleNamespace:
            return SimpleNamespace(
                title="  老钱行情跟踪  ", hitl_policy=None, conversation_mode=None
            )

    manager = _manager({})
    manager._hitl_session_store = SimpleNamespace(_repo=Repo())
    request: dict[str, Any] = {
        "user": "7",
        "thread_id": "t1",
        "configurable": {"locale": "zh"},
    }
    await attach_managed_turn(manager, "m1", request)
    assert request["configurable"]["acp_title"] == "老钱行情跟踪"


@pytest.mark.asyncio
async def test_turn_leaves_the_title_unset_without_one() -> None:
    class Repo:
        def get(self, thread_id: str) -> SimpleNamespace:
            return SimpleNamespace(title=None, hitl_policy=None, conversation_mode=None)

    manager = _manager({})
    manager._hitl_session_store = SimpleNamespace(_repo=Repo())
    request: dict[str, Any] = {
        "user": "7",
        "thread_id": "t1",
        "configurable": {"locale": "zh"},
    }
    await attach_managed_turn(manager, "m1", request)
    assert "acp_title" not in request["configurable"]
