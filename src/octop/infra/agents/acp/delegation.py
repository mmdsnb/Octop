"""Expert calls for a managed ACP agent: ``ask_agent`` is a loopback MCP tool.

The runner already loads its own subagents from the project directory. Other
Octop experts are not in that directory, so they are exposed as a loopback MCP
server, the same idea as knowledge search. @Name handling lives in the tool
description, not in per-turn prompt notes.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import Any

_SCOPES: dict[str, AgentScope] = {}
_TOKENS: dict[tuple[int, str, str, tuple[str, ...]], str] = {}


@dataclass
class AgentScope:
    user_id: int
    from_agent_id: str
    thread_id: str
    session_key: str
    tools: tuple[str, ...] = ("agent_list", "ask_agent")


def agent_scope(token: str) -> AgentScope | None:
    return _SCOPES.get(token)


def retain_agent_scope(scope: AgentScope) -> str:
    """Reuse one token per caller, thread, and enabled tool set."""
    key = (scope.user_id, scope.from_agent_id, scope.thread_id, scope.tools)
    token = _TOKENS.get(key)
    if token is None:
        token = secrets.token_urlsafe(32)
        _TOKENS[key] = token
    _SCOPES[token] = scope
    return token


def _peer_rows(team: Any, *, user_id: int, agent_id: str) -> list[tuple[str, str]]:
    from octop_harness.teams.team_manager import TeamManager

    try:
        peers = team.list_peers(user_id, exclude_agent_id=agent_id)
    except Exception:
        return []
    rows: list[tuple[str, str]] = []
    for entry in peers:
        name = TeamManager.peer_display_name(entry)
        description = str((entry.metadata or {}).get("description") or "").strip()
        if name:
            rows.append((name, description))
    return rows


async def prepare_managed_delegation(
    manager: Any,
    agent_id: str,
    request: dict[str, Any],
    *,
    user_id: int | None,
    tools: tuple[str, ...] = ("agent_list", "ask_agent"),
) -> dict[str, Any] | None:
    """Expert-call MCP spec when this user has peers, else ``None``.

    ``ask_agent`` describes @Name handling itself, so no prompt note is needed.
    """
    from octop.infra.connectors.builder import agents_mcp_url

    configurable = request.get("configurable")
    cfg = configurable if isinstance(configurable, dict) else {}
    thread_id = str(request.get("thread_id") or "").strip()
    session_key = str(cfg.get("session_key") or "").strip()
    harness = getattr(manager, "_harness_manager", None)
    team = getattr(harness, "team", None)
    experts = (
        _peer_rows(team, user_id=user_id, agent_id=agent_id)
        if team is not None and user_id is not None
        else []
    )
    enabled = tuple(name for name in ("agent_list", "ask_agent") if name in tools)
    if user_id is None or not experts or not enabled:
        return None
    scope = AgentScope(
        user_id=user_id,
        from_agent_id=agent_id,
        thread_id=thread_id,
        session_key=session_key,
        tools=enabled,
    )
    url = agents_mcp_url(config=manager._config, token=retain_agent_scope(scope))
    return {"transport": "http", "url": url}
