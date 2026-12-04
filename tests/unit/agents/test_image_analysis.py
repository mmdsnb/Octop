"""Unit tests for the analyze_image tool."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from PIL import Image

from octop.infra.agents.tools import image_analysis as ia


class FakeWorkspace:
    def __init__(self, root: Path) -> None:
        self.workspace_dir = root

    async def adownload_bytes(self, path: str) -> bytes | None:
        return None


class FakeChat:
    def __init__(self, text: str = "A dark screenshot with a blue button.") -> None:
        self.text = text
        self.calls: list[Any] = []

    async def ainvoke(self, messages: Any) -> AIMessage:
        self.calls.append(messages)
        return AIMessage(content=self.text)


@pytest.fixture(autouse=True)
def _clear_cache() -> Any:
    ia._cache.clear()
    yield
    ia._cache.clear()


def _write_png(path: Path, *, color: tuple[int, int, int] = (10, 20, 30)) -> Path:
    Image.new("RGB", (64, 64), color).save(path, format="PNG")
    return path


def _services(
    workspace: FakeWorkspace,
    *,
    default_ref: str | None = None,
    settings: dict[str, str] | None = None,
    rows: list[Any] | None = None,
) -> ia.ImageAnalysisServices:
    return ia.ImageAnalysisServices(
        agent_id="agent-1",
        workspace_for=lambda _agent_id: workspace,
        provider_rows=lambda: rows or [],
        settings_get=lambda key: (settings or {}).get(key),
        default_model_ref=default_ref,
    )


def _install_vision(monkeypatch: pytest.MonkeyPatch, chat: FakeChat) -> None:
    model = ia._VisionModel(ref="fake/vision-model", row=None, model_id="v", chat=chat)
    monkeypatch.setattr(ia, "_resolve_vision_model", lambda _services: model)


def _tool(
    monkeypatch: pytest.MonkeyPatch, workspace: FakeWorkspace, chat: FakeChat | None = None
) -> Any:
    fake = chat if chat is not None else FakeChat()
    _install_vision(monkeypatch, fake)
    return ia.build_image_analysis_tools(_services(workspace))[0]


def _load(result: str) -> dict[str, Any]:
    payload = json.loads(result)
    assert isinstance(payload, dict)
    return payload


@pytest.mark.asyncio
async def test_rejects_parent_segment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tool = _tool(monkeypatch, FakeWorkspace(tmp_path))
    out = _load(await tool.ainvoke({"paths": "../escape.png"}))
    assert out["success"] is False
    assert "escapes the workspace" in out["error"]


@pytest.mark.asyncio
async def test_rejects_path_outside_whitelist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _tool(monkeypatch, FakeWorkspace(tmp_path))
    out = _load(await tool.ainvoke({"paths": "/etc/octop-helper-not-allowed.png"}))
    assert out["success"] is False
    assert "outside the agent workspace" in out["error"]


@pytest.mark.asyncio
async def test_rejects_non_image_suffix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "notes.txt").write_text("hello")
    tool = _tool(monkeypatch, FakeWorkspace(tmp_path))
    out = _load(await tool.ainvoke({"paths": "notes.txt"}))
    assert out["success"] is False
    assert "not a supported image file" in out["error"]


@pytest.mark.asyncio
async def test_rejects_more_than_four_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _tool(monkeypatch, FakeWorkspace(tmp_path))
    out = _load(await tool.ainvoke({"paths": [f"a{i}.png" for i in range(5)]}))
    assert out["success"] is False
    assert "at most 4 images" in out["error"]


@pytest.mark.asyncio
async def test_relative_path_is_analyzed_and_model_receives_data_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_png(tmp_path / "shot.png")
    chat = FakeChat("The page shows a login form.")
    tool = _tool(monkeypatch, FakeWorkspace(tmp_path), chat)

    out = _load(await tool.ainvoke({"paths": "shot.png", "question": "what is this"}))

    assert out["success"] is True
    assert out["model"] == "fake/vision-model"
    assert out["content"] == "The page shows a login form."
    assert out["cached"] is False
    assert len(chat.calls) == 1
    parts = chat.calls[0][1].content
    image_parts = [p for p in parts if p.get("type") == "image_url"]
    assert len(image_parts) == 1
    assert image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")


@pytest.mark.asyncio
async def test_blank_image_short_circuits_without_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_png(tmp_path / "blank.png", color=(255, 255, 255))
    chat = FakeChat("should not be called")
    tool = _tool(monkeypatch, FakeWorkspace(tmp_path), chat)

    out = _load(await tool.ainvoke({"paths": "blank.png"}))

    assert out["success"] is True
    assert out["blank"] is True
    assert "blank" in out["content"].lower()
    assert chat.calls == []


@pytest.mark.asyncio
async def test_identical_request_is_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_png(tmp_path / "shot.png")
    chat = FakeChat("A dashboard.")
    tool = _tool(monkeypatch, FakeWorkspace(tmp_path), chat)

    first = _load(await tool.ainvoke({"paths": ["shot.png"], "question": "what"}))
    second = _load(await tool.ainvoke({"paths": ["shot.png"], "question": "what"}))

    assert first["cached"] is False
    assert second["cached"] is True
    assert second["content"] == first["content"]
    assert len(chat.calls) == 1


@pytest.mark.asyncio
async def test_refusal_is_reported_as_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_png(tmp_path / "shot.png")
    tool = _tool(monkeypatch, FakeWorkspace(tmp_path), FakeChat("Please upload an image."))

    out = _load(await tool.ainvoke({"paths": "shot.png"}))

    assert out["success"] is False
    assert "no image was attached" in out["error"]


@pytest.mark.asyncio
async def test_no_vision_model_is_explicit_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_png(tmp_path / "shot.png")
    tool = ia.build_image_analysis_tools(_services(FakeWorkspace(tmp_path)))[0]
    out = _load(await tool.ainvoke({"paths": "shot.png"}))
    assert out["success"] is False
    assert "No vision-capable model" in out["error"]


def _provider(name: str, models: list[dict[str, Any]]) -> Any:
    return SimpleNamespace(
        name=name,
        enabled=True,
        api_key="key",
        kind="openai",
        base_url="https://example.invalid/v1",
        extra_json=None,
        get_models=lambda: models,
    )


_ROWS = [
    _provider(
        "p1",
        [
            {"id": "text-model", "enabled": True},
            {"id": "vision-vl", "enabled": True, "input": ["text", "image"]},
        ],
    ),
    _provider("p2", [{"id": "vision-vl", "enabled": True, "input": ["text", "image"]}]),
]


def test_vision_model_prefers_agent_default(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[str] = []

    def fake_build(row: Any, *, model_id: str | None = None, **_kw: Any) -> FakeChat:
        built.append(f"{row.name}/{model_id}")
        return FakeChat()

    monkeypatch.setattr(ia, "build_probe_chat_model", fake_build)
    services = _services(
        FakeWorkspace(Path("/nonexistent")),  # type: ignore[arg-type]
        default_ref="p2/vision-vl",
        rows=_ROWS,
    )

    chosen = ia._resolve_vision_model(services)

    assert chosen is not None
    assert chosen.ref == "p2/vision-vl"
    assert built == ["p2/vision-vl"]


def test_vision_model_falls_back_to_global_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ia, "build_probe_chat_model", lambda row, **_kw: FakeChat())
    services = _services(
        FakeWorkspace(Path("/nonexistent")),  # type: ignore[arg-type]
        default_ref="p1/text-model",
        settings={"image_analysis_model": "p2/vision-vl"},
        rows=_ROWS,
    )

    chosen = ia._resolve_vision_model(services)

    assert chosen is not None
    assert chosen.ref == "p2/vision-vl"


def test_vision_model_scan_skips_non_vision_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ia, "build_probe_chat_model", lambda row, **_kw: FakeChat())
    services = _services(
        FakeWorkspace(Path("/nonexistent")),  # type: ignore[arg-type]
        default_ref="p1/text-model",
        rows=_ROWS,
    )

    chosen = ia._resolve_vision_model(services)

    assert chosen is not None
    assert chosen.ref == "p1/vision-vl"
