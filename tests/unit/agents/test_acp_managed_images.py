"""Managed ACP turns forward user images as ACP image blocks.

The behaviour lives in the octop-harness ``acp-image-harness`` patch, so these
tests skip on an unpatched install and run in the Docker build / patched venv.
"""

from __future__ import annotations

import base64

import pytest

managed = pytest.importorskip("octop_harness.acp.managed")
if not hasattr(managed, "_user_prompt_blocks"):
    pytest.skip(
        "octop-harness acp-image-harness patch is not applied",
        allow_module_level=True,
    )

from acp.schema import ImageContentBlock  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402

from octop_harness.acp.service import ACPService  # noqa: E402

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _workspace_image_block(path: str, mime: str = "image/png") -> dict[str, object]:
    return {
        "type": "image_url",
        "workspace_path": path,
        "mime_type": mime,
        "image_url": {"url": f"workspace://{path}"},
    }


def test_workspace_image_ref_is_materialized(tmp_path) -> None:
    (tmp_path / "inbound").mkdir()
    (tmp_path / "inbound" / "shot.png").write_bytes(PNG_BYTES)

    blocks = managed._user_prompt_blocks(
        [
            HumanMessage(
                content=[
                    {"type": "text", "text": "这个图是什么"},
                    _workspace_image_block("inbound/shot.png"),
                ]
            )
        ],
        str(tmp_path),
    )

    assert blocks[0] == {"type": "text", "text": "这个图是什么"}
    assert blocks[1]["type"] == "image"
    assert blocks[1]["mime_type"] == "image/png"
    assert base64.b64decode(blocks[1]["data"]) == PNG_BYTES


def test_data_uri_image_is_decoded(tmp_path) -> None:
    payload = base64.b64encode(PNG_BYTES).decode()
    blocks = managed._user_prompt_blocks(
        [
            HumanMessage(
                content=[
                    {"type": "text", "text": "看图"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{payload}"},
                    },
                ]
            )
        ],
        str(tmp_path),
    )

    assert [block["type"] for block in blocks] == ["text", "image"]
    assert blocks[1]["data"] == payload


@pytest.mark.parametrize(
    "block",
    [
        {
            "type": "image_url",
            "mime_type": "image/svg+xml",
            "image_url": {
                "url": "data:image/svg+xml;base64,"
                + base64.b64encode(b"<svg/>").decode()
            },
        },
        _workspace_image_block("../../etc/passwd"),
        _workspace_image_block("inbound/missing.png"),
    ],
)
def test_unsupported_or_unreachable_images_are_dropped(tmp_path, block) -> None:
    (tmp_path / "inbound").mkdir()

    blocks = managed._user_prompt_blocks(
        [HumanMessage(content=[{"type": "text", "text": "看图"}, block])],
        str(tmp_path),
    )

    assert [item["type"] for item in blocks] == ["text"]


def test_prompt_blocks_convert_images_to_acp_models() -> None:
    models = ACPService._prompt_blocks_to_models(
        [
            {"type": "text", "text": "看图"},
            {"type": "image", "data": "AA==", "mime_type": "image/png"},
        ]
    )

    assert models[0].type == "text"
    assert isinstance(models[1], ImageContentBlock)
    assert models[1].data == "AA=="
    assert models[1].mime_type == "image/png"
