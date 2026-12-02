# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for A2A part conversion, streaming, and AgentCard advertisement with macros."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Literal

import pytest

from a2ui.a2a import (
    aparse_content_to_parts,
    get_a2ui_agent_extension,
    get_a2ui_data,
    get_a2ui_messages,
    parse_content_to_parts,
    stream_response_to_parts,
)
from a2ui.builder import v1_0 as builder_v1_0
from a2ui.core import (
    Catalog,
    MessageProcessor,
    MessageProcessorOptions,
    RELAXED_VALIDATION,
    STRICT_VALIDATION,
)
from a2ui.core.basic_catalog import BasicCatalog
from a2ui.core.schema import ProtocolVersion, v1_0 as schema_v1_0
from a2ui.processor import A2uiGenerator, A2uiRequestProcessor, CatalogConfig
from a2ui.transformers.macros import MacroExpander, macro


_MUSIC_CATALOG_ID = "https://example.com/catalogs/music/v1/catalog.json"


def _make_music_catalog() -> Catalog:
    return Catalog.from_json(
        {
            "catalogId": _MUSIC_CATALOG_ID,
            "protocolVersion": "1.0",
            "components": {
                "VinylCover": {
                    "type": "object",
                    "properties": {
                        "component": {"const": "VinylCover"},
                        "album": {"type": "string"},
                    },
                    "required": ["component", "album"],
                    "additionalProperties": False,
                },
            },
            "functions": {},
        },
        protocol_version=ProtocolVersion.V1_0,
    )


class _VinylCover(builder_v1_0.ComponentBuilderNode, catalog_id=_MUSIC_CATALOG_ID):
    component: Literal["VinylCover"] = "VinylCover"
    album: str


async def _tokens(chunks: list[str]) -> AsyncIterator[str]:
    for chunk in chunks:
        yield chunk


def test_parse_content_to_parts_accepts_processor_with_macros():
    """parse_content_to_parts lowers macros when passed an A2uiRequestProcessor."""
    basic = BasicCatalog(ProtocolVersion.V1_0)
    music = _make_music_catalog()

    @macro
    def AlbumCard(album: str) -> builder_v1_0.Card:
        return builder_v1_0.Card(child=_VinylCover(album=album))

    proc = A2uiRequestProcessor(
        catalogs=[basic, music],
        transformers=[
            MacroExpander(
                [AlbumCard],
                passthrough_components=[],
                passthrough_functions=[],
            )
        ],
    )
    parts = parse_content_to_parts(
        'Here is your album:\n<a2ui>\nsurface("s1")\nroot = AlbumCard("Kind of'
        ' Blue")\n</a2ui>',
        proc,
    )
    messages = get_a2ui_messages(parts)
    assert len(messages) >= 1
    assert not any(
        comp.get("component") == "AlbumCard"
        for msg in messages
        for body in msg.values()
        if isinstance(body, dict)
        for comp in body.get("components", [])
    )
    mp = MessageProcessor(
        [basic, music],
        options=MessageProcessorOptions(validation_config=STRICT_VALIDATION),
    )
    mp.process_messages(messages)


@pytest.mark.asyncio
async def test_aparse_content_to_parts_and_async_stream_response_to_parts():
    """aparse_content_to_parts and stream_response_to_parts support async def macros."""
    basic = BasicCatalog(ProtocolVersion.V1_0)

    @macro
    async def AsyncBadge(label: str) -> builder_v1_0.Card:
        await asyncio.sleep(0)
        if label == "BOOM":
            raise ValueError("rejected label")
        return builder_v1_0.Card(child=builder_v1_0.Text(text=label))

    proc = A2uiRequestProcessor(
        catalogs=[basic],
        transformers=[MacroExpander([AsyncBadge])],
    )

    # 1. aparse_content_to_parts succeeds for valid async macro
    parts = await aparse_content_to_parts(
        'Intro <a2ui>\nsurface("s1")\nroot = AsyncBadge("Ready")\n</a2ui>',
        proc,
    )
    messages = get_a2ui_messages(parts)
    assert len(messages) >= 1
    mp = MessageProcessor(
        [basic],
        options=MessageProcessorOptions(validation_config=STRICT_VALIDATION),
    )
    mp.process_messages(messages)

    # 2. aparse_content_to_parts falls back cleanly when async macro raises under on_error="raise"
    fallback_parts = await aparse_content_to_parts(
        '<a2ui>\nsurface("s2")\nroot = AsyncBadge("BOOM")\n</a2ui>',
        proc,
        fallback_text="Could not render badge.",
    )
    assert len(fallback_parts) == 1
    assert get_a2ui_data(fallback_parts[0]) is None

    # 3. stream_response_to_parts supports AsyncResponseStream from processor.aopen_stream()
    streamed_parts = [
        part
        async for part in stream_response_to_parts(
            proc.aopen_stream(),
            _tokens([
                "Streaming: ",
                '<a2ui>\nsurface("s3")\n',
                'root = AsyncBadge("Streamed")\n',
                "</a2ui>",
            ]),
        )
    ]
    streamed_msgs = get_a2ui_messages(streamed_parts)
    assert streamed_msgs
    mp_stream = MessageProcessor(
        [basic],
        options=MessageProcessorOptions(validation_config=RELAXED_VALIDATION),
    )
    mp_stream.process_messages(streamed_msgs)
    surface = mp_stream.model.get_surface("s3")
    assert surface is not None
    surface.components_model.validate_components_update([], config=STRICT_VALIDATION)


def test_agent_card_extension_advertises_only_transport_catalogs():
    """AgentCard A2UI extension built from A2uiGenerator.catalogs never leaks synthetic macro catalog IDs."""
    basic = BasicCatalog(ProtocolVersion.V1_0)
    music = _make_music_catalog()

    @macro
    def AlbumCard(album: str) -> builder_v1_0.Card:
        return builder_v1_0.Card(child=_VinylCover(album=album))

    generator = A2uiGenerator(
        catalogs=[CatalogConfig(basic), CatalogConfig(music)],
        transformers=[MacroExpander([AlbumCard])],
    )
    advertised_ids = [cfg.transformed_catalog.catalog_id for cfg in generator.catalogs]
    ext = get_a2ui_agent_extension(
        version=ProtocolVersion.V1_0,
        supported_catalog_ids=advertised_ids,
    )
    assert ext.params is not None
    assert ext.params["supportedCatalogIds"] == [
        basic.catalog_id,
        music.catalog_id,
    ]
    assert "https://a2ui.org/catalogs/macros" not in ext.params["supportedCatalogIds"]

    # Negotiating with those exact advertised IDs succeeds and attaches macros only to inference_catalogs
    caps = schema_v1_0.A2uiRendererCapabilities(
        v1_0=schema_v1_0.V10Capabilities(
            supported_catalog_ids=ext.params["supportedCatalogIds"]
        )
    )
    proc = generator.create_processor(caps)
    assert [c.catalog_id for c in proc.active_catalogs] == [
        basic.catalog_id,
        music.catalog_id,
    ]
    assert "https://a2ui.org/catalogs/macros" in [
        c.catalog_id for c in proc.inference_catalogs
    ]
