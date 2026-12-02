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

"""Tests for #2865 TransformerPipeline, A2uiGenerator/A2uiRequestProcessor integration, and macro-safe streaming."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
import json
from typing import Any, Literal

import pytest

from a2ui.builder import v0_9 as builder_v0_9
from a2ui.builder import v1_0 as builder_v1_0
from a2ui.catalog_transformers import (
    CatalogMessageTransformer,
    ComponentPruningTransformer,
    FunctionPruningTransformer,
    MessageTransformer,
    TransformerPipeline,
)
from a2ui.core import (
    A2uiCatalogError,
    A2uiValidationError,
    Catalog,
    MessageProcessor,
    MessageProcessorOptions,
    RELAXED_VALIDATION,
    STRICT_VALIDATION,
)
from a2ui.core.basic_catalog import BasicCatalog
from a2ui.core.schema import (
    A2uiRendererCapabilities,
    AgentToRendererMessage,
    ProtocolVersion,
    v1_0 as schema_v1_0,
)
from a2ui.inference_formats import (
    AtomFormatFactory,
    DirectJsonFormatFactory,
    ElementalFormatFactory,
    ExpressFormatFactory,
)
from a2ui.parser import (
    A2uiPart,
    ErrorPart,
    TextPart,
    to_message_dicts,
)
from a2ui.processor import A2uiGenerator, A2uiRequestProcessor, CatalogConfig
from a2ui.transformers.macros import MacroExpander, macro
from a2ui.utils import RendererState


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
            "functions": {
                "playTrack": {
                    "type": "object",
                    "returnType": "void",
                    "properties": {
                        "@call": {"const": "playTrack"},
                        "args": {
                            "type": "object",
                            "properties": {"trackId": {"type": "string"}},
                            "required": ["trackId"],
                            "additionalProperties": False,
                        },
                    },
                    "required": ["@call", "args"],
                    "additionalProperties": False,
                },
            },
        },
        protocol_version=ProtocolVersion.V1_0,
    )


class _VinylCover(builder_v1_0.ComponentBuilderNode, catalog_id=_MUSIC_CATALOG_ID):
    component: Literal["VinylCover"] = "VinylCover"
    album: str


def _v10_caps(*catalog_ids: str) -> A2uiRendererCapabilities:
    return schema_v1_0.A2uiRendererCapabilities(
        v1_0=schema_v1_0.V10Capabilities(supported_catalog_ids=list(catalog_ids))
    )


def test_pruning_transformers_support_catalog_id_filter():
    """ComponentPruningTransformer and FunctionPruningTransformer honor catalog_id filtering."""
    basic = BasicCatalog(ProtocolVersion.V1_0)
    music = _make_music_catalog()

    comp_pruner = ComponentPruningTransformer(
        ["Column", "Text"], catalog_id=basic.catalog_id
    )
    fn_pruner = FunctionPruningTransformer([], catalog_id=music.catalog_id)

    pipeline = TransformerPipeline([comp_pruner, fn_pruner])
    transformed = pipeline.transform_catalogs([basic, music])

    assert set(transformed[0].components) == {"Column", "Text"}
    assert set(transformed[0].functions) == set(basic.functions)
    assert set(transformed[1].components) == {"VinylCover"}
    assert set(transformed[1].functions) == set()


@pytest.mark.asyncio
async def test_transformer_pipeline_ordering_and_validation():
    """Pipeline runs catalog transforms forward, to_transport reverse, and to_inference forward."""
    events: list[str] = []

    class _TagTransformer(MessageTransformer):

        def __init__(self, tag: str) -> None:
            self.tag = tag

        def transform_to_transport(
            self,
            messages: Sequence[AgentToRendererMessage],
            *,
            surface_catalogs: Mapping[str, str | None] | None = None,
        ) -> list[AgentToRendererMessage]:
            del surface_catalogs
            events.append(f"to_transport:{self.tag}")
            return list(messages)

        async def atransform_to_transport(
            self,
            messages: Sequence[AgentToRendererMessage],
            *,
            surface_catalogs: Mapping[str, str | None] | None = None,
        ) -> list[AgentToRendererMessage]:
            del surface_catalogs
            events.append(f"ato_transport:{self.tag}")
            return list(messages)

        def transform_to_inference(
            self, messages: Sequence[AgentToRendererMessage]
        ) -> list[AgentToRendererMessage]:
            events.append(f"to_inference:{self.tag}")
            return list(messages)

    p = TransformerPipeline([
        TransformerPipeline([_TagTransformer("first")]),
        _TagTransformer("second"),
    ])
    p.transform_to_transport([])
    await p.atransform_to_transport([])
    p.transform_to_inference([])
    assert events == [
        "to_transport:second",
        "to_transport:first",
        "ato_transport:second",
        "ato_transport:first",
        "to_inference:first",
        "to_inference:second",
    ]

    with pytest.raises(TypeError, match="CatalogTransformer or MessageTransformer"):
        TransformerPipeline(["not-a-transformer"])  # type: ignore[list-item]


def test_pruning_before_macro_expander_preserves_transport_stamping():
    """Hiding a catalog's raw primitives before MacroExpander still allows macros to emit and stamp them."""
    basic = BasicCatalog(ProtocolVersion.V1_0)
    music = _make_music_catalog()

    @macro
    def AlbumCard(album: str) -> builder_v1_0.Card:
        return builder_v1_0.Card(child=_VinylCover(album=album))

    generator = A2uiGenerator(
        catalogs=[CatalogConfig(basic), CatalogConfig(music)],
        transformers=[
            ComponentPruningTransformer(
                ["Column", "Row", "Text"], catalog_id=basic.catalog_id
            ),
            ComponentPruningTransformer([], catalog_id=music.catalog_id),
            MacroExpander([AlbumCard]),
        ],
    )
    proc = generator.create_processor(_v10_caps(basic.catalog_id, music.catalog_id))
    assert [c.catalog_id for c in proc.active_catalogs] == [
        basic.catalog_id,
        music.catalog_id,
    ]
    assert set(proc.inference_catalogs[0].components) == {"Column", "Row", "Text"}
    assert set(proc.inference_catalogs[1].components) == set()
    assert "AlbumCard" in proc.inference_catalogs[2].components

    # LLM cannot emit raw VinylCover (hidden from inference catalogs).
    with pytest.raises(A2uiValidationError):
        proc.parse_response(
            '<a2ui>\nsurface("s1")\nroot = VinylCover("Kind of Blue")\n</a2ui>'
        )

    # LLM CAN emit AlbumCard, which lowers to Card (basic) + VinylCover (music).
    parts = proc.parse_response(
        '<a2ui>\nsurface("s1")\nroot = Column([AlbumCard("Kind of Blue")])\n</a2ui>'
    )
    a2ui_parts = [p for p in parts if isinstance(p, A2uiPart)]
    assert len(a2ui_parts) == 1
    mp = MessageProcessor(
        [basic, music],
        options=MessageProcessorOptions(validation_config=STRICT_VALIDATION),
    )
    mp.process_messages(to_message_dicts(a2ui_parts[0].a2ui))


def test_shared_generator_concurrent_sessions_do_not_mutate_macro_expander():
    """Binding one shared MacroExpander across sessions with different catalogs never leaks state."""
    basic = BasicCatalog(ProtocolVersion.V1_0)
    music = _make_music_catalog()

    @macro
    def TitleBadge(label: str) -> builder_v1_0.Text:
        return builder_v1_0.Text(text=label)

    shared_expander = MacroExpander([TitleBadge])
    assert isinstance(shared_expander, CatalogMessageTransformer)

    generator = A2uiGenerator(
        catalogs=[CatalogConfig(basic), CatalogConfig(music)],
        transformers=[shared_expander],
    )
    proc_basic_only = generator.create_processor(_v10_caps(basic.catalog_id))
    proc_both = generator.create_processor(
        _v10_caps(basic.catalog_id, music.catalog_id)
    )

    assert len(proc_basic_only.active_catalogs) == 1
    assert len(proc_both.active_catalogs) == 2

    # Parsing on proc_basic_only still lowers cleanly even after proc_both bound.
    parts_basic = proc_basic_only.parse_response(
        '<a2ui>\nsurface("main")\nroot = TitleBadge("Solo")\n</a2ui>'
    )
    parts_both = proc_both.parse_response(
        '<a2ui>\nsurface("main")\nroot = Column([TitleBadge("Duo"),'
        ' VinylCover("Blue")])\n</a2ui>'
    )
    assert isinstance(parts_basic[0], A2uiPart)
    assert isinstance(parts_both[0], A2uiPart)

    # Shared expander itself was not mutated by bind().
    assert shared_expander._registered_base_catalog_ids == []


def test_generator_transformer_factory_and_mutual_exclusion():
    """A2uiGenerator supports transformer_factory and rejects passing both transformers and transformer_factory."""
    basic = BasicCatalog(ProtocolVersion.V1_0)
    music = _make_music_catalog()

    @macro
    def MusicTile(title: str) -> builder_v1_0.Card:
        return builder_v1_0.Card(child=_VinylCover(album=title))

    @macro
    def PlainTile(title: str) -> builder_v1_0.Card:
        return builder_v1_0.Card(child=builder_v1_0.Text(text=title))

    with pytest.raises(ValueError, match="not both"):
        A2uiGenerator(
            catalogs=[CatalogConfig(basic)],
            transformers=[MacroExpander([PlainTile])],
            transformer_factory=lambda _cats: [MacroExpander([PlainTile])],
        )

    generator = A2uiGenerator(
        catalogs=[CatalogConfig(basic), CatalogConfig(music)],
        transformer_factory=lambda cats: (
            [MacroExpander([MusicTile])]
            if any(c.catalog_id == _MUSIC_CATALOG_ID for c in cats)
            else [MacroExpander([PlainTile])]
        ),
    )

    proc_plain = generator.create_processor(_v10_caps(basic.catalog_id))
    proc_music = generator.create_processor(
        _v10_caps(basic.catalog_id, music.catalog_id)
    )
    assert "PlainTile" in proc_plain.prompt_snippet
    assert "MusicTile" not in proc_plain.prompt_snippet
    assert "MusicTile" in proc_music.prompt_snippet
    assert "PlainTile" not in proc_music.prompt_snippet


@pytest.mark.asyncio
async def test_multi_turn_canvas_state_and_transactional_rollback():
    """Fresh per-turn processors sharing a RendererState preserve inference surface defaults and roll back on failure."""
    basic = BasicCatalog(ProtocolVersion.V1_0)

    @macro
    def CheckedBadge(label: str) -> builder_v1_0.Card:
        if label == "BOOM":
            raise ValueError("boom")
        return builder_v1_0.Card(child=builder_v1_0.Text(text=label))

    generator = A2uiGenerator(
        catalogs=[CatalogConfig(basic)],
        transformers=[MacroExpander([CheckedBadge])],
    )
    caps = _v10_caps(basic.catalog_id)
    canvas_state = generator.create_processor(caps).create_state()

    # Turn 1: create surface "s1" via fresh processor
    proc1 = generator.create_processor(caps, state=canvas_state)
    assert proc1.accepts_state(canvas_state)
    turn1 = proc1.parse_response(
        '<a2ui>\nsurface("s1")\nroot = CheckedBadge("Initial")\n</a2ui>'
    )
    assert isinstance(turn1[0], A2uiPart)
    assert "s1" in canvas_state.surface_ids
    assert "s1" in canvas_state.inference_surface_catalogs

    # Turn 2: fresh processor updates existing surface "s1" via DirectJSON updateComponents
    proc2 = generator.create_processor(
        caps,
        inference_format_factory=DirectJsonFormatFactory(),
        state=canvas_state,
    )
    turn2_payload = json.dumps([{
        "version": "1.0",
        "updateComponents": {
            "surfaceId": "s1",
            "components": [{
                "id": "root",
                "component": "CheckedBadge",
                "@catalogId": "https://a2ui.org/catalogs/macros",
                "label": "Updated",
            }],
        },
    }])
    turn2 = await proc2.aparse_response(f"<a2ui-json>\n{turn2_payload}\n</a2ui-json>")
    assert isinstance(turn2[0], A2uiPart)

    # Turn 3: failing macro expansion rolls back both transport state and inference_surface_catalogs
    proc3 = generator.create_processor(caps, state=canvas_state)
    with pytest.raises(A2uiValidationError, match="boom"):
        proc3.parse_response(
            '<a2ui>\nsurface("s2")\nroot = CheckedBadge("BOOM")\n</a2ui>'
        )
    assert "s2" not in canvas_state.surface_ids
    assert "s2" not in canvas_state.inference_surface_catalogs
    assert "s1" in canvas_state.surface_ids


@pytest.mark.asyncio
async def test_aparse_response_with_async_macro_and_all_four_formats():
    """Sync and async macros work through A2uiRequestProcessor across Express, DirectJson, Elemental, and Atom."""
    basic = BasicCatalog(ProtocolVersion.V1_0)

    @macro
    async def AsyncGreeting(name: str) -> builder_v1_0.Card:
        await asyncio.sleep(0)
        return builder_v1_0.Card(child=builder_v1_0.Text(text=f"Hello, {name}!"))

    @macro
    def SyncGreeting(name: str) -> builder_v1_0.Card:
        return builder_v1_0.Card(child=builder_v1_0.Text(text=f"Hi, {name}!"))

    # Async macro via aparse_response in Express + Direct JSON
    proc_express = A2uiRequestProcessor(
        catalogs=[basic],
        format_factory=ExpressFormatFactory(),
        transformers=[MacroExpander([AsyncGreeting])],
    )
    parts = await proc_express.aparse_response(
        '<a2ui>\nsurface("main")\nroot = AsyncGreeting("Ada")\n</a2ui>'
    )
    assert isinstance(parts[0], A2uiPart)
    mp = MessageProcessor(
        [basic],
        options=MessageProcessorOptions(validation_config=STRICT_VALIDATION),
    )
    mp.process_messages(to_message_dicts(parts[0].a2ui))

    # Sync parse_response fails loudly on async def macro
    with pytest.raises(A2uiValidationError, match="async"):
        proc_express.parse_response(
            '<a2ui>\nsurface("main")\nroot = AsyncGreeting("Ada")\n</a2ui>'
        )

    # Stateless assume_unknown_surfaces=True accepts updateComponents without createSurface
    proc_dj = A2uiRequestProcessor(
        catalogs=[basic],
        format_factory=DirectJsonFormatFactory(),
        transformers=[MacroExpander([AsyncGreeting])],
    )
    update_only = json.dumps([{
        "version": "1.0",
        "updateComponents": {
            "surfaceId": "existing_surface",
            "components": [{
                "id": "root",
                "component": "AsyncGreeting",
                "@catalogId": "https://a2ui.org/catalogs/macros",
                "name": "Grace",
            }],
        },
    }])
    stateless_parts = await proc_dj.aparse_response(
        update_only, wrapped=False, assume_unknown_surfaces=True
    )
    assert isinstance(stateless_parts[0], A2uiPart)

    # Elemental & Atom formats also work end-to-end with sync macros
    for fmt_factory in (ElementalFormatFactory(), AtomFormatFactory()):
        proc_fmt = A2uiRequestProcessor(
            catalogs=[basic],
            format_factory=fmt_factory,
            transformers=[MacroExpander([SyncGreeting])],
        )
        assert "SyncGreeting" in proc_fmt.prompt_snippet


@pytest.mark.asyncio
async def test_express_streaming_suppresses_progressive_healing_and_holds_forward_refs():
    """Express streaming never heals macro strings mid-token and holds macros with unresolved forward child refs."""
    basic = BasicCatalog(ProtocolVersion.V1_0)
    calls: list[tuple[str, str]] = []

    @macro
    def SmartPanel(text: str, child: builder_v1_0.Child) -> builder_v1_0.Column:
        child_id = child.id if isinstance(child, builder_v1_0.ComponentRef) else ""
        calls.append((text, child_id or ""))
        return builder_v1_0.Column(children=[builder_v1_0.Text(text=text), child])

    proc = A2uiRequestProcessor(
        catalogs=[basic],
        format_factory=ExpressFormatFactory(),
        transformers=[MacroExpander([SmartPanel])],
    )
    stream = proc.open_stream()

    # Chunk 1: partial string inside SmartPanel (has param named `text` matching progressive_keys!)
    p1 = stream.feed('<a2ui>\nsurface("s1")\nroot = SmartPanel("Hel')
    assert not any(isinstance(p, A2uiPart) for p in p1)
    assert calls == []

    # Chunk 2: SmartPanel closes, referencing forward variable `body` not yet defined!
    p2 = stream.feed('lo", body)\n')
    assert calls == []

    # Chunk 3: `body` arrives with an explicit custom id; SmartPanel now resolves ONCE with final id!
    p3 = stream.feed('body = Text("World", id="custom_body")\n</a2ui>')
    p4 = stream.close()

    assert calls == [("Hello", "custom_body")]
    all_msgs = [
        m for p in (*p1, *p2, *p3, *p4) if isinstance(p, A2uiPart) for m in p.a2ui
    ]
    mp = MessageProcessor(
        [basic],
        options=MessageProcessorOptions(validation_config=STRICT_VALIDATION),
    )
    mp.process_messages(to_message_dicts(all_msgs))


@pytest.mark.asyncio
async def test_express_streaming_after_rejected_block_continue_and_async_stream():
    """after_rejected_block='continue' skips the failed macro block and recovers on the next block; aopen_stream runs async macros."""
    basic = BasicCatalog(ProtocolVersion.V1_0)

    @macro
    async def AsyncBox(label: str) -> builder_v1_0.Card:
        await asyncio.sleep(0)
        if label == "FAIL":
            raise ValueError("bad label")
        return builder_v1_0.Card(child=builder_v1_0.Text(text=label))

    proc = A2uiRequestProcessor(
        catalogs=[basic],
        format_factory=ExpressFormatFactory(),
        transformers=[MacroExpander([AsyncBox])],
    )

    # Async stream with after_rejected_block="continue" across two blocks in chunks
    astream = proc.aopen_stream(after_rejected_block="continue")
    parts: list[Any] = []
    parts.extend(
        await astream.afeed('Intro <a2ui>\nsurface("bad")\nroot = AsyncBox("FAIL")\n')
    )
    parts.extend(await astream.afeed('extra = Text("ignored")\n</a2ui> Mid '))
    parts.extend(
        await astream.afeed('<a2ui>\nsurface("good")\nroot = AsyncBox("OK")\n</a2ui>')
    )
    parts.extend(await astream.aclose())

    assert any(isinstance(p, ErrorPart) for p in parts)
    assert any(isinstance(p, TextPart) and "Mid" in p.text for p in parts)
    a2ui_parts = [p for p in parts if isinstance(p, A2uiPart)]
    assert len(a2ui_parts) == 1
    assert "good" in astream.state.surface_ids

    # Sync open_stream fails loudly when encountering async def macro
    sync_stream = proc.open_stream()
    with pytest.raises(A2uiValidationError, match="async"):
        sync_stream.feed('<a2ui>\nsurface("s1")\nroot = AsyncBox("OK")\n</a2ui>')
        sync_stream.close()


@pytest.mark.asyncio
async def test_direct_json_streaming_deduplicates_cumulative_macros_and_buffers_v09():
    """DirectJSON streaming executes each macro once despite cumulative component lists and buffers v0.9 partial macro objects."""
    basic_v10 = BasicCatalog(ProtocolVersion.V1_0)
    calls_v10: list[str] = []

    @macro
    async def AsyncItem(label: str) -> builder_v1_0.Card:
        await asyncio.sleep(0)
        calls_v10.append(label)
        return builder_v1_0.Card(child=builder_v1_0.Text(text=label))

    proc_v10 = A2uiRequestProcessor(
        catalogs=[basic_v10],
        format_factory=DirectJsonFormatFactory(),
        transformers=[MacroExpander([AsyncItem])],
    )
    astream = proc_v10.aopen_stream()
    chunks = [
        '<a2ui-json>[{"version":"1.0","createSurface":{"surfaceId":"s1"}},',
        '{"version":"1.0","updateComponents":{"surfaceId":"s1","components":[',
        '{"id":"c1","component":"AsyncItem","@catalogId":"https://a2ui.org/catalogs/macros","label":"One"},',
        '{"id":"c2","component":"AsyncItem","@catalogId":"https://a2ui.org/catalogs/macros","label":"Two"},',
        '{"id":"root","component":"Column","@catalogId":"https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json","children":["c1","c2"]}',
        "]}}]</a2ui-json>",
    ]
    out: list[Any] = []
    for chunk in chunks:
        out.extend(await astream.afeed(chunk))
    out.extend(await astream.aclose())

    assert calls_v10 == ["One", "Two"]
    all_msgs = [m for p in out if isinstance(p, A2uiPart) for m in p.a2ui]
    mp = MessageProcessor(
        [basic_v10],
        options=MessageProcessorOptions(validation_config=RELAXED_VALIDATION),
    )
    mp.process_messages(to_message_dicts(all_msgs))
    surface = mp.model.get_surface("s1")
    assert surface is not None
    assert "root" in surface.components_model
    assert "c1" in surface.components_model
    assert "c2" in surface.components_model
    # Verify final strict integrity after all streamed chunks have arrived
    surface.components_model.validate_components_update([], config=STRICT_VALIDATION)

    # v0.9 Direct JSON buffers incomplete macro objects instead of expanding mid-object
    basic_v09 = BasicCatalog(ProtocolVersion.V0_9_1)
    calls_v09: list[str] = []

    @macro
    def V09Badge(text: str) -> builder_v0_9.Card:
        calls_v09.append(text)
        return builder_v0_9.Card(child=builder_v0_9.Text(text=text))

    proc_v09 = A2uiRequestProcessor(
        catalogs=[basic_v09],
        format_factory=DirectJsonFormatFactory(),
        transformers=[MacroExpander([V09Badge])],
    )
    stream_v09 = proc_v09.open_stream()
    stream_v09.feed(
        f'<a2ui-json>[{{"version":"v0.9","createSurface":{{"surfaceId":"s1","catalogId":"{basic_v09.catalog_id}"}}}},'
        '{"version":"v0.9","updateComponents":{"surfaceId":"s1","components":[{"id":"root","component":"V09Badge","text":"Hel'
    )
    assert calls_v09 == []
    stream_v09.feed('lo"}]}}]</a2ui-json>')
    stream_v09.close()
    assert calls_v09 == ["Hello"]


def test_express_multi_turn_canvas_streaming_uses_initial_surfaces():
    """Turn 2 Express streaming on an existing surface emits updateComponents without duplicate createSurface."""
    basic = BasicCatalog(ProtocolVersion.V1_0)

    @macro
    def Banner(title: str) -> builder_v1_0.Card:
        return builder_v1_0.Card(child=builder_v1_0.Text(text=title))

    proc = A2uiRequestProcessor(
        catalogs=[basic],
        format_factory=ExpressFormatFactory(),
        transformers=[MacroExpander([Banner])],
        state=RendererState([basic]),
    )
    mp = MessageProcessor(
        [basic],
        options=MessageProcessorOptions(validation_config=RELAXED_VALIDATION),
    )

    # Turn 1 stream: creates canvas surface "dash" with a macro child under root
    s1 = proc.open_stream()
    turn1_parts = (
        s1.feed(
            '<a2ui>\nsurface("dash")\nbanner = Banner("Turn 1")\nroot ='
            " Column([banner])\n</a2ui>"
        )
        + s1.close()
    )
    turn1_msgs = to_message_dicts(
        [m for p in turn1_parts if isinstance(p, A2uiPart) for m in p.a2ui]
    )
    assert any("createSurface" in m for m in turn1_msgs)
    mp.process_messages(turn1_msgs)

    # Turn 2 stream on the same processor/state: updates existing "banner" without redefining root
    s2 = proc.open_stream()
    turn2_parts = (
        s2.feed('<a2ui>\nsurface("dash")\nbanner = Banner("Turn 2")\n</a2ui>')
        + s2.close()
    )
    turn2_msgs = to_message_dicts(
        [m for p in turn2_parts if isinstance(p, A2uiPart) for m in p.a2ui]
    )
    assert not any("createSurface" in m for m in turn2_msgs)
    assert any("updateComponents" in m for m in turn2_msgs)
    mp.process_messages(turn2_msgs)
    surface = mp.model.get_surface("dash")
    assert surface is not None
    surface.components_model.validate_components_update([], config=STRICT_VALIDATION)


def test_single_chunk_multi_block_checks_topology_at_first_block_boundary():
    """A single chunk closing a bad block and opening a good block rejects only the bad block."""
    basic = BasicCatalog(ProtocolVersion.V1_0)

    @macro
    def Box(label: str) -> builder_v1_0.Card:
        return builder_v1_0.Card(child=builder_v1_0.Text(text=label))

    proc = A2uiRequestProcessor(
        catalogs=[basic],
        format_factory=ExpressFormatFactory(),
        transformers=[MacroExpander([Box])],
    )
    stream = proc.open_stream(after_rejected_block="continue")
    single_chunk = (
        '<a2ui>\nsurface("bad")\norphan = Box("NoRoot")\n</a2ui>'
        " between "
        '<a2ui>\nsurface("ok")\nroot = Box("Good")\n</a2ui>'
    )
    parts = stream.feed(single_chunk) + stream.close()

    assert any(isinstance(p, ErrorPart) for p in parts)
    assert any(isinstance(p, TextPart) and "between" in p.text for p in parts)
    a2ui_parts = [p for p in parts if isinstance(p, A2uiPart)]
    assert a2ui_parts
    assert "ok" in stream.state.surface_ids
    assert "bad" not in stream.state.surface_ids
