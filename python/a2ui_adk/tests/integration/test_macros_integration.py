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

"""End-to-end ADK + A2A integration tests for multi-catalog macros, async retries, streaming, and RPC."""

from __future__ import annotations

import asyncio
from typing import Any, Literal
from unittest.mock import MagicMock

from a2a.server.agent_execution import RequestContext
from a2a.server.events.event_queue import EventQueue
from a2a.types import Message, TaskStatusUpdateEvent

try:
    from a2a.types import MessageSendParams
except ImportError:  # a2a-sdk 1.x
    MessageSendParams = None  # type: ignore[misc,assignment]
from google.adk.a2a.executor.a2a_agent_executor import A2aAgentExecutor
from google.adk.a2a.executor.config import A2aAgentExecutorConfig
from google.adk.agents.llm_agent import LlmAgent
from google.adk.events.event import Event
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types as genai_types
import pytest

from a2ui.a2a import create_a2ui_part, get_a2ui_messages, is_a2ui_part
from a2ui.adk import (
    A2uiEventConverter,
    A2uiInstruction,
    A2uiPartConverter,
    SendA2uiToClientToolset,
    a2ui_rpc_callback,
)
from a2ui.builder import v1_0 as builder_v1_0
from a2ui.constants import A2UI_TOOL_ERROR_KEY, A2UI_TOOL_NAME, A2UI_VALIDATED_JSON_KEY
from a2ui.core import (
    AgentFunction,
    Catalog,
    MessageProcessor,
    MessageProcessorOptions,
    RELAXED_VALIDATION,
    STRICT_VALIDATION,
)
from a2ui.core.basic_catalog import BasicCatalog
from a2ui.core.schema import ProtocolVersion, v1_0 as schema_v1_0
from a2ui.processor import A2uiGenerator, CatalogConfig
from a2ui.transformers.macros import MacroExpander, macro
from a2ui.utils import RendererState

from ..a2a_test_helpers import (
    IS_A2A_V1,
    data_part_dict,
    make_text_part,
    user_role,
)
from .scripted_llm import ScriptedLlm, make_function_call_response, make_text_response

_APP = "macro_integration_app"
_USER = "macro_integration_user"
_MUSIC_CATALOG_ID = "https://example.com/catalogs/music/v1/catalog.json"
_PAYLOAD_ARG = SendA2uiToClientToolset._SendA2uiJsonToClientTool.A2UI_PAYLOAD_ARG_NAME


def _make_music_catalog(
    *, agent_functions: list[AgentFunction] | None = None
) -> Catalog:
    schema: dict[str, Any] = {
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
    }
    cat = Catalog.from_json(schema, protocol_version=ProtocolVersion.V1_0)
    if agent_functions:
        return cat.copy_with(agent_functions=agent_functions)
    return cat


class _VinylCover(builder_v1_0.ComponentBuilderNode, catalog_id=_MUSIC_CATALOG_ID):
    component: Literal["VinylCover"] = "VinylCover"
    album: str


def _v10_caps(*catalog_ids: str) -> schema_v1_0.A2uiRendererCapabilities:
    return schema_v1_0.A2uiRendererCapabilities(
        v1_0=schema_v1_0.V10Capabilities(supported_catalog_ids=list(catalog_ids))
    )


def _make_a2a_request_context(
    parts: list[Any], *, message_id: str = "msg-1"
) -> RequestContext:
    message = Message(
        message_id=message_id,
        role=user_role(),
        parts=parts,
    )
    if MessageSendParams is not None:
        return RequestContext(request=MessageSendParams(message=message))
    from a2a.server.context import ServerCallContext
    from a2a.types import SendMessageRequest

    return RequestContext(
        call_context=ServerCallContext(),
        request=SendMessageRequest(message=message),
    )


async def _drain_queue(event_queue: EventQueue) -> list[Any]:
    events: list[Any] = []
    while not event_queue.queue.empty():
        if IS_A2A_V1:
            events.append(await event_queue.dequeue_event())
        else:
            events.append(await event_queue.dequeue_event(no_wait=True))
    return events


@pytest.mark.asyncio
async def test_adk_toolset_async_macro_hiding_mode_and_self_correction_retry():
    """SendA2uiToClientToolset executes async def macros in hiding mode and surfaces on_error='raise' for LLM self-correction."""
    basic = BasicCatalog(ProtocolVersion.V1_0)
    music = _make_music_catalog()

    @macro
    async def AlbumCard(album: str) -> builder_v1_0.Card:
        await asyncio.sleep(0)
        if album == "INVALID":
            raise ValueError("Album cannot be INVALID")
        return builder_v1_0.Card(
            child=builder_v1_0.Column(
                children=[
                    builder_v1_0.Text(text=album),
                    _VinylCover(album=album),
                ]
            )
        )

    generator = A2uiGenerator(
        catalogs=[CatalogConfig(basic), CatalogConfig(music)],
        transformers=[
            MacroExpander(
                [AlbumCard],
                passthrough_components=[],
                passthrough_functions=[],
            )
        ],
    )
    processor = generator.create_processor(
        _v10_caps(basic.catalog_id, music.catalog_id)
    )
    toolset = SendA2uiToClientToolset(a2ui_enabled=True, a2ui_processor=processor)

    # First call triggers async macro ValueError -> returned as tool error for LLM retry;
    # second call succeeds and returns lowered multi-catalog primitives.
    llm = ScriptedLlm(
        responses=[
            make_function_call_response(
                A2UI_TOOL_NAME,
                {_PAYLOAD_ARG: 'surface("s1")\nroot = AlbumCard("INVALID")'},
            ),
            make_function_call_response(
                A2UI_TOOL_NAME,
                {_PAYLOAD_ARG: 'surface("s1")\nroot = AlbumCard("Kind of Blue")'},
            ),
        ]
    )
    agent = LlmAgent(
        name="music_agent",
        model=llm,
        instruction="Build album cards using the available A2UI tool.",
        tools=[toolset],
    )
    runner = InMemoryRunner(agent=agent, app_name=_APP)
    executor = A2aAgentExecutor(
        runner=runner,
        config=A2aAgentExecutorConfig(
            event_converter=A2uiEventConverter(a2ui_processor=processor)
        ),
    )

    queue = EventQueue()
    await executor.execute(
        _make_a2a_request_context([make_text_part("Show Kind of Blue")]), queue
    )
    events = await _drain_queue(queue)

    # LLM was invoked twice (initial failure + self-corrected retry) and received compacted macro prompt
    assert len(llm.requests) == 2
    sys_inst = str(llm.requests[0].config.system_instruction)
    assert "AlbumCard(" in sys_inst
    assert "VinylCover(" not in sys_inst

    # Delivered A2A DataParts contain lowered Card/Column/Text/VinylCover (no AlbumCard!)
    a2ui_messages: list[dict[str, Any]] = []
    for ev in events:
        if isinstance(ev, TaskStatusUpdateEvent) and ev.status.message:
            for part in ev.status.message.parts:
                if is_a2ui_part(part):
                    a2ui_messages.append(data_part_dict(part))
    assert a2ui_messages
    assert not any(
        comp.get("component") == "AlbumCard"
        for msg in a2ui_messages
        for body in msg.values()
        if isinstance(body, dict)
        for comp in body.get("components", [])
    )

    mp = MessageProcessor(
        [basic, music],
        options=MessageProcessorOptions(validation_config=STRICT_VALIDATION),
    )
    mp.process_messages(a2ui_messages)


@pytest.mark.asyncio
async def test_adk_text_based_instruction_part_converter_and_streaming_with_macros():
    """A2uiInstruction, A2uiPartConverter, and A2uiEventConverter streaming lower sync macros across canvas turns."""
    basic = BasicCatalog(ProtocolVersion.V1_0)

    @macro
    def MetricTile(label: str, value: str) -> builder_v1_0.Card:
        return builder_v1_0.Card(
            child=builder_v1_0.Column(
                children=[
                    builder_v1_0.Text(text=label),
                    builder_v1_0.Text(text=value),
                ]
            )
        )

    state = RendererState([basic])
    generator = A2uiGenerator(
        catalogs=[CatalogConfig(basic)],
        transformers=[MacroExpander([MetricTile])],
    )
    processor = generator.create_processor(_v10_caps(basic.catalog_id), state=state)

    # 1. A2uiInstruction injects macro prompt without crashing on braces
    inst = A2uiInstruction("You show metrics.", a2ui_processor=processor)
    llm = ScriptedLlm(
        responses=[
            make_text_response(
                'Here is the metric:\n<a2ui>\nsurface("dash")\n'
                'tile = MetricTile("Latency", "12ms")\n'
                "root = Column([tile])\n</a2ui>"
            )
        ]
    )
    agent = LlmAgent(name="metric_agent", model=llm, instruction=inst)
    runner = InMemoryRunner(agent=agent, app_name=_APP)
    session = await runner.session_service.create_session(app_name=_APP, user_id=_USER)
    adk_events: list[Event] = []
    async for ev in runner.run_async(
        user_id=_USER,
        session_id=session.id,
        new_message=genai_types.Content(
            role="user", parts=[genai_types.Part(text="Show latency")]
        ),
    ):
        adk_events.append(ev)

    assert "MetricTile(" in str(llm.requests[0].config.system_instruction)

    # Non-streaming A2uiPartConverter lowers MetricTile through processor.parse_response
    converter = A2uiPartConverter(processor)
    text_parts = [
        part
        for ev in adk_events
        if ev.content and ev.content.parts
        for part in ev.content.parts
        if part.text
    ]
    assert len(text_parts) == 1
    a2a_parts = converter.convert(text_parts[0])
    turn1_msgs = get_a2ui_messages(a2a_parts)
    assert turn1_msgs
    mp = MessageProcessor(
        [basic],
        options=MessageProcessorOptions(validation_config=RELAXED_VALIDATION),
    )
    mp.process_messages(turn1_msgs)
    assert "dash" in state.surface_ids

    # 2. Streaming A2uiEventConverter updates existing "dash" surface in Turn 2 via processor.open_stream()
    event_converter = A2uiEventConverter(a2ui_processor=lambda _ctx: processor)
    inv_ctx = MagicMock()
    inv_ctx.invocation_id = "inv-stream-2"
    inv_ctx.session = MagicMock()
    inv_ctx.session.id = session.id
    inv_ctx.session.state = {}

    chunks = [
        "Updating: ",
        '<a2ui>\nsurface("dash")\n',
        'tile = MetricTile("Latency", "9ms")\n',
        "</a2ui>",
    ]
    streamed_msgs: list[dict[str, Any]] = []
    for chunk in chunks:
        partial_ev = Event(
            author="metric_agent",
            partial=True,
            content=genai_types.Content(
                role="model", parts=[genai_types.Part(text=chunk)]
            ),
        )
        for a2a_ev in event_converter(
            partial_ev, inv_ctx, task_id="task-1", context_id="ctx-1"
        ):
            if isinstance(a2a_ev, TaskStatusUpdateEvent) and a2a_ev.status.message:
                streamed_msgs.extend(get_a2ui_messages(a2a_ev.status.message.parts))

    final_ev = Event(
        author="metric_agent",
        partial=False,
        content=genai_types.Content(
            role="model", parts=[genai_types.Part(text="".join(chunks))]
        ),
    )
    for a2a_ev in event_converter(
        final_ev, inv_ctx, task_id="task-1", context_id="ctx-1"
    ):
        if isinstance(a2a_ev, TaskStatusUpdateEvent) and a2a_ev.status.message:
            streamed_msgs.extend(get_a2ui_messages(a2a_ev.status.message.parts))

    assert streamed_msgs
    assert not any("createSurface" in m for m in streamed_msgs)
    mp.process_messages(streamed_msgs)
    surface = mp.model.get_surface("dash")
    assert surface is not None
    surface.components_model.validate_components_update([], config=STRICT_VALIDATION)


@pytest.mark.asyncio
async def test_adk_rpc_callback_uses_active_transport_catalogs_under_exclusive_macro_hiding():
    """a2ui_rpc_callback answers callAgentFunction using active_catalogs even when macros hide all base components/functions."""
    basic = BasicCatalog(ProtocolVersion.V1_0)

    async def _lookup_album(args: dict[str, Any]) -> str:
        return f"Album #{args['id']}: Kind of Blue"

    music = _make_music_catalog(
        agent_functions=[
            AgentFunction(
                "lookupAlbum",
                handler=_lookup_album,
                return_type="string",
                schema={
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                    "additionalProperties": False,
                },
            )
        ]
    )

    @macro
    def AlbumCard(album: str) -> builder_v1_0.Card:
        return builder_v1_0.Card(child=_VinylCover(album=album))

    generator = A2uiGenerator(
        catalogs=[CatalogConfig(basic), CatalogConfig(music)],
        transformers=[
            MacroExpander(
                [AlbumCard],
                passthrough_components=[],
                passthrough_functions=[],
            )
        ],
    )
    processor = generator.create_processor(
        _v10_caps(basic.catalog_id, music.catalog_id)
    )
    # Inference catalogs contain ONLY the macro catalog, while active_catalogs retain music + lookupAlbum
    assert [c.catalog_id for c in processor.inference_catalogs] == [
        "https://a2ui.org/catalogs/macros"
    ]

    llm = ScriptedLlm(responses=[make_text_response("LLM should not run for RPC")])
    agent = LlmAgent(
        name="rpc_macro_agent",
        model=llm,
        instruction=A2uiInstruction("Music agent.", a2ui_processor=processor),
        before_agent_callback=a2ui_rpc_callback(
            catalogs=lambda _ctx: processor.active_catalogs
        ),
    )
    runner = InMemoryRunner(agent=agent, app_name=_APP)
    executor = A2aAgentExecutor(
        runner=runner,
        config=A2aAgentExecutorConfig(
            event_converter=A2uiEventConverter(a2ui_processor=processor)
        ),
    )

    call_msg = {
        "version": "1.0",
        "callAgentFunction": {
            "surfaceId": "s1",
            "functionCallId": "fc-1",
            "callFunction": {
                "@call": "lookupAlbum",
                "catalogId": _MUSIC_CATALOG_ID,
                "args": {"id": "42"},
            },
        },
    }
    queue = EventQueue()
    await executor.execute(
        _make_a2a_request_context([create_a2ui_part(call_msg)]), queue
    )
    events = await _drain_queue(queue)

    # RPC answered deterministically without calling the LLM
    assert len(llm.requests) == 0
    replies = [
        msg
        for ev in events
        if isinstance(ev, TaskStatusUpdateEvent) and ev.status.message
        for msg in get_a2ui_messages(ev.status.message.parts)
        if "agentFunctionResponse" in msg
    ]
    assert len(replies) == 1
    assert replies[0]["agentFunctionResponse"]["functionCallId"] == "fc-1"
    assert replies[0]["agentFunctionResponse"]["value"] == "Album #42: Kind of Blue"
