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

"""Internal streaming adapters wiring transformer pipelines into response streams."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any, Generic, Literal, TypeVar, cast

from a2ui.catalog_transformers import BoundCatalogMessageTransformer
from a2ui.core import A2uiError
from a2ui.core.schema import AgentToRendererMessage
from a2ui.inference_formats.direct_json import DirectJsonParser
from a2ui.inference_formats.direct_json.response_stream import (
    DirectJsonResponseStream,
)
from a2ui.inference_formats.express import ExpressParser
from a2ui.inference_formats.express.response_stream import ExpressResponseStream
from a2ui.parser import (
    A2uiPart,
    AsyncResponseStream,
    ErrorPart,
    Parser,
    ResponseStream,
    StreamPart,
    to_message_dicts,
)
from a2ui.utils import RendererState
from a2ui.utils.renderer_state import create_stateless_state

PartT = TypeVar("PartT", bound=StreamPart, covariant=True)

_COMPONENT_BODY_KEYS = ("createSurface", "updateComponents", "surfaceUpdate")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def _filter_surface_catalog_ids(
    catalogs: Sequence[Any],
    surface_catalog_ids: Mapping[str, str | None],
) -> dict[str, str | None]:
    known_ids = {c.catalog_id for c in catalogs}
    return {
        sid: cid
        for sid, cid in surface_catalog_ids.items()
        if cid is None or cid in known_ids
    }


def _update_local_surface_catalogs(
    surface_catalogs: dict[str, str | None],
    messages: Sequence[AgentToRendererMessage],
) -> None:
    for msg in messages:
        msg_dict = to_message_dicts(msg)[0]
        cs = msg_dict.get("createSurface")
        if isinstance(cs, Mapping):
            sid = cs.get("surfaceId")
            if isinstance(sid, str):
                raw_cid = cs.get("catalogId")
                surface_catalogs[sid] = (
                    raw_cid if isinstance(raw_cid, str) and raw_cid else None
                )
        ds = msg_dict.get("deleteSurface")
        if isinstance(ds, Mapping):
            sid = ds.get("surfaceId")
            if isinstance(sid, str):
                surface_catalogs.pop(sid, None)


def _open_inference_stream(
    parser: Parser,
    *,
    wrapped: bool,
    transport_state: RendererState,
    bound_pipeline: BoundCatalogMessageTransformer,
    after_rejected_block: Literal["end", "continue"],
) -> ResponseStream[StreamPart]:
    """Opens the format's inner stream on an assumed-surface inference state."""
    inference_catalogs = bound_pipeline.inference_catalogs
    inference_state = create_stateless_state(
        inference_catalogs,
        surface_catalog_ids=_filter_surface_catalog_ids(
            inference_catalogs, transport_state.inference_surface_catalogs
        ),
    )
    if isinstance(parser, ExpressParser):
        return ExpressResponseStream(
            parser,
            wrapped=wrapped,
            state=inference_state,
            progressive_keys=parser.progressive_keys,
            after_rejected_block=after_rejected_block,
            non_progressive_components=bound_pipeline.streaming_held_components,
            initial_surfaces=transport_state.surface_ids,
        )
    if isinstance(parser, DirectJsonParser):
        return DirectJsonResponseStream(
            parser,
            wrapped=wrapped,
            state=inference_state,
            after_rejected_block=after_rejected_block,
            force_buffer_components=bound_pipeline.has_message_transforms,
        )
    return parser.open_stream(
        wrapped=wrapped,
        state=inference_state,
        after_rejected_block=after_rejected_block,
    )


class SyncToAsyncResponseStream(AsyncResponseStream[PartT], Generic[PartT]):
    """Adapts a synchronous ``ResponseStream`` into an ``AsyncResponseStream``."""

    def __init__(self, inner: ResponseStream[PartT]) -> None:
        self._inner = inner

    @property
    def state(self) -> RendererState:
        return self._inner.state

    @property
    def is_in_block(self) -> bool:
        return self._inner.is_in_block

    async def afeed(self, chunk: str) -> list[PartT]:
        return self._inner.feed(chunk)

    async def aclose(self) -> list[PartT]:
        return self._inner.close()


class _StreamLoweringState:
    """Shared per-stream state for sync and async transforming streams."""

    def __init__(
        self,
        *,
        inner: ResponseStream[StreamPart],
        transport_state: RendererState,
        bound_pipeline: BoundCatalogMessageTransformer,
        after_rejected_block: Literal["end", "continue"],
    ) -> None:
        self.inner = inner
        self.transport_state = transport_state
        self.bound_pipeline = bound_pipeline
        self.continues = after_rejected_block == "continue"
        self.closed = False
        self.block_rejected = False
        self.block_touched: dict[str, None] = {}
        self.component_cache: dict[tuple[str | None, str], str] = {}
        self.surface_catalogs: dict[str, str | None] = dict(
            transport_state.inference_surface_catalogs
        )

    def reset_block(self) -> None:
        self.block_rejected = False
        self.block_touched = {}
        self.component_cache = {}

    def reject_inner_block(self) -> None:
        reject_fn = getattr(self.inner, "_reject_open_block", None)
        if callable(reject_fn):
            reject_fn()

    def close_indices(self) -> list[int]:
        raw = getattr(self.inner, "_block_close_indices", None)
        return list(raw) if isinstance(raw, list) else []

    def filter_uncached_messages(
        self, messages: Sequence[AgentToRendererMessage]
    ) -> tuple[list[AgentToRendererMessage], list[tuple[tuple[str | None, str], str]]]:
        """Filters out unchanged components from cumulative stream re-emissions."""
        filtered: list[AgentToRendererMessage] = []
        pending_cache: list[tuple[tuple[str | None, str], str]] = []
        for msg in messages:
            msg_dict = to_message_dicts(msg)[0]
            body_key = next(
                (
                    k
                    for k in _COMPONENT_BODY_KEYS
                    if k in msg_dict and isinstance(msg_dict[k], dict)
                ),
                None,
            )
            if body_key is None:
                filtered.append(msg)
                continue
            body = msg_dict[body_key]
            raw_comps = body.get("components")
            if not isinstance(raw_comps, list) or not raw_comps:
                filtered.append(msg)
                continue
            sid = body.get("surfaceId")
            surface_key = sid if isinstance(sid, str) else None
            uncached: list[Any] = []
            for comp in raw_comps:
                comp_id = comp.get("id") if isinstance(comp, Mapping) else None
                if isinstance(comp_id, str):
                    cache_key = (surface_key, comp_id)
                    sig = _canonical_json(comp)
                    if self.component_cache.get(cache_key) == sig:
                        continue
                    pending_cache.append((cache_key, sig))
                uncached.append(comp)
            if not uncached:
                if body_key == "createSurface":
                    new_body = {k: v for k, v in body.items() if k != "components"}
                    filtered.append(
                        type(msg).model_validate({**msg_dict, body_key: new_body})
                    )
                continue
            if len(uncached) == len(raw_comps):
                filtered.append(msg)
            else:
                new_body = {**body, "components": uncached}
                filtered.append(
                    type(msg).model_validate({**msg_dict, body_key: new_body})
                )
        return filtered, pending_cache

    def commit_lowered(
        self,
        raw_messages: Sequence[AgentToRendererMessage],
        lowered: list[AgentToRendererMessage],
        pending_cache: Sequence[tuple[tuple[str | None, str], str]],
    ) -> list[AgentToRendererMessage]:
        """Applies lowered messages to ``transport_state`` and updates caches."""
        with self.transport_state.transaction():
            self.transport_state.record_inference_surface_catalogs(raw_messages)
            touched = self.transport_state.apply(lowered)
        self.block_touched.update(dict.fromkeys(touched))
        _update_local_surface_catalogs(self.surface_catalogs, raw_messages)
        for cache_key, sig in pending_cache:
            self.component_cache[cache_key] = sig
        return lowered

    def finish_block_boundary(self, out: list[StreamPart]) -> None:
        """Runs topology verification on ``transport_state`` at a block close."""
        if self.block_rejected:
            self.reset_block()
            return
        try:
            if self.block_touched:
                self.transport_state.check_topology(self.block_touched)
        except A2uiError as exc:
            if not self.continues:
                self.fail(exc, out)
                raise
            out.append(ErrorPart(error=exc))
            self.transport_state.mark_checked(self.block_touched)
        self.reset_block()

    def handle_block_error(self, exc: A2uiError, out: list[StreamPart]) -> None:
        if not self.continues:
            self.fail(exc, out)
            raise exc
        out.append(ErrorPart(error=exc))
        self.transport_state.mark_checked(self.block_touched)
        self.block_rejected = True
        self.reject_inner_block()

    def fail(self, error: BaseException, emitted: list[StreamPart]) -> None:
        self.closed = True
        self.transport_state.mark_checked(self.block_touched)
        self.reset_block()
        if isinstance(error, A2uiError):
            setattr(
                error,
                "partial_results",
                [p for p in emitted if not isinstance(p, ErrorPart)],
            )


class TransformingResponseStream(ResponseStream[PartT], Generic[PartT]):
    """Synchronous response stream applying a bound transformer pipeline before transport validation."""

    def __init__(
        self,
        parser: Parser,
        *,
        wrapped: bool,
        transport_state: RendererState,
        bound_pipeline: BoundCatalogMessageTransformer,
        after_rejected_block: Literal["end", "continue"] = "end",
    ) -> None:
        inner = _open_inference_stream(
            parser,
            wrapped=wrapped,
            transport_state=transport_state,
            bound_pipeline=bound_pipeline,
            after_rejected_block=after_rejected_block,
        )
        self._core = _StreamLoweringState(
            inner=inner,
            transport_state=transport_state,
            bound_pipeline=bound_pipeline,
            after_rejected_block=after_rejected_block,
        )

    @property
    def state(self) -> RendererState:
        return self._core.transport_state

    @property
    def is_in_block(self) -> bool:
        return not self._core.closed and self._core.inner.is_in_block

    def _process_raw_parts(
        self,
        raw_parts: Sequence[StreamPart],
        close_indices: Sequence[int],
        out: list[StreamPart],
    ) -> None:
        close_counts: dict[int, int] = {}
        for idx in close_indices:
            close_counts[idx] = close_counts.get(idx, 0) + 1

        for pos, part in enumerate(raw_parts):
            for _ in range(close_counts.get(pos, 0)):
                self._core.finish_block_boundary(out)

            if isinstance(part, ErrorPart):
                if not self._core.block_rejected:
                    out.append(part)
                    self._core.transport_state.mark_checked(self._core.block_touched)
                    self._core.block_rejected = True
                continue

            if isinstance(part, A2uiPart):
                if self._core.block_rejected:
                    continue
                filtered, pending_cache = self._core.filter_uncached_messages(part.a2ui)
                if not filtered:
                    continue
                try:
                    lowered = self._core.bound_pipeline.transform_to_transport(
                        filtered,
                        surface_catalogs=dict(self._core.surface_catalogs),
                    )
                    committed = self._core.commit_lowered(
                        filtered, lowered, pending_cache
                    )
                except A2uiError as exc:
                    self._core.handle_block_error(exc, out)
                    continue
                if committed:
                    out.append(A2uiPart(a2ui=committed))
                continue

            out.append(part)

        for _ in range(close_counts.get(len(raw_parts), 0)):
            self._core.finish_block_boundary(out)

    def feed(self, chunk: str) -> list[PartT]:
        if self._core.closed:
            raise ValueError("The response stream is closed.")
        out: list[StreamPart] = []
        try:
            raw_parts = self._core.inner.feed(chunk)
        except BaseException as exc:
            partial = getattr(exc, "partial_results", None)
            if isinstance(partial, list) and partial:
                try:
                    self._process_raw_parts(partial, (), out)
                except BaseException:
                    pass
            self._core.fail(exc, out)
            raise
        self._process_raw_parts(raw_parts, self._core.close_indices(), out)
        return cast("list[PartT]", out)

    def close(self) -> list[PartT]:
        if self._core.closed:
            return []
        out: list[StreamPart] = []
        try:
            raw_parts = self._core.inner.close()
        except BaseException as exc:
            partial = getattr(exc, "partial_results", None)
            if isinstance(partial, list) and partial:
                try:
                    self._process_raw_parts(partial, (), out)
                except BaseException:
                    pass
            self._core.fail(exc, out)
            raise
        try:
            self._process_raw_parts(raw_parts, self._core.close_indices(), out)
        finally:
            self._core.closed = True
            if self._core.block_touched:
                self._core.transport_state.mark_checked(self._core.block_touched)
                self._core.reset_block()
        return cast("list[PartT]", out)


class AsyncTransformingResponseStream(AsyncResponseStream[PartT], Generic[PartT]):
    """Asynchronous response stream supporting async message transformers (such as async macros)."""

    def __init__(
        self,
        parser: Parser,
        *,
        wrapped: bool,
        transport_state: RendererState,
        bound_pipeline: BoundCatalogMessageTransformer,
        after_rejected_block: Literal["end", "continue"] = "end",
    ) -> None:
        inner = _open_inference_stream(
            parser,
            wrapped=wrapped,
            transport_state=transport_state,
            bound_pipeline=bound_pipeline,
            after_rejected_block=after_rejected_block,
        )
        self._core = _StreamLoweringState(
            inner=inner,
            transport_state=transport_state,
            bound_pipeline=bound_pipeline,
            after_rejected_block=after_rejected_block,
        )

    @property
    def state(self) -> RendererState:
        return self._core.transport_state

    @property
    def is_in_block(self) -> bool:
        return not self._core.closed and self._core.inner.is_in_block

    async def _aprocess_raw_parts(
        self,
        raw_parts: Sequence[StreamPart],
        close_indices: Sequence[int],
        out: list[StreamPart],
    ) -> None:
        close_counts: dict[int, int] = {}
        for idx in close_indices:
            close_counts[idx] = close_counts.get(idx, 0) + 1

        for pos, part in enumerate(raw_parts):
            for _ in range(close_counts.get(pos, 0)):
                self._core.finish_block_boundary(out)

            if isinstance(part, ErrorPart):
                if not self._core.block_rejected:
                    out.append(part)
                    self._core.transport_state.mark_checked(self._core.block_touched)
                    self._core.block_rejected = True
                continue

            if isinstance(part, A2uiPart):
                if self._core.block_rejected:
                    continue
                filtered, pending_cache = self._core.filter_uncached_messages(part.a2ui)
                if not filtered:
                    continue
                try:
                    lowered = await self._core.bound_pipeline.atransform_to_transport(
                        filtered,
                        surface_catalogs=dict(self._core.surface_catalogs),
                    )
                    committed = self._core.commit_lowered(
                        filtered, lowered, pending_cache
                    )
                except A2uiError as exc:
                    self._core.handle_block_error(exc, out)
                    continue
                if committed:
                    out.append(A2uiPart(a2ui=committed))
                continue

            out.append(part)

        for _ in range(close_counts.get(len(raw_parts), 0)):
            self._core.finish_block_boundary(out)

    async def afeed(self, chunk: str) -> list[PartT]:
        if self._core.closed:
            raise ValueError("The response stream is closed.")
        out: list[StreamPart] = []
        try:
            raw_parts = self._core.inner.feed(chunk)
        except BaseException as exc:
            partial = getattr(exc, "partial_results", None)
            if isinstance(partial, list) and partial:
                try:
                    await self._aprocess_raw_parts(partial, (), out)
                except BaseException:
                    pass
            self._core.fail(exc, out)
            raise
        await self._aprocess_raw_parts(raw_parts, self._core.close_indices(), out)
        return cast("list[PartT]", out)

    async def aclose(self) -> list[PartT]:
        if self._core.closed:
            return []
        out: list[StreamPart] = []
        try:
            raw_parts = self._core.inner.close()
        except BaseException as exc:
            partial = getattr(exc, "partial_results", None)
            if isinstance(partial, list) and partial:
                try:
                    await self._aprocess_raw_parts(partial, (), out)
                except BaseException:
                    pass
            self._core.fail(exc, out)
            raise
        try:
            await self._aprocess_raw_parts(raw_parts, self._core.close_indices(), out)
        finally:
            self._core.closed = True
            if self._core.block_touched:
                self._core.transport_state.mark_checked(self._core.block_touched)
                self._core.reset_block()
        return cast("list[PartT]", out)
