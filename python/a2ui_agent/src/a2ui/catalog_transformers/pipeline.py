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

"""Composable pipeline chaining catalog and message transformers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias

from a2ui.core import CatalogApi
from a2ui.core.schema import AgentToRendererMessage

from .base import (
    BoundCatalogMessageTransformer,
    CatalogMessageTransformer,
    CatalogTransformer,
    MessageTransformer,
)

__all__ = [
    "TransformerPipeline",
]

TransformerStage: TypeAlias = CatalogTransformer | MessageTransformer


class _BoundTransformerPipeline(BoundCatalogMessageTransformer):
    """Immutable session-bound execution plan created by ``TransformerPipeline.bind``."""

    def __init__(
        self,
        *,
        transport_catalogs: Sequence[CatalogApi],
        inference_catalogs: Sequence[CatalogApi],
        message_stages: Sequence[MessageTransformer],
    ) -> None:
        self._transport_catalogs = tuple(transport_catalogs)
        self._inference_catalogs = tuple(inference_catalogs)
        self._message_stages = tuple(message_stages)
        held: set[str] = set()
        has_transforms = False
        for stage in self._message_stages:
            if isinstance(stage, BoundCatalogMessageTransformer):
                held.update(stage.streaming_held_components)
                if stage.has_message_transforms:
                    has_transforms = True
            else:
                has_transforms = True
        self._streaming_held = frozenset(held)
        self._has_message_transforms = has_transforms

    @property
    def transport_catalogs(self) -> list[CatalogApi]:
        return list(self._transport_catalogs)

    @property
    def inference_catalogs(self) -> list[CatalogApi]:
        return list(self._inference_catalogs)

    @property
    def has_message_transforms(self) -> bool:
        return self._has_message_transforms

    @property
    def streaming_held_components(self) -> frozenset[str]:
        return self._streaming_held

    def transform_to_transport(
        self,
        messages: Sequence[AgentToRendererMessage],
        *,
        surface_catalogs: Mapping[str, str | None] | None = None,
    ) -> list[AgentToRendererMessage]:
        current = list(messages)
        for stage in reversed(self._message_stages):
            current = stage.transform_to_transport(
                current, surface_catalogs=surface_catalogs
            )
        return current

    async def atransform_to_transport(
        self,
        messages: Sequence[AgentToRendererMessage],
        *,
        surface_catalogs: Mapping[str, str | None] | None = None,
    ) -> list[AgentToRendererMessage]:
        current = list(messages)
        for stage in reversed(self._message_stages):
            current = await stage.atransform_to_transport(
                current, surface_catalogs=surface_catalogs
            )
        return current

    def transform_to_inference(
        self, messages: Sequence[AgentToRendererMessage]
    ) -> list[AgentToRendererMessage]:
        current = list(messages)
        for stage in self._message_stages:
            current = stage.transform_to_inference(current)
        return current

    async def atransform_to_inference(
        self, messages: Sequence[AgentToRendererMessage]
    ) -> list[AgentToRendererMessage]:
        current = list(messages)
        for stage in self._message_stages:
            current = await stage.atransform_to_inference(current)
        return current


class TransformerPipeline(CatalogMessageTransformer):
    """Ordered composition of catalog and message transformers.

    - ``transform_catalogs`` runs every ``CatalogTransformer`` stage in forward
      order (from transport catalogs toward inference catalogs).
    - ``transform_to_transport`` / ``atransform_to_transport`` run every
      ``MessageTransformer`` stage in **reverse** order (lowering inference
      messages back down to transport).
    - ``transform_to_inference`` / ``atransform_to_inference`` run every
      ``MessageTransformer`` stage in **forward** order.
    - ``bind(transport_catalogs)`` binds each stage against the unpruned
      negotiated ``transport_catalogs`` while threading the progressively
      transformed ``current_catalogs`` forward.
    """

    def __init__(self, transformers: Sequence[TransformerStage]) -> None:
        flattened: list[TransformerStage] = []
        for stage in transformers:
            if isinstance(stage, TransformerPipeline):
                flattened.extend(stage.transformers)
            elif isinstance(stage, (CatalogTransformer, MessageTransformer)):
                flattened.append(stage)
            else:
                raise TypeError(
                    "Pipeline stages must be CatalogTransformer or MessageTransformer"
                    f" instances, got {type(stage).__name__}."
                )
        self._transformers: tuple[TransformerStage, ...] = tuple(flattened)

    @property
    def transformers(self) -> tuple[TransformerStage, ...]:
        """The ordered stages in this pipeline."""
        return self._transformers

    def transform(self, catalog: CatalogApi) -> CatalogApi:
        transformed = self.transform_catalogs([catalog])
        return transformed[0]

    def transform_catalogs(self, catalogs: Sequence[CatalogApi]) -> list[CatalogApi]:
        current = list(catalogs)
        for stage in self._transformers:
            if isinstance(stage, CatalogTransformer):
                current = stage.transform_catalogs(current)
        return current

    def transform_to_transport(
        self,
        messages: Sequence[AgentToRendererMessage],
        *,
        surface_catalogs: Mapping[str, str | None] | None = None,
    ) -> list[AgentToRendererMessage]:
        current = list(messages)
        for stage in reversed(self._transformers):
            if isinstance(stage, MessageTransformer):
                current = stage.transform_to_transport(
                    current, surface_catalogs=surface_catalogs
                )
        return current

    async def atransform_to_transport(
        self,
        messages: Sequence[AgentToRendererMessage],
        *,
        surface_catalogs: Mapping[str, str | None] | None = None,
    ) -> list[AgentToRendererMessage]:
        current = list(messages)
        for stage in reversed(self._transformers):
            if isinstance(stage, MessageTransformer):
                current = await stage.atransform_to_transport(
                    current, surface_catalogs=surface_catalogs
                )
        return current

    def transform_to_inference(
        self, messages: Sequence[AgentToRendererMessage]
    ) -> list[AgentToRendererMessage]:
        current = list(messages)
        for stage in self._transformers:
            if isinstance(stage, MessageTransformer):
                current = stage.transform_to_inference(current)
        return current

    async def atransform_to_inference(
        self, messages: Sequence[AgentToRendererMessage]
    ) -> list[AgentToRendererMessage]:
        current = list(messages)
        for stage in self._transformers:
            if isinstance(stage, MessageTransformer):
                current = await stage.atransform_to_inference(current)
        return current

    def bind(
        self,
        transport_catalogs: Sequence[CatalogApi],
        *,
        current_catalogs: Sequence[CatalogApi] | None = None,
    ) -> BoundCatalogMessageTransformer:
        current = list(
            current_catalogs if current_catalogs is not None else transport_catalogs
        )
        message_stages: list[MessageTransformer] = []
        for stage in self._transformers:
            if isinstance(stage, CatalogMessageTransformer):
                bound = stage.bind(transport_catalogs, current_catalogs=current)
                current = bound.inference_catalogs
                message_stages.append(bound)
            elif isinstance(stage, CatalogTransformer):
                current = stage.transform_catalogs(current)
            elif isinstance(stage, MessageTransformer):
                message_stages.append(stage)
        return _BoundTransformerPipeline(
            transport_catalogs=transport_catalogs,
            inference_catalogs=current,
            message_stages=message_stages,
        )
