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

"""Abstract base classes for catalog and message transformers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from a2ui.core import CatalogApi
from a2ui.core.schema import AgentToRendererMessage

__all__ = [
    "BoundCatalogMessageTransformer",
    "CatalogMessageTransformer",
    "CatalogTransformer",
    "MessageTransformer",
]


class CatalogTransformer(ABC):
    """A rule applied to one or more catalogs before they reach a prompt or validator.

    A transformer returns new catalogs and leaves the ones it was given
    unchanged. Single-catalog transformers implement ``transform(catalog)``;
    multi-catalog transformers (such as ``MacroExpander`` or
    ``TransformerPipeline``) may override ``transform_catalogs(catalogs)``.
    """

    @abstractmethod
    def transform(self, catalog: CatalogApi) -> CatalogApi:
        """Returns the transformed catalog.

        Args:
            catalog: The catalog to transform. It is not modified.

        Returns:
            A new catalog.
        """

    def transform_catalogs(self, catalogs: Sequence[CatalogApi]) -> list[CatalogApi]:
        """Transforms a sequence of catalogs into the resulting inference catalogs.

        Defaults to applying ``transform`` to each catalog in order.
        """
        return [self.transform(catalog) for catalog in catalogs]


class MessageTransformer(ABC):
    """Bidirectional transformer between inference-level and transport-level A2UI messages."""

    @abstractmethod
    def transform_to_transport(
        self,
        messages: Sequence[AgentToRendererMessage],
        *,
        surface_catalogs: Mapping[str, str | None] | None = None,
    ) -> list[AgentToRendererMessage]:
        """Lowers inference-level messages into transport-level wire messages."""

    async def atransform_to_transport(
        self,
        messages: Sequence[AgentToRendererMessage],
        *,
        surface_catalogs: Mapping[str, str | None] | None = None,
    ) -> list[AgentToRendererMessage]:
        """Asynchronously lowers inference-level messages into transport-level wire messages."""
        return self.transform_to_transport(messages, surface_catalogs=surface_catalogs)

    def transform_to_inference(
        self, messages: Sequence[AgentToRendererMessage]
    ) -> list[AgentToRendererMessage]:
        """Lifts transport-level messages into inference-level messages (defaults to identity)."""
        return list(messages)

    async def atransform_to_inference(
        self, messages: Sequence[AgentToRendererMessage]
    ) -> list[AgentToRendererMessage]:
        """Asynchronously lifts transport-level messages into inference-level messages."""
        return self.transform_to_inference(messages)


class BoundCatalogMessageTransformer(MessageTransformer):
    """Session-bound transformer holding resolved transport and inference catalogs.

    Created by ``CatalogMessageTransformer.bind(transport_catalogs)`` so each
    negotiated ``A2uiRequestProcessor`` owns immutable per-session bindings
    without mutating shared transformer instances across concurrent requests.
    """

    @property
    @abstractmethod
    def transport_catalogs(self) -> list[CatalogApi]:
        """Negotiated transport catalogs understood by the client renderer."""

    @property
    @abstractmethod
    def inference_catalogs(self) -> list[CatalogApi]:
        """Transformed inference catalogs exposed to the LLM and inference parser."""

    @property
    def has_message_transforms(self) -> bool:
        """Whether this bound transformer actively transforms messages."""
        return True

    @property
    def streaming_held_components(self) -> frozenset[str]:
        """Component names that streaming parsers must not progressively heal or emit with unresolved forward refs."""
        return frozenset()


class _DefaultBoundTransformer(BoundCatalogMessageTransformer):
    """Default immutable adapter returned by ``CatalogMessageTransformer.bind``."""

    def __init__(
        self,
        transformer: CatalogMessageTransformer,
        *,
        transport_catalogs: Sequence[CatalogApi],
        inference_catalogs: Sequence[CatalogApi],
    ) -> None:
        self._transformer = transformer
        self._transport_catalogs = tuple(transport_catalogs)
        self._inference_catalogs = tuple(inference_catalogs)

    @property
    def transport_catalogs(self) -> list[CatalogApi]:
        return list(self._transport_catalogs)

    @property
    def inference_catalogs(self) -> list[CatalogApi]:
        return list(self._inference_catalogs)

    def transform_to_transport(
        self,
        messages: Sequence[AgentToRendererMessage],
        *,
        surface_catalogs: Mapping[str, str | None] | None = None,
    ) -> list[AgentToRendererMessage]:
        return self._transformer.transform_to_transport(
            messages, surface_catalogs=surface_catalogs
        )

    async def atransform_to_transport(
        self,
        messages: Sequence[AgentToRendererMessage],
        *,
        surface_catalogs: Mapping[str, str | None] | None = None,
    ) -> list[AgentToRendererMessage]:
        return await self._transformer.atransform_to_transport(
            messages, surface_catalogs=surface_catalogs
        )

    def transform_to_inference(
        self, messages: Sequence[AgentToRendererMessage]
    ) -> list[AgentToRendererMessage]:
        return self._transformer.transform_to_inference(messages)

    async def atransform_to_inference(
        self, messages: Sequence[AgentToRendererMessage]
    ) -> list[AgentToRendererMessage]:
        return await self._transformer.atransform_to_inference(messages)


class CatalogMessageTransformer(CatalogTransformer, MessageTransformer):
    """Unified transformer coupling catalog schema transformation with bidirectional message lowering."""

    def bind(
        self,
        transport_catalogs: Sequence[CatalogApi],
        *,
        current_catalogs: Sequence[CatalogApi] | None = None,
    ) -> BoundCatalogMessageTransformer:
        """Binds this transformer to a session's negotiated ``transport_catalogs``.

        Args:
            transport_catalogs: Unpruned negotiated catalogs supported by the
                client renderer.
            current_catalogs: Optional catalogs already transformed by earlier
                stages in a ``TransformerPipeline``; defaults to
                ``transport_catalogs``.

        Returns:
            An immutable ``BoundCatalogMessageTransformer`` for one session.
        """
        input_catalogs = (
            current_catalogs if current_catalogs is not None else transport_catalogs
        )
        inference = self.transform_catalogs(input_catalogs)
        return _DefaultBoundTransformer(
            self,
            transport_catalogs=transport_catalogs,
            inference_catalogs=inference,
        )
