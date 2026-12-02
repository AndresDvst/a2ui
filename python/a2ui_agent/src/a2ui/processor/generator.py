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

"""Agent-level generator negotiating A2uiRequestProcessor instances per renderer capabilities."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from a2ui.catalog_transformers import (
    BoundCatalogMessageTransformer,
    CatalogTransformer,
    MessageTransformer,
    TransformerPipeline,
)
from a2ui.core import A2uiCatalogError, A2uiValidationError, CatalogApi
from a2ui.core.schema import (
    A2uiRendererCapabilities,
    AgentToRendererMessage,
    ProtocolVersion,
)
from a2ui.inference_format import InferenceFormatFactory
from a2ui.inference_formats._shared import release_line
from a2ui.inference_formats.express import ExpressFormatFactory
from a2ui.parser import to_message_dicts
from a2ui.utils import RendererState, resolve_catalogs, validate_payload

from .catalog_config import CatalogConfig
from .processor import A2uiRequestProcessor

__all__ = [
    "A2uiGenerator",
]

TransformerFactory = Callable[
    [Sequence[CatalogApi]],
    Sequence[CatalogTransformer | MessageTransformer] | TransformerPipeline,
]


def _example_turn_release_line(
    turn: Sequence[AgentToRendererMessage],
) -> ProtocolVersion | None:
    """Infers the protocol release line of an example turn."""
    for msg in to_message_dicts(turn):
        ver = msg.get("version")
        if isinstance(ver, str) and ver:
            try:
                return release_line(ver)
            except (A2uiCatalogError, ValueError):
                return None
    return None


def _filter_valid_examples(
    examples: Sequence[Sequence[AgentToRendererMessage]],
    inference_catalogs: Sequence[CatalogApi],
) -> list[list[AgentToRendererMessage]]:
    """Returns only the example turns valid against ``inference_catalogs``."""
    kept: list[list[AgentToRendererMessage]] = []
    for turn in examples:
        try:
            validate_payload(inference_catalogs, turn)
        except (A2uiValidationError, A2uiCatalogError):
            continue
        kept.append(list(turn))
    return kept


class A2uiGenerator:
    """Agent-level generator holding agent-supported catalogs and returning A2uiRequestProcessor instances per request renderer capabilities.

    Attributes:
        catalogs: Master list of CatalogConfig objects supported by the agent.
        examples: Optional list of few-shot example turns shared across sessions.
        factory: Default InferenceFormatFactory used when instantiating processors.
    """

    def __init__(
        self,
        catalogs: Sequence[CatalogConfig],
        examples: Sequence[Sequence[AgentToRendererMessage]] | None = None,
        inference_format_factory: InferenceFormatFactory | None = None,
        *,
        accepts_inline_catalogs: bool = False,
        transformers: (
            Sequence[CatalogTransformer | MessageTransformer]
            | TransformerPipeline
            | None
        ) = None,
        transformer_factory: TransformerFactory | None = None,
        filter_examples_to_active_catalogs: bool = False,
    ):
        """Initializes A2uiGenerator with supported catalog configurations, format factory, and optional inference-layer transformers.

        Args:
            catalogs: List of supported CatalogConfig configurations.
            examples: Optional list of prompt example turns.
            inference_format_factory: Optional default InferenceFormatFactory (defaults to ExpressFormatFactory).
            accepts_inline_catalogs: Whether inline catalogs sent in renderer capabilities become active.
            transformers: Optional inference-layer transformers (e.g. ``MacroExpander``,
                ``ComponentPruningTransformer``) bound per session in ``create_processor``.
                Mutually exclusive with ``transformer_factory``.
            transformer_factory: Optional callable receiving the negotiated transport
                catalogs and returning session-specific transformers. Mutually exclusive
                with ``transformers``.
            filter_examples_to_active_catalogs: When ``True``, validates every example
                turn eagerly in ``__init__`` against all registered catalogs (with static
                ``transformers`` applied) and filters ``examples`` per session in
                ``create_processor`` to only turns valid for the session's active
                inference catalogs. Defaults to ``False`` (strict per-session validation).

        Raises:
            ValueError: If both ``transformers`` and ``transformer_factory`` are provided.
            A2uiValidationError: If ``filter_examples_to_active_catalogs`` is ``True``
                and any example turn is invalid against the registered catalogs.
        """
        if transformers is not None and transformer_factory is not None:
            raise ValueError(
                "Pass either 'transformers' or 'transformer_factory', not both."
            )
        self.catalogs = list(catalogs)
        self.examples = (
            [list(turn) for turn in examples] if examples is not None else None
        )
        self.factory: InferenceFormatFactory = (
            inference_format_factory
            if inference_format_factory is not None
            else ExpressFormatFactory()
        )
        self.accepts_inline_catalogs = accepts_inline_catalogs
        self._transformers: TransformerPipeline | None = (
            transformers
            if isinstance(transformers, TransformerPipeline)
            else (
                TransformerPipeline(transformers) if transformers is not None else None
            )
        )
        self._transformer_factory: TransformerFactory | None = transformer_factory
        self._filter_examples_to_active_catalogs = filter_examples_to_active_catalogs
        if (
            self._filter_examples_to_active_catalogs
            and self.examples
            and self._transformer_factory is None
        ):
            self._validate_all_examples()

    def _validate_all_examples(self) -> None:
        """Eagerly validates configured examples against registered catalogs grouped by protocol version."""
        if not self.examples:
            return
        if not self.catalogs:
            raise A2uiValidationError(
                "Cannot validate examples when no catalogs are registered on"
                " A2uiGenerator."
            )
        groups: dict[ProtocolVersion, list[CatalogApi]] = {}
        for cfg in self.catalogs:
            cat = cfg.transformed_catalog
            line = release_line(cat.protocol_version)
            groups.setdefault(line, []).append(cat)

        inference_groups: dict[ProtocolVersion, list[CatalogApi]] = {}
        for line, cats in groups.items():
            if self._transformers is not None and self._transformers.transformers:
                if line == ProtocolVersion.V1_0:
                    try:
                        inference_groups[line] = self._transformers.bind(
                            cats
                        ).inference_catalogs
                    except (A2uiCatalogError, A2uiValidationError):
                        inference_groups[line] = cats
                else:
                    bound_cats: list[CatalogApi] = []
                    for cat in cats:
                        try:
                            bound_cats.extend(
                                self._transformers.bind([cat]).inference_catalogs
                            )
                        except (A2uiCatalogError, A2uiValidationError):
                            bound_cats.append(cat)
                    inference_groups[line] = bound_cats
            else:
                inference_groups[line] = cats

        sole_group = (
            next(iter(inference_groups.values()))
            if len(inference_groups) == 1
            else None
        )
        for turn in self.examples:
            if sole_group is not None:
                validate_payload(sole_group, turn)
                continue
            turn_line = _example_turn_release_line(turn)
            target = inference_groups.get(turn_line) if turn_line is not None else None
            if target is None:
                raise A2uiValidationError(
                    "Example turn targets a protocol version not registered on"
                    " A2uiGenerator."
                )
            validate_payload(target, turn)

    @property
    def transformers(self) -> TransformerPipeline | None:
        """Returns the configured inference-layer transformer pipeline, if any."""
        return self._transformers

    @property
    def filter_examples_to_active_catalogs(self) -> bool:
        """Whether examples are eagerly validated and filtered to active session catalogs."""
        return self._filter_examples_to_active_catalogs

    def create_processor(
        self,
        renderer_capabilities: A2uiRendererCapabilities,
        inference_format_factory: InferenceFormatFactory | None = None,
        *,
        state: RendererState | None = None,
    ) -> A2uiRequestProcessor:
        """Creates an A2uiRequestProcessor bound to the specified renderer capabilities.

        Args:
            renderer_capabilities: Capabilities sent by the client renderer. Must not be None:
                a processor is negotiated for one renderer, so a request without capabilities
                is a catalog error here, although resolve_catalogs accepts one.
            inference_format_factory: Optional override format factory for this processor.
            state: The renderer state a canvas agent keeps for the
                conversation, bound to the processor so that its
                `parse_response`, `aparse_response`, `open_stream`, and
                `aopen_stream` use it.

        Returns:
            Pre-negotiated client-bound A2uiRequestProcessor instance.

        Raises:
            A2uiCatalogError: If renderer_capabilities is None, no catalog can be
                resolved, or `state` holds other catalogs than the resolved ones.
            A2uiValidationError: If renderer_capabilities or prompt examples are invalid.
        """
        if renderer_capabilities is None:
            raise A2uiCatalogError(
                "Renderer capabilities are required to create a request processor."
            )
        active_catalogs = resolve_catalogs(
            self.catalogs,
            renderer_capabilities,
            accepts_inline_catalogs=self.accepts_inline_catalogs,
        )
        factory = (
            inference_format_factory
            if inference_format_factory is not None
            else self.factory
        )
        session_transformers = (
            self._transformer_factory(active_catalogs)
            if self._transformer_factory is not None
            else self._transformers
        )
        processor_examples = self.examples
        processor_transformers: (
            Sequence[CatalogTransformer | MessageTransformer]
            | TransformerPipeline
            | BoundCatalogMessageTransformer
            | None
        ) = session_transformers

        if self._filter_examples_to_active_catalogs and self.examples is not None:
            bound: BoundCatalogMessageTransformer | None = None
            if session_transformers is not None:
                pipeline = (
                    session_transformers
                    if isinstance(session_transformers, TransformerPipeline)
                    else TransformerPipeline(session_transformers)
                )
                if pipeline.transformers:
                    bound = pipeline.bind(active_catalogs)
            inference_catalogs = (
                bound.inference_catalogs if bound is not None else active_catalogs
            )
            filtered = _filter_valid_examples(self.examples, inference_catalogs)
            processor_examples = filtered or None
            processor_transformers = bound

        return A2uiRequestProcessor(
            catalogs=active_catalogs,
            examples=processor_examples,
            format_factory=factory,
            state=state,
            transformers=processor_transformers,
        )
