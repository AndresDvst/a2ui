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

"""Tests for exclusive macro hiding mode, prompt compaction (#4414), and multi-catalog example filtering (#2895)."""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Literal

import pytest

from a2ui.builder import v0_9 as builder_v0_9
from a2ui.builder import v1_0 as builder_v1_0
from a2ui.catalog_transformers import (
    ComponentPruningTransformer,
    FunctionPruningTransformer,
)
from a2ui.core import (
    A2uiValidationError,
    Catalog,
    MessageProcessor,
    MessageProcessorOptions,
    STRICT_VALIDATION,
)
from a2ui.core.basic_catalog import BasicCatalog
from a2ui.core.schema import (
    A2uiRendererCapabilities,
    ProtocolVersion,
    v1_0 as schema_v1_0,
)
from a2ui.inference_formats import (
    AtomFormat,
    DirectJsonFormat,
    ElementalFormat,
    ExpressFormat,
    ExpressFormatFactory,
    to_message_dicts,
    to_message_models,
)
from a2ui.parser import A2uiPart
from a2ui.processor import A2uiGenerator, A2uiRequestProcessor, CatalogConfig
from a2ui.skill import SkillGenerator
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


def _v10_caps(*catalog_ids: str) -> A2uiRendererCapabilities:
    return schema_v1_0.A2uiRendererCapabilities(
        v1_0=schema_v1_0.V10Capabilities(supported_catalog_ids=list(catalog_ids))
    )


def _rule_numbers(prompt: str) -> list[int]:
    return [int(m) for m in re.findall(r"(?m)^(\d+)\. ", prompt)]


# --- 1. Exclusive hiding mode & passthrough_functions ---


def test_macro_expander_passthrough_functions_empty_drops_empty_base_catalog_and_stamps():
    """passthrough_components=[] + passthrough_functions=[] exposes only the macro catalog while still stamping BasicCatalog primitives and functions."""
    basic = BasicCatalog(ProtocolVersion.V1_0)

    @macro
    def FlightsTable(origin: str, dest: str, max_rows: int = 10) -> builder_v1_0.Card:
        return builder_v1_0.Card(
            child=builder_v1_0.Text(
                text=builder_v1_0.FormatString(
                    value=f"{origin} -> {dest} (max {max_rows})"
                )
            )
        )

    expander = MacroExpander(
        [FlightsTable],
        passthrough_components=[],
        passthrough_functions=[],
    )
    generator = A2uiGenerator(
        catalogs=[CatalogConfig(basic)],
        transformers=[expander],
    )
    proc = generator.create_processor(_v10_caps(basic.catalog_id))

    # Only the standalone macro catalog remains in inference_catalogs
    assert [c.catalog_id for c in proc.active_catalogs] == [basic.catalog_id]
    assert [c.catalog_id for c in proc.inference_catalogs] == [
        expander.macro_catalog_id
    ]
    assert set(proc.inference_catalogs[0].components) == {"FlightsTable"}
    assert set(proc.inference_catalogs[0].functions) == set()

    # Single catalog -> no Multiple Catalogs section in Express prompt
    snippet = proc.prompt_snippet
    assert "## Multiple Catalogs" not in snippet
    assert "FlightsTable(" in snippet

    # Lowering still stamps BasicCatalog onto Card, Text, AND nested formatString
    parts = proc.parse_response(
        '<a2ui>\nsurface("flights")\nroot = FlightsTable("SFO", "NRT", 5)\n</a2ui>'
    )
    a2ui_parts = [p for p in parts if isinstance(p, A2uiPart)]
    assert len(a2ui_parts) == 1
    wire = to_message_dicts(a2ui_parts[0].a2ui)
    mp = MessageProcessor(
        [basic],
        options=MessageProcessorOptions(validation_config=STRICT_VALIDATION),
    )
    mp.process_messages(wire)
    surface = mp.model.get_surface("flights")
    assert surface is not None
    assert "root" in surface.components_model


def test_macro_expander_selective_passthrough_functions_and_v09():
    """Selective passthrough_functions retains only requested functions in v1.0 and v0.9."""
    basic_v10 = BasicCatalog(ProtocolVersion.V1_0)

    @macro
    def LoginBox(title: str) -> builder_v1_0.Card:
        return builder_v1_0.Card(child=builder_v1_0.Text(text=title))

    exp_v10 = MacroExpander(
        [LoginBox],
        passthrough_components=[],
        passthrough_functions=["required", "email"],
    )
    proc_v10 = A2uiRequestProcessor(
        catalogs=[basic_v10],
        transformers=[exp_v10],
    )
    assert len(proc_v10.inference_catalogs) == 2
    assert set(proc_v10.inference_catalogs[0].components) == set()
    assert set(proc_v10.inference_catalogs[0].functions) == {"required", "email"}
    assert set(proc_v10.inference_catalogs[1].components) == {"LoginBox"}

    # Pipeline pruning both components and functions before MacroExpander also drops empty base catalog
    proc_pipeline = A2uiRequestProcessor(
        catalogs=[basic_v10],
        transformers=[
            ComponentPruningTransformer([], catalog_id=basic_v10.catalog_id),
            FunctionPruningTransformer([], catalog_id=basic_v10.catalog_id),
            MacroExpander([LoginBox]),
        ],
    )
    assert [c.catalog_id for c in proc_pipeline.inference_catalogs] == [
        "https://a2ui.org/catalogs/macros"
    ]

    # v0.9 single-catalog augmentation also honors passthrough_functions
    basic_v09 = BasicCatalog(ProtocolVersion.V0_9_1)

    @macro
    def V09Card(title: str) -> builder_v0_9.Card:
        return builder_v0_9.Card(child=builder_v0_9.Text(text=title))

    exp_v09 = MacroExpander(
        [V09Card],
        passthrough_components=[],
        passthrough_functions=[],
    )
    proc_v09 = A2uiRequestProcessor(
        catalogs=[basic_v09],
        transformers=[exp_v09],
    )
    assert len(proc_v09.inference_catalogs) == 1
    assert set(proc_v09.inference_catalogs[0].components) == {"V09Card"}
    assert set(proc_v09.inference_catalogs[0].functions) == set()


# --- 2. Prompt compaction (#4414) and 0-component / 0-function catalogs ---


def test_express_prompt_rules_adapt_to_active_catalog_features():
    """Express omits grammar rules and headings that active catalogs cannot use (#4414)."""
    basic = BasicCatalog(ProtocolVersion.V1_0)

    @macro
    def StaticFlights(origin: str, dest: str) -> builder_v1_0.Card:
        return builder_v1_0.Card(child=builder_v1_0.Text(text=f"{origin}->{dest}"))

    proc_static = A2uiRequestProcessor(
        catalogs=[basic],
        format_factory=ExpressFormatFactory(allowed_messages=["createSurface"]),
        transformers=[
            MacroExpander(
                [StaticFlights],
                passthrough_components=[],
                passthrough_functions=[],
            )
        ],
    )
    prompt = proc_static.prompt_snippet
    assert "StaticFlights(" in prompt
    assert "## Positional Function Signatures" not in prompt
    assert "## System Functions" not in prompt
    assert "@index" not in prompt
    assert "Data bindings:" not in prompt
    assert "Logic and validation:" not in prompt
    assert "Action events:" not in prompt
    assert "Nested functions:" not in prompt
    assert "Dynamic list templates:" not in prompt
    assert "Required actions:" not in prompt
    assert "Data model population:" not in prompt
    assert "deleteSurface(" not in prompt
    nums = _rule_numbers(prompt)
    assert nums == list(range(1, len(nums) + 1))

    # Full basic catalog prompt is significantly larger than the compacted static macro prompt
    full_prompt = ExpressFormat([basic]).prompt_generator.generate()
    assert len(prompt) < len(full_prompt) // 3

    # Adding a DynamicString macro re-enables ONLY data bindings (not checks/actions/templates/functions)
    @macro
    def BoundBanner(title: builder_v1_0.DynamicString) -> builder_v1_0.Text:
        return builder_v1_0.Text(text=title)

    proc_bound = A2uiRequestProcessor(
        catalogs=[basic],
        transformers=[
            MacroExpander(
                [BoundBanner],
                passthrough_components=[],
                passthrough_functions=[],
            )
        ],
    )
    bound_rules = proc_bound.format.prompt_generator.generate_base_rules()
    assert "Data bindings:" in bound_rules
    assert "Logic and validation:" not in bound_rules
    assert "Action events:" not in bound_rules
    assert "Dynamic list templates:" not in bound_rules
    assert "## System Functions" not in bound_rules

    # Adding Action, CheckRule, and DynamicChildList re-enables each matching rule
    @macro
    def InteractiveList(
        items: builder_v1_0.DynamicChildList,
        action: builder_v1_0.Action,
        checks: Sequence[builder_v1_0.CheckRule] | None = None,
    ) -> builder_v1_0.Card:
        return builder_v1_0.Card(child=builder_v1_0.Column(children=items))

    proc_rich = A2uiRequestProcessor(
        catalogs=[basic],
        transformers=[
            MacroExpander(
                [InteractiveList],
                passthrough_components=[],
                passthrough_functions=[],
            )
        ],
    )
    rich_rules = proc_rich.format.prompt_generator.generate_base_rules()
    assert "Data bindings:" in rich_rules
    assert "Logic and validation:" in rich_rules
    assert "Action events:" in rich_rules
    assert "Required actions:" in rich_rules
    assert "Dynamic list templates:" in rich_rules
    assert "Nested functions:" in rich_rules
    assert "## System Functions" in rich_rules
    assert "@index" in rich_rules
    rich_nums = _rule_numbers(rich_rules)
    assert rich_nums == list(range(1, len(rich_nums) + 1))


def test_prompt_and_skill_generators_compact_functions_only_and_macro_only_catalogs():
    """All 5 prompt/skill generators omit empty sections and stale component instructions for 0-component / 0-function catalogs."""
    basic = BasicCatalog(ProtocolVersion.V1_0)
    functions_only_basic = ComponentPruningTransformer([]).transform(basic)
    assert not functions_only_basic.components
    assert functions_only_basic.functions
    assert functions_only_basic.instructions  # Base catalog still retains instructions

    @macro
    def SimpleBadge(label: str) -> builder_v1_0.Text:
        return builder_v1_0.Text(text=label)

    macro_only_cat = MacroExpander([SimpleBadge], protocol_version="1.0").to_catalog()
    assert macro_only_cat.components
    assert not macro_only_cat.functions

    # 1. Express
    express_gen = ExpressFormat([functions_only_basic, macro_only_cat]).prompt_generator
    fn_only_express = express_gen.generate_catalog_instructions(
        catalog=functions_only_basic
    )
    assert "## Positional Component Signatures" not in fn_only_express
    assert "## Catalog Instructions" not in fn_only_express
    assert "## Positional Function Signatures" in fn_only_express
    assert "formatString" in fn_only_express

    macro_only_express = express_gen.generate_catalog_instructions(
        catalog=macro_only_cat
    )
    assert "## Positional Component Signatures" in macro_only_express
    assert "SimpleBadge(" in macro_only_express
    assert "## Positional Function Signatures" not in macro_only_express

    # 2. Direct JSON: strips component-focused instructions from 0-component catalog JSON
    dj_gen = DirectJsonFormat([functions_only_basic, macro_only_cat]).prompt_generator
    dj_fn_only = dj_gen.generate_catalog_instructions(catalog=functions_only_basic)
    assert '"instructions"' not in dj_fn_only
    assert '"formatString"' in dj_fn_only
    # Non-empty BasicCatalog still keeps its instructions
    dj_full = DirectJsonFormat([basic]).prompt_generator.generate_catalog_instructions(
        catalog=basic
    )
    assert '"instructions"' in dj_full

    # 3. Elemental
    el_fn_only = ElementalFormat(
        [functions_only_basic]
    ).prompt_generator.generate_catalog_instructions()
    assert "## Component Interfaces" not in el_fn_only
    assert "## Catalog Instructions" not in el_fn_only
    assert "## Helper Functions" in el_fn_only

    el_macro_only = ElementalFormat(
        [macro_only_cat]
    ).prompt_generator.generate_catalog_instructions()
    assert "## Component Interfaces" in el_macro_only
    assert "## Helper Functions" not in el_macro_only

    el_multi = ElementalFormat(
        [functions_only_basic, macro_only_cat]
    ).prompt_generator.generate_catalog_instructions()
    assert "### Catalog Instructions" not in el_multi
    assert "SimpleBadge" in el_multi

    # 4. Atom
    empty_cat = FunctionPruningTransformer([]).transform(functions_only_basic)
    atom_multi = AtomFormat(
        [empty_cat, macro_only_cat]
    ).prompt_generator.generate_catalog_instructions()
    assert f"## Catalog `{empty_cat.catalog_id}`" not in atom_multi
    assert "SimpleBadge" in atom_multi

    # 5. SkillGenerator
    skill_gen = SkillGenerator(ExpressFormat([functions_only_basic, macro_only_cat]))
    fn_skill = skill_gen.generate_catalog_skill(catalog=functions_only_basic)
    assert "Helper function signatures for" in fn_skill.description
    assert "## Positional Component Signatures" not in fn_skill.content

    skill_gen_with_empty = SkillGenerator(ExpressFormat([empty_cat, macro_only_cat]))
    skill_set = skill_gen_with_empty.generate_skillset()
    filenames = list(skill_set.to_dict().keys())
    assert "a2ui-core/SKILL.md" in filenames
    assert "a2ui-macros/SKILL.md" in filenames
    assert "a2ui-basic/SKILL.md" not in filenames


# --- 3. Multi-catalog example filtering (#2895) ---


def test_generator_multi_catalog_example_filtering_and_eager_validation():
    """A2uiGenerator with filter_examples_to_active_catalogs=True validates eagerly and filters per session (#2895)."""
    basic = BasicCatalog(ProtocolVersion.V1_0)
    music = _make_music_catalog()

    class _VinylCover(builder_v1_0.ComponentBuilderNode, catalog_id=_MUSIC_CATALOG_ID):
        component: Literal["VinylCover"] = "VinylCover"
        album: str

    @macro
    def AlbumCard(album: str) -> builder_v1_0.Card:
        return builder_v1_0.Card(child=_VinylCover(album=album))

    basic_turn = to_message_models([{
        "version": "1.0",
        "createSurface": {
            "surfaceId": "ex_basic",
            "catalogId": basic.catalog_id,
            "components": [{"id": "root", "component": "Text", "text": "Hello Basic"}],
        },
    }])
    music_turn = to_message_models([{
        "version": "1.0",
        "createSurface": {
            "surfaceId": "ex_music",
            "catalogId": music.catalog_id,
            "components": [{
                "id": "root",
                "component": "VinylCover",
                "album": "Kind of Blue",
            }],
        },
    }])
    combined_turn = to_message_models([{
        "version": "1.0",
        "createSurface": {
            "surfaceId": "ex_combo",
            "components": [
                {
                    "id": "root",
                    "component": "Card",
                    "@catalogId": basic.catalog_id,
                    "child": "cover",
                },
                {
                    "id": "cover",
                    "component": "VinylCover",
                    "@catalogId": music.catalog_id,
                    "album": "Bitches Brew",
                },
            ],
        },
    }])
    macro_turn = to_message_models([{
        "version": "1.0",
        "createSurface": {
            "surfaceId": "ex_macro",
            "components": [{
                "id": "root",
                "component": "AlbumCard",
                "@catalogId": "https://a2ui.org/catalogs/macros",
                "album": "A Love Supreme",
            }],
        },
    }])
    invalid_turn = to_message_models([{
        "version": "1.0",
        "createSurface": {
            "surfaceId": "ex_bad",
            "catalogId": basic.catalog_id,
            "components": [{"id": "root", "component": "NonExistentWidget"}],
        },
    }])

    # Default mode remains strict at create_processor time (conformance F-AGT-49)
    strict_gen = A2uiGenerator(
        catalogs=[CatalogConfig(basic), CatalogConfig(music)],
        examples=[basic_turn, music_turn],
    )
    assert strict_gen.filter_examples_to_active_catalogs is False
    with pytest.raises(A2uiValidationError):
        strict_gen.create_processor(_v10_caps(basic.catalog_id))

    # Eager validation rejects invalid examples in __init__ immediately
    with pytest.raises(A2uiValidationError):
        A2uiGenerator(
            catalogs=[CatalogConfig(basic), CatalogConfig(music)],
            examples=[basic_turn, invalid_turn],
            filter_examples_to_active_catalogs=True,
        )

    # Eager validation also rejects examples referencing components pruned by static transformers
    with pytest.raises(A2uiValidationError):
        A2uiGenerator(
            catalogs=[CatalogConfig(basic), CatalogConfig(music)],
            examples=[music_turn],
            transformers=[ComponentPruningTransformer([], catalog_id=music.catalog_id)],
            filter_examples_to_active_catalogs=True,
        )

    # Filtered mode: full negotiation keeps all 4 turns in order; subset negotiation filters cleanly
    gen = A2uiGenerator(
        catalogs=[CatalogConfig(basic), CatalogConfig(music)],
        examples=[music_turn, basic_turn, combined_turn, macro_turn],
        transformers=[MacroExpander([AlbumCard])],
        filter_examples_to_active_catalogs=True,
    )
    assert gen.filter_examples_to_active_catalogs is True

    proc_both = gen.create_processor(_v10_caps(basic.catalog_id, music.catalog_id))
    assert proc_both.examples is not None
    assert len(proc_both.examples) == 4
    snippet_both = proc_both.prompt_snippet
    assert snippet_both.index('surface("ex_music")') < snippet_both.index(
        'surface("ex_basic")'
    )
    assert 'surface("ex_combo")' in snippet_both
    assert 'surface("ex_macro")' in snippet_both

    proc_basic_only = gen.create_processor(_v10_caps(basic.catalog_id))
    assert proc_basic_only.examples is not None
    assert len(proc_basic_only.examples) == 2
    snippet_basic = proc_basic_only.prompt_snippet
    assert 'surface("ex_basic")' in snippet_basic
    assert 'surface("ex_macro")' in snippet_basic
    assert 'surface("ex_music")' not in snippet_basic
    assert 'surface("ex_combo")' not in snippet_basic

    # Direct A2uiRequestProcessor construction remains strict
    with pytest.raises(A2uiValidationError):
        A2uiRequestProcessor(
            catalogs=[basic],
            examples=[music_turn],
        )

    # Works with transformer_factory so macro examples only appear when the factory enables the macro
    factory_gen = A2uiGenerator(
        catalogs=[CatalogConfig(basic), CatalogConfig(music)],
        examples=[basic_turn, macro_turn],
        transformer_factory=lambda active: (
            [MacroExpander([AlbumCard])]
            if any(c.catalog_id == _MUSIC_CATALOG_ID for c in active)
            else []
        ),
        filter_examples_to_active_catalogs=True,
    )
    proc_factory_basic = factory_gen.create_processor(_v10_caps(basic.catalog_id))
    assert proc_factory_basic.examples is not None
    assert len(proc_factory_basic.examples) == 1
    assert 'surface("ex_macro")' not in proc_factory_basic.prompt_snippet

    proc_factory_both = factory_gen.create_processor(
        _v10_caps(basic.catalog_id, music.catalog_id)
    )
    assert proc_factory_both.examples is not None
    assert len(proc_factory_both.examples) == 2
    assert 'surface("ex_macro")' in proc_factory_both.prompt_snippet
