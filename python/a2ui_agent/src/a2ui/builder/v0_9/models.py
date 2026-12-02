# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Protocol v0.9 data models, bindings, actions, and type aliases for A2UI builders.

Re-exports ``AccessibilityAttributes``, ``ActionEvent``, ``CheckRule``,
``DataBinding``, and ``FunctionCall`` from ``a2ui.core.schema.common_types``.
Defines ``Action`` and ``DynamicChildList`` locally for ergonomic authoring.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Generic,
    Optional,
    Sequence,
    TypeAlias,
    TypeVar,
    Union,
)

from pydantic import (
    AliasChoices,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from a2ui.core.schema.v0_9 import (
    AccessibilityAttributes as AccessibilityAttributes,
    ActionEvent as ActionEvent,
    CheckRule as _CoreCheckRule,
    DataBinding as DataBinding,
    FunctionCall as _CoreFunctionCall,
)

from ..core.base_model import BuilderBaseModel
from ..core.child import Child
from ..core.function_call import (
    ArrayReturn,
    BooleanReturn,
    NumberReturn,
    ObjectReturn,
    StringReturn,
    ValidationResultReturn,
    ValueReturn,
    VoidReturn,
    validate_function_return_type,
)

_ReturnT = TypeVar("_ReturnT", covariant=True)

if TYPE_CHECKING:

    class FunctionCall(_CoreFunctionCall, Generic[_ReturnT]):
        """Protocol FunctionCall parameterized by its static return type."""

        model_config = ConfigDict(populate_by_name=True)
        _declared_return_type: ClassVar[str | None] = None

    class StringFunctionCall(FunctionCall[StringReturn]):
        """A catalog FunctionCall returning a string value."""

        _declared_return_type: ClassVar[str | None] = "string"

    class NumberFunctionCall(FunctionCall[NumberReturn]):
        """A catalog FunctionCall returning a numeric value."""

        _declared_return_type: ClassVar[str | None] = "number"

    class BooleanFunctionCall(FunctionCall[BooleanReturn]):
        """A catalog FunctionCall returning a boolean value."""

        _declared_return_type: ClassVar[str | None] = "boolean"

    class ValidationResultFunctionCall(FunctionCall[ValidationResultReturn]):
        """A catalog FunctionCall returning a validation result."""

        _declared_return_type: ClassVar[str | None] = "validationResult"

    class ArrayFunctionCall(FunctionCall[ArrayReturn]):
        """A catalog FunctionCall returning an array value."""

        _declared_return_type: ClassVar[str | None] = "array"

    class ObjectFunctionCall(FunctionCall[ObjectReturn]):
        """A catalog FunctionCall returning an object value."""

        _declared_return_type: ClassVar[str | None] = "object"

    class VoidFunctionCall(FunctionCall[VoidReturn]):
        """A catalog FunctionCall with no return value (side-effect actions only)."""

        _declared_return_type: ClassVar[str | None] = "void"

    class AnyFunctionCall(FunctionCall[Any]):
        """A catalog FunctionCall returning an arbitrary dynamic value."""

        _declared_return_type: ClassVar[str | None] = "any"

    _StringFn: TypeAlias = FunctionCall[StringReturn]
    _NumberFn: TypeAlias = FunctionCall[NumberReturn]
    _BooleanFn: TypeAlias = FunctionCall[BooleanReturn]
    _StringListFn: TypeAlias = FunctionCall[ArrayReturn]
    _ValueFn: TypeAlias = FunctionCall[ValueReturn]
    _AnyFn: TypeAlias = FunctionCall[Any]

    class CheckRule(_CoreCheckRule):
        """A single validation rule applied to an input component."""

        condition: Union[StrictBool, DataBinding, FunctionCall[BooleanReturn]]

else:
    FunctionCall = _CoreFunctionCall
    CheckRule = _CoreCheckRule

    class StringFunctionCall(_CoreFunctionCall):
        """A catalog FunctionCall returning a string value."""

        _declared_return_type: ClassVar[str | None] = "string"

    class NumberFunctionCall(_CoreFunctionCall):
        """A catalog FunctionCall returning a numeric value."""

        _declared_return_type: ClassVar[str | None] = "number"

    class BooleanFunctionCall(_CoreFunctionCall):
        """A catalog FunctionCall returning a boolean value."""

        _declared_return_type: ClassVar[str | None] = "boolean"

    class ValidationResultFunctionCall(BooleanFunctionCall):
        """A catalog FunctionCall returning a validation result."""

        _declared_return_type: ClassVar[str | None] = "validationResult"

    class ArrayFunctionCall(_CoreFunctionCall):
        """A catalog FunctionCall returning an array value."""

        _declared_return_type: ClassVar[str | None] = "array"

    class ObjectFunctionCall(_CoreFunctionCall):
        """A catalog FunctionCall returning an object value."""

        _declared_return_type: ClassVar[str | None] = "object"

    class VoidFunctionCall(_CoreFunctionCall):
        """A catalog FunctionCall with no return value (side-effect actions only)."""

        _declared_return_type: ClassVar[str | None] = "void"

    class AnyFunctionCall(_CoreFunctionCall):
        """A catalog FunctionCall returning an arbitrary dynamic value."""

        _declared_return_type: ClassVar[str | None] = "any"

    _StringFn = Annotated[
        FunctionCall, validate_function_return_type(frozenset({"string"}))
    ]
    _NumberFn = Annotated[
        FunctionCall, validate_function_return_type(frozenset({"number"}))
    ]
    _BooleanFn = Annotated[
        FunctionCall,
        validate_function_return_type(frozenset({"boolean", "validationResult"})),
    ]
    _StringListFn = Annotated[
        FunctionCall, validate_function_return_type(frozenset({"array"}))
    ]
    _ValueFn = Annotated[
        FunctionCall,
        validate_function_return_type(
            frozenset({
                "string",
                "number",
                "boolean",
                "array",
                "object",
                "validationResult",
            })
        ),
    ]
    _AnyFn = FunctionCall


# Canonical Protocol Type Aliases
DynamicString = Union[StrictStr, DataBinding, _StringFn]
DynamicNumber = Union[StrictInt, StrictFloat, DataBinding, _NumberFn]
DynamicBoolean = Union[StrictBool, DataBinding, _BooleanFn]
DynamicStringList = Union[Sequence[StrictStr], DataBinding, _StringListFn]
DynamicValue = Union[
    StrictStr,
    StrictInt,
    StrictFloat,
    StrictBool,
    Sequence[Any],
    DataBinding,
    _ValueFn,
]


class Action(BuilderBaseModel):
    """Dispatches either a server ``event`` or a client ``function_call`` (mutually exclusive)."""

    event: Optional[ActionEvent] = None
    function_call: Optional[_AnyFn] = Field(
        default=None,
        serialization_alias="functionCall",
        validation_alias=AliasChoices("function_call", "functionCall"),
    )

    @model_validator(mode="after")
    def _require_exactly_one_branch(self) -> Action:
        if (self.event is None) == (self.function_call is None):
            raise ValueError(
                "Action requires exactly one of 'event' or 'function_call'."
            )
        return self


class DynamicChildList(BuilderBaseModel):
    """Repeats ``template`` for each item in the data model array at ``path``.

    During flattening, ``template`` is emitted as a sibling component and
    replaced by its allocated ``componentId`` on the wire. ``path`` may be
    absolute (``/items``) or relative to an enclosing template scope.
    """

    path: str = Field(
        validation_alias=AliasChoices("path", "data_model_path", "dataModelPath"),
    )
    template: Child = Field(
        serialization_alias="componentId",
        validation_alias=AliasChoices("template", "componentId"),
    )


ChildList: TypeAlias = Union[Sequence[Child], DynamicChildList]

__all__ = [
    "AccessibilityAttributes",
    "Action",
    "ActionEvent",
    "AnyFunctionCall",
    "ArrayFunctionCall",
    "BooleanFunctionCall",
    "CheckRule",
    "ChildList",
    "DataBinding",
    "DynamicBoolean",
    "DynamicChildList",
    "DynamicNumber",
    "DynamicString",
    "DynamicStringList",
    "DynamicValue",
    "FunctionCall",
    "NumberFunctionCall",
    "ObjectFunctionCall",
    "StringFunctionCall",
    "ValidationResultFunctionCall",
    "VoidFunctionCall",
]
