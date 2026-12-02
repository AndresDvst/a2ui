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

"""Return-type sentinels and runtime validators for typed FunctionCall subclasses."""

from __future__ import annotations

from typing import Any

from pydantic import AfterValidator


class ValueReturn:
    """Base sentinel for value-producing function return types."""


class StringReturn(ValueReturn):
    """Sentinel for functions returning a string."""


class NumberReturn(ValueReturn):
    """Sentinel for functions returning a number."""


class BooleanReturn(ValueReturn):
    """Sentinel for functions returning a boolean."""


class ValidationResultReturn(BooleanReturn):
    """Sentinel for v1.0 validation functions returning a validationResult."""


class ArrayReturn(ValueReturn):
    """Sentinel for functions returning an array."""


class ObjectReturn(ValueReturn):
    """Sentinel for functions returning an object."""


class VoidReturn:
    """Sentinel for side-effect-only functions returning no value."""


def validate_function_return_type(allowed: frozenset[str]) -> AfterValidator:
    """Returns a Pydantic validator rejecting FunctionCall instances with incompatible return types."""
    expected_desc = ", ".join(sorted(allowed))

    def _validate(value: Any) -> Any:
        declared = getattr(type(value), "_declared_return_type", None)
        if declared is not None and declared != "any" and declared not in allowed:
            call_name = getattr(value, "call", type(value).__name__)
            raise ValueError(
                f"FunctionCall {call_name!r} has return type {declared!r},"
                f" expected one of: {expected_desc}."
            )
        model_fields_set = getattr(value, "model_fields_set", ())
        if "return_type" in model_fields_set:
            explicit = getattr(value, "return_type", None)
            if explicit is not None and explicit != "any" and explicit not in allowed:
                call_name = getattr(value, "call", type(value).__name__)
                raise ValueError(
                    f"FunctionCall {call_name!r} has returnType {explicit!r},"
                    f" expected one of: {expected_desc}."
                )
        return value

    return AfterValidator(_validate)
