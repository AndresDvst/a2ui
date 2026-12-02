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

"""Strict Pydantic configuration shared by all builder models."""

from __future__ import annotations

from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    model_serializer,
)


class BuilderBaseModel(BaseModel):
    """Base model configuring strict validation for builder components and nested items."""

    model_config = ConfigDict(
        extra="forbid",
        arbitrary_types_allowed=False,
        validate_by_name=True,
    )

    @model_serializer(mode="wrap")
    def _preserve_required_none(
        self,
        handler: SerializerFunctionWrapHandler,
        info: SerializationInfo,
    ) -> dict[str, Any]:
        """Preserves explicit ``None`` values on required nullable fields during ``exclude_none=True`` dumps."""
        data: dict[str, Any] = handler(self)
        if not info.exclude_none:
            return data
        for name, field_info in type(self).model_fields.items():
            if field_info.is_required() and getattr(self, name) is None:
                key = (
                    (field_info.serialization_alias or field_info.alias or name)
                    if info.by_alias
                    else name
                )
                data[key] = None
        return data
