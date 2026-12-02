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

"""Deterministic ID allocator for generated component subtrees."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

from a2ui.core.exceptions import A2uiValidationError


class IdAllocator:
    """Deterministic allocator generating scoped component IDs."""

    def __init__(
        self,
        scope_prefix: str = "c",
        existing_ids: Optional[Iterable[str]] = None,
        *,
        preserve_ids: bool = False,
        external_ids: Optional[Iterable[str]] = None,
    ):
        self.scope_prefix = scope_prefix
        self.preserve_ids = preserve_ids
        self.counters: dict[str, int] = {}
        self.existing_ids: set[str] = set(existing_ids) if existing_ids else set()
        self._claimed_ids: set[str] = set()
        self._external_ids: set[str] = set(external_ids) if external_ids else set()
        self.existing_ids.update(self._external_ids)

    def with_scope(self, scope_prefix: str) -> IdAllocator:
        """Returns an allocator for ``scope_prefix`` sharing reserved and claimed IDs."""
        scoped = IdAllocator(scope_prefix=scope_prefix, preserve_ids=self.preserve_ids)
        scoped.existing_ids = self.existing_ids
        scoped._claimed_ids = self._claimed_ids
        scoped._external_ids = self._external_ids
        return scoped

    def claim(self, component_id: str) -> None:
        """Marks an already-resolved explicit component ID as claimed in this tree."""
        if component_id in self._claimed_ids or component_id in self._external_ids:
            raise A2uiValidationError(
                f"Duplicate explicit component id {component_id!r}."
            )
        self._claimed_ids.add(component_id)
        self.existing_ids.add(component_id)

    def allocate(self, component_name: str, preferred_id: Optional[str] = None) -> str:
        if preferred_id:
            candidate = (
                preferred_id
                if self.preserve_ids
                else f"{self.scope_prefix}__{preferred_id}"
            )
            if candidate in self._claimed_ids or candidate in self._external_ids:
                raise A2uiValidationError(
                    f"Duplicate explicit component id {preferred_id!r}"
                    f" (resolved to {candidate!r})."
                )
            self._claimed_ids.add(candidate)
            self.existing_ids.add(candidate)
            return candidate
        prefix = component_name.lower()
        while True:
            self.counters[prefix] = self.counters.get(prefix, 0) + 1
            candidate = f"{self.scope_prefix}__{prefix}_{self.counters[prefix]}"
            if candidate not in self.existing_ids:
                self.existing_ids.add(candidate)
                self._claimed_ids.add(candidate)
                return candidate
