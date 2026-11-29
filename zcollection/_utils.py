# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Utilities for converting iterables to tuples."""
from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Iterable

_T = TypeVar('_T')


def tuple_or_none(items: Iterable[_T] | None) -> tuple[_T, ...] | None:
    """Materialize an iterable as a tuple, preserving ``None``."""
    return None if items is None else tuple(items)


def string_tuple_or_none(
        items: Iterable[str] | None) -> tuple[str, ...] | None:
    """Convert to a tuple, with one item for a string and ``None`` unchanged."""
    return (items, ) if isinstance(items, str) else tuple_or_none(items)
