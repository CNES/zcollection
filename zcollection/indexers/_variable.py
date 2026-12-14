# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Index rows by the values of collection variables."""
from __future__ import annotations

from typing import TYPE_CHECKING
import dataclasses

from ._abc import Indexer
from ._fragments import _variable_axes, variable_fragments

if TYPE_CHECKING:
    import numpy

    from ..collection import Collection
    from ..dataset import Dataset
    from ._fragments import Fragments


@dataclasses.dataclass
class VariableIndexer(Indexer):
    """Index collection rows by the values of variables.

    Each variable gives a field of the same name. A one-dimensional variable
    has one value per row. A two-dimensional variable has one value at each
    position along its other dimension, so a row can have several values.
    Two-dimensional variables must share this dimension, and their values at
    the same position are indexed together.

    A fill value or NaT excludes the entire row for a one-dimensional
    variable, or the corresponding position for a two-dimensional variable.

    Args:
        variables: Names of the variables to index, in field order. The
            sequence must be nonempty and contain no duplicates.
        path: Path of the index file.
        filesystem: File system storing the index file. Defaults to the
            local file system.

    Raises:
        TypeError: If ``variables`` is a string.
        ValueError: If ``variables`` is empty or contains duplicate names.
    """

    def field_types(self, collection: Collection) -> dict[str, numpy.dtype]:
        """Return the field names and types for a collection.

        Args:
            collection: Collection containing the variables to index.

        Returns:
            Mapping of variable names to their NumPy data types, in
            ``variables`` order.

        Raises:
            ValueError: If the variables have incompatible dimensions.
        """
        selected = [
            collection.metadata.variables[name] for name in self.variables
        ]
        _variable_axes(selected, collection.dimension)
        return super().field_types(collection)

    def extract(self, ds: Dataset, *, dimension: str) -> Fragments:
        """Group consecutive rows by the values of the variables.

        Args:
            ds: Partition dataset containing the variables to index.
            dimension: Row dimension of the collection.

        Returns:
            :class:`~zcollection.indexers.Fragments` with the field values of
            each group.
        """
        return variable_fragments(ds,
                                  variables=self.variables,
                                  dimension=dimension)
