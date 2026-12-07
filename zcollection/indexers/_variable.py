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
    """Index collection rows using the values of existing variables.

    Each input variable contributes a field in ``variables`` order. A
    one-dimensional variable provides one value per row; a two-dimensional
    variable can associate a row with several keys. Two-dimensional inputs
    must share the same additional dimension.

    Only complete keys are indexed. A fill value or NaT in a one-dimensional
    variable excludes its row; in a two-dimensional variable, it excludes
    the corresponding position.

    Args:
        variables: Input variable names in key order, also used as the field
            names in queries. The sequence must be nonempty and unique.
        path: Path of the Parquet index file.
        filesystem: File system used for the index file. Defaults to local
            storage.

    Raises:
        TypeError: If ``variables`` is a string.
        ValueError: If ``variables`` is empty or contains duplicate names.
    """

    def key_schema(self, collection: Collection) -> dict[str, numpy.dtype]:
        """Validate input dimensions and declare the key fields.

        Args:
            collection: The collection providing variable dimensions and types.

        Returns:
            Input variable names in key order, mapped to their NumPy dtypes.

        Raises:
            ValueError: If input variables have incompatible dimensions.
        """
        selected = [
            collection.metadata.variables[name] for name in self.variables
        ]
        _variable_axes(selected, collection.dimension)
        return super().key_schema(collection)

    def extract(self, ds: Dataset, *, dimension: str) -> Fragments:
        """Group consecutive rows by the keys they contain.

        Args:
            ds: Partition dataset containing the indexed variables.
            dimension: Collection row dimension.

        Returns:
            One fragment for each contiguous interval of rows containing a key.
        """
        return variable_fragments(ds,
                                  variables=self.variables,
                                  dimension=dimension)
