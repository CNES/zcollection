# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Register Dask size estimates for ``Array`` and ``Dataset`` objects."""

import sys

from dask.sizeof import sizeof

from .dataset import Dataset
from .variable import Array


@sizeof.register(Array)
def _sizeof_array(variable: Array) -> int:
    """Return the shallow variable size plus Dask's array size estimate."""
    return sys.getsizeof(variable) + sizeof(variable.array)


@sizeof.register(Dataset)
def _sizeof_dataset(dataset: Dataset) -> int:
    """Estimate the size of a dataset, including its loaded variables.

    For lazy datasets, return only the shallow size of the dataset object.
    """
    size = sys.getsizeof(dataset)
    if dataset.delayed:
        # Dataset.nbytes describes the data after the graph is computed.
        return size
    return size + sum(
        sizeof(variable) for variable in dataset.variables.values())
