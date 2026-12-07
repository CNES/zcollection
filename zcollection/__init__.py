# Copyright (c) 2023 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""
ZCollection
===========

Work with partitioned datasets stored as Zarr groups.
"""
from . import merging, migration, partitioning
from ._progress import progress
from .collection import Collection
from .collection.abc import (
    PartitionFilter,
    PartitionFilterCallback,
    RowSelection,
)
from .collection.callable_objects import (
    MapCallable,
    PartitionCallable,
    PartitionInfo,
    UpdateCallable,
)
from .convenience import (
    create_collection,
    create_view,
    open_collection,
    open_view,
)
from .dataset import Dataset, Expression
from .execution import PartitionErrors
from .meta import Attribute, DatasetSchema, Dimension, VariableSchema
from .storage import AbsentPartition
from .variable import Array, DelayedArray, Variable
from .variable.delayed_array import ModifiedVariableError
from .version import __version__
from .view import View, ViewReference, ViewUpdateCallable

# Register Dask size estimates at import time.
from . import _dask_sizeof as _dask_sizeof  # isort: skip

__all__ = (
    'AbsentPartition',
    'Array',
    'Attribute',
    'Collection',
    'Dataset',
    'DatasetSchema',
    'DelayedArray',
    'Dimension',
    'Expression',
    'MapCallable',
    'ModifiedVariableError',
    'PartitionCallable',
    'PartitionErrors',
    'PartitionFilter',
    'PartitionFilterCallback',
    'PartitionInfo',
    'RowSelection',
    'UpdateCallable',
    'Variable',
    'VariableSchema',
    'View',
    'ViewReference',
    'ViewUpdateCallable',
    '__version__',
    'create_collection',
    'create_view',
    'merging',
    'migration',
    'open_collection',
    'open_view',
    'partitioning',
    'progress',
    'version',
)
