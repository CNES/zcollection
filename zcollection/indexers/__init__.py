# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Build Parquet index files for selecting collection rows by key."""

from ._abc import Indexer
from ._fragments import Fragments, IndexSelection, variable_fragments
from ._variable import VariableIndexer

__all__ = ('Fragments', 'IndexSelection', 'Indexer', 'VariableIndexer',
           'variable_fragments')
