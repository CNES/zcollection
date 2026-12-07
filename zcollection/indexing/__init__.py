# Copyright (c) 2023 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""
Deprecated indexing API
=======================

This module is deprecated. Use the indexers described in
:doc:`/indexers` instead.
"""
import os
import warnings

# Attribute the warning to the code that imports this module, skipping the
# frames of this package and of the import machinery.
warnings.warn(
    'zcollection.indexing is deprecated. Use zcollection.indexers instead.',
    DeprecationWarning,
    skip_file_prefixes=(os.path.dirname(__file__), '<frozen importlib'))

try:
    from .abc import Indexer, QueryDict, Scalar
    __all__ = ('Indexer', 'QueryDict', 'Scalar')
except ImportError:  # pragma: no cover
    warnings.warn(
        'Install PyArrow to use the indexing capabilities of zcollection.',
        stacklevel=2)
