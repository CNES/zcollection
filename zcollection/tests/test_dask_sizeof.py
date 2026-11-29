# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Check Dask estimates without changing Python's object sizes."""

import sys

import dask
import dask.array
from dask.sizeof import sizeof
import numpy
import pytest

from .. import Array, Dataset, DelayedArray


def test_sizeof_counts_materialized_variables():
    """Include array buffer sizes in estimates for variables and datasets."""
    values = numpy.arange(1024, dtype='int64')
    variable = Array('v', values, ('line', ))
    other = Array('w', values.copy(), ('line', ))
    dataset = Dataset([variable, other])

    assert sizeof(variable) == sys.getsizeof(variable) + sizeof(values)
    assert sizeof(dataset) - sys.getsizeof(dataset) == sizeof(
        variable) + sizeof(other)
    assert sys.getsizeof(variable) < values.nbytes
    assert sys.getsizeof(dataset) < values.nbytes
    assert dataset.nbytes == values.nbytes * 2
    assert variable.array is values


def test_sizeof_uses_dasks_estimate_for_a_broadcast_array():
    """Use Dask's size estimate for the buffer of a broadcast array."""
    values = numpy.broadcast_to(numpy.array([1], dtype='int64'), (1024, ))
    variable = Array('v', values, ('line', ))

    assert sizeof(variable) == sys.getsizeof(variable) + sizeof(values)


def test_sizeof_leaves_delayed_variables_and_datasets_shallow():
    """Use shallow size estimates for lazy data without computing it."""

    @dask.delayed
    def read():
        pytest.fail('Size estimation triggered the lazy task')

    data = dask.array.from_delayed(read(), shape=(1024, ), dtype='int64')
    variable = DelayedArray('v', data, ('line', ))
    dataset = Dataset([variable])

    assert sizeof(variable) == sys.getsizeof(variable)
    assert sizeof(dataset) == sys.getsizeof(dataset)
    assert dataset.nbytes == 1024 * numpy.dtype('int64').itemsize
