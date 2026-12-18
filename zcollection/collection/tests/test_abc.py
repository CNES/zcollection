# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Checks shared by collections and views."""
from typing import Any

import numcodecs
import numpy
import pytest

from ... import meta, view
from ...tests.data import KEYS, create_target
from ...tests.fs import local_fs  # noqa: F401
from ..abc import _check_fill_values, _check_schema


def _schema(chunks: Any = -1) -> meta.DatasetSchema:
    """Return a schema with a ``row`` and a ``pixel`` dimension."""
    dimensions = [
        meta.Dimension('row', -1),
        meta.Dimension('pixel', 600, chunks),
    ]
    return meta.DatasetSchema(dimensions=dimensions, variables=[])


@pytest.mark.parametrize(('size', 'message'),
                         [(-1, "'pixel' is declared without a size"),
                          (0, "'pixel' must have a positive size")])
def test_a_dimension_without_a_positive_size_is_refused(
        size: int, message: str) -> None:
    """Only the partitioned dimension can have a size that is not positive."""
    schema = _schema()
    _check_schema(schema, 'row')
    schema.dimensions['pixel'].value = size

    with pytest.raises(ValueError, match=message):
        _check_schema(schema, 'row')


@pytest.mark.parametrize('chunks', [-1, 10])
def test_a_valid_chunk_size_is_accepted(chunks: int) -> None:
    """A chunk size is a positive int or ``-1``."""
    _check_schema(_schema(chunks), 'row')


@pytest.mark.parametrize('chunks', [0, -2, 150.0, numpy.int64(150), 'auto'])
def test_an_invalid_chunk_size_is_refused(chunks: object) -> None:
    """Any other chunk size is refused."""
    with pytest.raises(ValueError,
                       match="'pixel' must be a positive int or -1"):
        _check_schema(_schema(chunks), 'row')


def test_a_value_marking_an_absence_its_filters_lose_is_refused() -> None:
    """Filters must preserve the declared fill value."""
    codec = numcodecs.FixedScaleOffset(offset=0,
                                       scale=1000,
                                       dtype='f8',
                                       astype='i2')
    variable = meta.VariableSchema('value',
                                   'float64',
                                   dimensions=('row', ),
                                   fill_value=-999.0,
                                   filters=(codec, ))
    schema = meta.DatasetSchema(dimensions=[meta.Dimension('row', -1)],
                                variables=[variable])

    with pytest.raises(ValueError, match='marks an absence with'):
        _check_fill_values(schema)


#: The variable added to the view returned by :func:`target`.
OUTPUT = meta.VariableSchema('output', 'float64', dimensions=('row', ))


@pytest.fixture(params=['collection', 'view'])
def target(request, local_fs):  # noqa: F811
    """Return a collection with four partitions, or a view of it defining
    :data:`OUTPUT`."""
    result = create_target(request.param, local_fs)
    if isinstance(result, view.View):
        result.add_variable(OUTPUT, distributed=False)
    return result


#: A selection containing a variable that does not exist.
UNKNOWN = ('source', 'missing')

#: The error raised for :data:`UNKNOWN`.
REFUSED = "The variable 'missing' does not exist"


def test_load_refuses_an_unknown_variable(target) -> None:
    """``load`` refuses a selection naming an unknown variable."""
    with pytest.raises(ValueError, match=REFUSED):
        target.load(selected_variables=UNKNOWN, distributed=False)


def test_read_partition_refuses_an_unknown_variable(target) -> None:
    """``read_partition`` refuses a selection naming an unknown variable."""
    with pytest.raises(ValueError, match=REFUSED):
        target.read_partition(KEYS[0], selected_variables=UNKNOWN)


def test_map_refuses_an_unknown_variable(target) -> None:
    """``map`` refuses a selection naming an unknown variable."""
    with pytest.raises(ValueError, match=REFUSED):
        target.map(lambda ds: None, selected_variables=UNKNOWN)


def test_map_overlap_refuses_an_unknown_variable(target) -> None:
    """``map_overlap`` refuses a selection naming an unknown variable."""
    with pytest.raises(ValueError, match=REFUSED):
        target.map_overlap(lambda ds: None,
                           depth=1,
                           selected_variables=UNKNOWN)


def test_update_refuses_an_unknown_variable(target) -> None:
    """``update`` refuses a selection naming an unknown variable."""
    with pytest.raises(ValueError, match=REFUSED):
        target.update(lambda ds: {},
                      selected_variables=UNKNOWN,
                      distributed=False)


def test_a_selected_variable_of_a_view_or_its_reference_is_accepted(
        target) -> None:
    """A view selects its own variables and those of its reference."""
    names = ['source']
    if isinstance(target, view.View):
        names.append(OUTPUT.name)

    zds = target.load(selected_variables=names, distributed=False)

    assert zds is not None
    assert sorted(zds.variables) == sorted(names)
