# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Fragment extraction, field type validation and custom indexers."""

import copy
import dataclasses

import numpy
import pyarrow
import pyarrow.compute
import pytest
import xarray

from zcollection import (
    Dataset,
    PartitionErrors,
    create_collection,
    partitioning,
    storage,
)
from zcollection.indexers import (
    Fragments,
    Indexer,
    VariableIndexer,
    variable_fragments,
)

from .data import PAIR, orbits


@pytest.mark.parametrize(('names', 'starts', 'stops'), [
    (('mode', ), [0, 3, 4], [3, 4, 5]),
    (('mode', 'station', 'active'), [0, 1, 2, 3, 4], [1, 2, 3, 4, 5]),
])
def test_fragments_follow_changes_in_any_key(names, starts, stops):
    """A new fragment starts wherever any key component changes."""
    source = xarray.Dataset({
        'mode': ('sample', ['a', 'a', 'a', 'b', 'a']),
        'station': ('sample', numpy.array([8, 8, 4, 4, 8], dtype='uint16')),
        'active': ('sample', [False, True, True, True, False]),
    })
    ds = Dataset.from_xarray(source, delayed=False)
    fragments = variable_fragments(ds, names, 'sample')
    numpy.testing.assert_array_equal(fragments.starts, starts)
    numpy.testing.assert_array_equal(fragments.stops, stops)
    assert tuple(fragments.fields) == names
    for name in names:
        numpy.testing.assert_array_equal(fragments.fields[name],
                                         source[name].values[starts],
                                         strict=True)


@pytest.mark.parametrize(('rows', 'expected'), [
    pytest.param([0, 1, 2, 3], [(0, 1, 1, 3), (1, 3, 1, 4), (3, 4, 1, 5)],
                 id='three-passes'),
    pytest.param([1, 2], [(0, 2, 1, 4)], id='constant-pair'),
    pytest.param([1, 5], [(0, 1, 1, 4), (1, 2, 2, 4)], id='cycle-change-only'),
    pytest.param([1, 3, 2], [(0, 1, 1, 4), (1, 2, 1, 5), (2, 3, 1, 4)],
                 id='return-to-first-pair'),
    pytest.param([], [], id='empty-partition'),
])
def test_fragments_by_cycle_and_pass(rows, expected):
    """Consecutive rows with the same cycle and pass form one fragment,
    preserving source dtypes. Empty partitions yield no fragments."""
    source = orbits()[['cycle_number', 'pass_number']].isel(line=rows)
    ds = Dataset.from_xarray(source, delayed=False)
    fragments = variable_fragments(ds, PAIR, 'line')
    assert set(fragments.fields) == {'cycle_number', 'pass_number'}
    for name, values in fragments.fields.items():
        assert values.dtype == source[name].dtype
    assert list(
        zip(fragments.starts,
            fragments.stops,
            fragments.fields['cycle_number'],
            fragments.fields['pass_number'],
            strict=True)) == expected


@pytest.mark.parametrize(('values', 'direct', 'grouped'), [
    (['B', 'B', 'A', 'B'], [
        (('B', ), slice(0, 2)), (('A', ), slice(2, 3)), (('B', ), slice(3, 4))
    ], [(('B', ), [slice(0, 2), slice(3, 4)]), (('A', ), [slice(2, 3)])]),
    ([], [], []),
])
def test_fragment_iteration_and_grouping(values, direct, grouped):
    """Fragments can be iterated repeatedly in stored order or grouped by key in
    order of first occurrence."""
    source = xarray.Dataset(
        {'mode': ('sample', numpy.array(values, dtype='U1'))})
    fragments = variable_fragments(Dataset.from_xarray(source, delayed=False),
                                   ('mode', ), 'sample')
    assert list(fragments) == direct
    assert list(fragments.by_value()) == grouped
    assert list(fragments) == direct


def test_fragments_equality_checks_bounds_and_fields():
    """Fragment equality compares bounds, field names and order, dtypes and key
    values."""
    fields = {
        'station': numpy.array(['A', 'A']),
        'mode': numpy.array([1, 2], dtype='int16')
    }
    left = Fragments(numpy.array([0, 3]), numpy.array([2, 4]), fields)
    right = copy.deepcopy(left)
    assert left == right

    assert left != dataclasses.replace(right, starts=numpy.array([1, 3]))
    assert left != dataclasses.replace(right, stops=numpy.array([2, 5]))
    assert left != dataclasses.replace(right,
                                       fields={
                                           **fields, 'station':
                                           numpy.array(['A', 'B'])
                                       })
    assert left != dataclasses.replace(right,
                                       fields={
                                           **fields, 'mode':
                                           fields['mode'].astype('int32')
                                       })
    assert left != dataclasses.replace(right,
                                       fields={
                                           'mode': fields['mode'],
                                           'station': fields['station']
                                       })
    assert left != dataclasses.replace(right,
                                       fields={
                                           'station': fields['station'],
                                           'code': fields['mode']
                                       })


def test_mask_in_any_1d_key_variable_splits_fragments():
    """A masked value in any 1D key variable excludes its row and interrupts a
    contiguous interval of matching keys."""
    source = xarray.Dataset({
        'mode': ('row', [1, -1, 1, 1, 1, 1, -1]),
        'station': ('row', [-1, 5, 5, 5, -1, 5, 5]),
    })
    for name in ('mode', 'station'):
        source[name].encoding['_FillValue'] = -1
    ds = Dataset.from_xarray(source, delayed=False)
    assert list(variable_fragments(ds, ('mode', 'station'), 'row')) == [
        ((1, 5), slice(2, 4)),
        ((1, 5), slice(5, 6)),
    ]


def test_variable_fragments_requires_row_dimension():
    """``variable_fragments`` requires the row dimension."""
    source = xarray.Dataset({'quality': (('channel', 'line'), [[1, 1, 2]])})
    ds = Dataset.from_xarray(source, delayed=False)
    with pytest.raises(TypeError, match='dimension'):
        variable_fragments(ds, ('quality', ), dimension=None)


def test_key_requires_row_dimension_in_empty_collection(tmp_path):
    """An indexed variable must use the row dimension, even in an empty
    collection."""
    source = xarray.Dataset({
        'line_id': ('num_lines', [10, 11]),
        'pixel_id': ('num_pixels', [0, 1]),
    })
    ds = Dataset.from_xarray(source, delayed=False)
    empty = create_collection('line_id', ds,
                              partitioning.Sequence(('line_id', )),
                              str(tmp_path / 'empty'))
    with pytest.raises(ValueError, match=r'pixel_id.*num_lines'):
        VariableIndexer(path=tmp_path / 'index',
                        variables=('pixel_id', )).update(empty,
                                                         distributed=False)


def test_update_rejects_empty_field_types(tmp_path, monkeypatch):
    """An empty field_types() result is rejected before reading any partition
    or writing an index file."""

    class KeylessIndexer(VariableIndexer):

        def field_types(self, collection):
            return {}

    ds = Dataset.from_xarray(xarray.Dataset({'day': ('line', [1])}),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)

    def unexpected_read(*args, **kwargs):
        pytest.fail('A partition was read without fields')

    monkeypatch.setattr(storage, 'read_partition', unexpected_read)
    index = KeylessIndexer(path=tmp_path / 'index.parquet',
                           variables=('day', ))
    with pytest.raises(ValueError, match='at least one field'):
        index.update(collection, distributed=False)
    assert not index.filesystem.exists(index.path)


@pytest.mark.parametrize('populated', [False, True],
                         ids=['empty', 'populated'])
@pytest.mark.parametrize(('key', 'dtype', 'message'), [
    ('station', 'object', r"'station'.*object"),
    ('station', numpy.dtypes.StringDType(coerce=False),
     r"coerce=False.*'station'"),
    ('station', numpy.dtypes.StringDType(na_object=None),
     r"na_object=None.*'station'"),
    ('temperature', 'float16', r"'temperature'.*float16"),
    ('temperature', 'float32', r"'temperature'.*float32"),
    ('temperature', 'float64', r"'temperature'.*float64"),
    ('signal', 'complex128', r"'signal'.*complex128"),
    ('date', 'datetime64[h]', r"datetime64\[h\].*'date'"),
    ('duration', 'timedelta64[3ms]', r"'duration'.*timedelta64\[3ms\]"),
    ('time', 'datetime64[6h]', r"'time'.*datetime64\[6h\]"),
])
def test_update_rejects_unsupported_key_types(tmp_path, monkeypatch, populated,
                                              key, dtype, message):
    """Unsupported key types are rejected before reading any partition or
    writing an index file."""

    class DerivedIndexer(VariableIndexer):

        def field_types(self, collection):
            return {key: numpy.dtype(dtype)}

    ds = Dataset.from_xarray(xarray.Dataset({'day': ('line', [1])}),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    if populated:
        collection.insert(ds, distributed=False)

    def unexpected_read(*args, **kwargs):
        pytest.fail(
            'update read a partition before validating the field types')

    monkeypatch.setattr(storage, 'read_partition', unexpected_read)
    index = DerivedIndexer(path=tmp_path / 'index.parquet',
                           variables=('day', ))
    with pytest.raises(TypeError, match=message):
        index.update(collection, distributed=False)
    assert not index.filesystem.exists(index.path)


@pytest.mark.parametrize(
    'name',
    ['__filename', '__fragment_index', '__batch_index', '__last_in_fragment'])
def test_update_rejects_reserved_scanner_names(tmp_path, monkeypatch, name):
    """Field names reserved by the PyArrow scanner are rejected before reading
    any partition or writing an index file."""

    class DerivedIndexer(VariableIndexer):

        def field_types(self, collection):
            return {name: collection.metadata.variables['day'].dtype}

    ds = Dataset.from_xarray(xarray.Dataset({'day': ('line', [1])}),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)

    def unexpected_load(*args, **kwargs):
        pytest.fail('update read a partition before validating the field name')

    monkeypatch.setattr(storage, 'read_partition', unexpected_load)
    index = DerivedIndexer(path=tmp_path / 'index.parquet',
                           variables=('day', ))
    with pytest.raises(ValueError, match=name):
        index.update(collection, distributed=False)
    assert not index.filesystem.exists(index.path)


@pytest.mark.parametrize('key', ['source_file', '__station'])
def test_reserved_scanner_name_allowed_as_input(tmp_path, key):
    """An input variable can use a name reserved by the scanner when the key
    field uses another name."""

    class SourceFileIndexer(VariableIndexer):

        def field_types(self, collection):
            return {key: collection.metadata.variables['__filename'].dtype}

        def extract(self, ds, *, dimension):
            fragments = super().extract(ds, dimension=dimension)
            return Fragments(fragments.starts, fragments.stops,
                             {key: fragments.fields['__filename']})

    ds = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', [1, 1, 1]),
        '__filename': ('line', ['a.nc', 'b.nc', 'a.nc']),
    }),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    index = SourceFileIndexer(path=tmp_path / 'index.parquet',
                              variables=('__filename', ))
    index.update(collection, distributed=False)
    assert index.fields == {key: pyarrow.string()}
    assert index._ipython_key_completions_() == [key]

    reopened = SourceFileIndexer.open(index.path)
    assert reopened.fields == index.fields
    with pytest.raises(TypeError):
        reopened.fields[key] = pyarrow.int32()
    assert reopened._ipython_key_completions_() == [key]
    result = reopened.query(reopened[key] == 'a.nc')
    assert list(result.partitions['day=1']) == [(('a.nc', ), slice(0, 1)),
                                                (('a.nc', ), slice(2, 3))]


@pytest.mark.parametrize('masked_column',
                         ['starts', 'stops', 'pass_number', 'cell', None])
def test_update_rejects_masks_in_extract_output(tmp_path, masked_column):
    """An update rejects a partition if ``extract()`` returns a masked bound or
    key value."""
    ds = Dataset.from_xarray(xarray.Dataset({'cycle': ('line', [1, 1])}),
                             delayed=False)
    collection = create_collection('cycle', ds,
                                   partitioning.Sequence(('cycle', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)

    def column(name, values, dtype):
        return numpy.ma.array(values,
                              dtype=dtype,
                              mask=[False, name == masked_column])

    class MaskIndexer(Indexer):

        def field_types(self, collection):
            return {
                'pass_number': numpy.dtype('int32'),
                'cell': pyarrow.binary(1)
            }

        def extract(self, ds, *, dimension):
            return Fragments(
                column('starts', [0, 1], 'int32'),
                column('stops', [1, 2], 'int32'), {
                    'pass_number': column('pass_number', [4, 777], 'int32'),
                    'cell': column('cell', [b'e', b's'], 'S1')
                })

    index = MaskIndexer(path=tmp_path / 'index', variables=('cycle', ))
    if masked_column is None:
        index.update(collection, distributed=False)
        assert list(index.for_partition('cycle=1')) == [
            ((4, b'e'), slice(0, 1)), ((777, b's'), slice(1, 2))
        ]
    else:
        with pytest.raises(PartitionErrors) as error:
            index.update(collection, distributed=False)
        assert tuple(error.value.failed) == ('cycle=1', )
        message = error.value.failed['cycle=1'].splitlines()[-1]
        expected = (f'Fragments.{masked_column}' if masked_column
                    in ('starts', 'stops') else f"field '{masked_column}'")
        assert f'Masked value in {expected}' in message


@pytest.mark.parametrize(('stop', 'fields', 'diagnostic'), [
    pytest.param(0, {'day': numpy.array([2], dtype='int32')},
                 'Invalid fragment bounds',
                 id='zero-length'),
    pytest.param(2, {'day': numpy.array([2], dtype='int32')},
                 'Invalid fragment bounds',
                 id='past-end'),
    pytest.param(1, {}, 'do not match field_types()', id='missing-key'),
    pytest.param(1, {'day': numpy.array([2], dtype='float64')},
                 "Field 'day'",
                 id='wrong-dtype'),
    pytest.param(1, {'day': numpy.array([2], dtype='int64')},
                 "Field 'day'",
                 id='wrong-width'),
    pytest.param(1, {'day': numpy.array([2], dtype='uint32')},
                 "Field 'day'",
                 id='wrong-sign'),
])
def test_update_rejects_invalid_fragments(tmp_path, stop, fields, diagnostic):
    """Invalid fragments returned by ``extract()`` cause the partition to fail
    and leave the index file unchanged."""

    class DayIndexer(VariableIndexer):

        def extract(self, ds, *, dimension):
            if ds['day'].values[0] == 2:
                return Fragments(numpy.array([0]), numpy.array([stop]), fields)
            return super().extract(ds, dimension=dimension)

    ds = Dataset.from_xarray(xarray.Dataset(
        {'day': ('line', numpy.array([1, 2], dtype='int32'))}),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    index = DayIndexer(path=tmp_path / 'days.parquet', variables=('day', ))
    index.update(collection, selected_partitions=['day=1'], distributed=False)
    published = index.filesystem.cat_file(index.path)

    with pytest.raises(PartitionErrors) as error:
        index.update(collection,
                     selected_partitions=['day=2'],
                     distributed=False)
    assert tuple(error.value.failed) == ('day=2', )
    assert diagnostic in error.value.failed['day=2'].splitlines()[-1]
    assert index.filesystem.cat_file(index.path) == published
    reopened = DayIndexer.open(index.path)
    assert list(reopened.for_partition('day=1')) == [((1, ), slice(0, 1))]


def test_group_by_complete_key():
    """``by_value()`` groups slices by the complete key, in order of first
    occurrence."""
    source = xarray.Dataset({
        'cycle': ('line', [1, 2, 1]),
        'pass': ('line', [4, 4, 4])
    })
    fragments = variable_fragments(Dataset.from_xarray(source, delayed=False),
                                   ('cycle', 'pass'), 'line')
    assert list(fragments.by_value()) == [((1, 4), [slice(0, 1),
                                                    slice(2, 3)]),
                                          ((2, 4), [slice(1, 2)])]


def test_query_uses_schema_even_on_empty_index(tmp_path):
    """Queries on an empty index file return empty selections for known fields
    and reject unknown fields."""
    ds = Dataset.from_xarray(xarray.Dataset(
        {'mode': ('line', numpy.array([], dtype='int32'))}),
                             delayed=False)
    collection = create_collection('mode', ds, partitioning.Sequence(
        ('mode', )), str(tmp_path / 'source'))
    index = VariableIndexer(path=tmp_path / 'index', variables=('mode', ))
    index.update(collection, distributed=False)
    assert index.query(pyarrow.compute.field('mode') == 4).partitions == {}
    with pytest.raises(pyarrow.ArrowInvalid, match='typo'):
        index.query(pyarrow.compute.field('typo') == 4)


def test_read_slices_merges_intervals():
    """``read_slices()`` merges overlapping and adjacent intervals, while
    iteration keeps every fragment."""
    # Unordered, nested, duplicate, overlapping and adjacent intervals,
    # followed by a gap.
    bounds = [(4, 6), (0, 3), (1, 2), (0, 3), (2, 4), (7, 8)]
    starts, stops = zip(*bounds, strict=True)
    fields = {'cell': numpy.array(['a', 'b', 'c', 'd', 'e', 'f'])}
    fragments = Fragments(numpy.array(starts), numpy.array(stops), fields)
    assert list(fragments.read_slices()) == [slice(0, 6), slice(7, 8)]
    assert list(fragments) == [
        ((key, ), slice(*span))
        for key, span in zip(fields['cell'], bounds, strict=True)
    ]
