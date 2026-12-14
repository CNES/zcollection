# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Arrow key types, queries and Parquet row groups."""

import numpy
import pyarrow
import pyarrow.compute
import pyarrow.parquet
import pytest
import xarray

from zcollection import (
    Array,
    Dataset,
    PartitionErrors,
    create_collection,
    partitioning,
)
from zcollection.indexers import (
    Fragments,
    Indexer,
    VariableIndexer,
    geohash_filter,
)
from zcollection.tests.cluster import dask_client, dask_cluster  # noqa: F401

from .._parquet import (
    _FRAGMENTS_PER_ROW_GROUP,
    _field_values,
    _fragment_batch,
    _resolve_field_types,
)


def test_fixed_width_geohash_queries():
    """Fixed-width input can contain both exact codes and shorter prefixes."""
    cells = pyarrow.array([b'u09tv', b'u09zz', b'ez000'],
                          type=pyarrow.binary(5))
    table = pyarrow.table({'cell': cells})
    for codes, expected in [
        ([b'u09tv', b'ez000', b'u09tv'], [b'u09tv', b'ez000']),
        ([b'u09', b'ez000'], [b'u09tv', b'u09zz', b'ez000']),
    ]:
        where = geohash_filter('cell',
                               numpy.array(codes, dtype='S5'),
                               precision=5)
        assert table.filter(where)['cell'].to_pylist() == expected

    with pytest.raises(ValueError, match='Invalid GeoHash code'):
        geohash_filter('cell', numpy.array([b'u09!z']), precision=5)


@pytest.mark.parametrize('sizes', [(20_000, 50_000), (50_000, 20_000)])
def test_stored_bounds_are_int64_in_either_partition_order(tmp_path, sizes):
    """Row bounds are stored as int64 regardless of the integer dtype returned
    by ``extract()`` for each partition or the order of the partitions."""

    class WholePartitionIndexer(Indexer):

        def extract(self, ds, *, dimension):
            days = ds['day'].values
            dtype = numpy.int16 if len(days) <= numpy.iinfo(
                numpy.int16).max else numpy.int32
            return Fragments(numpy.array([0], dtype),
                             numpy.array([len(days)], dtype),
                             {'day': days[:1]})

    days = numpy.repeat(numpy.array([1, 2], dtype='uint8'), sizes)
    ds = Dataset.from_xarray(xarray.Dataset({'day': ('line', days)}),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    index = WholePartitionIndexer(path=tmp_path / 'days.parquet',
                                  variables=('day', ))
    index.update(collection, distributed=False)

    schema = pyarrow.parquet.read_schema(index.path)
    assert schema.field('start').type == schema.field(
        'stop').type == pyarrow.int64()
    assert schema.field('day').type == pyarrow.uint8()
    reopened = WholePartitionIndexer.open(index.path)
    for day, size in enumerate(sizes, start=1):
        assert list(reopened.for_partition(f"day={day}")) == [((day, ),
                                                               slice(0, size))]


@pytest.mark.parametrize('unit', ['s', 'D'])
def test_update_reports_nat_in_extracted_key(tmp_path, unit):
    """A NaT returned by extract() names its field and partition."""
    dates = numpy.array(['2026-01-01', 'NaT'], dtype=f'datetime64[{unit}]')

    class DateIndexer(Indexer):

        def field_types(self, collection):
            return {'day': dates.dtype}

        def extract(self, ds, *, dimension):
            return Fragments(numpy.array([0, 1]), numpy.array([1, 2]),
                             {'day': dates})

    source = Dataset([Array('p', numpy.array([1, 1]), ('line', ))])
    collection = create_collection('p', source, partitioning.Sequence(('p', )),
                                   str(tmp_path / 'source'))
    collection.insert(source, distributed=False)
    index = DateIndexer(path=tmp_path / 'dates.parquet', variables=('p', ))

    with pytest.raises(PartitionErrors) as error:
        index.update(collection, distributed=False)
    diagnostic = error.value.failed['p=1']
    assert "NaT in field 'day' for partition 'p=1'" in diagnostic


def test_date32_key_range(tmp_path):
    """Date keys at the limits of the date32 range are preserved. An
    out-of-range date causes the index update to fail for its partition
    without changing the existing index file."""
    minimum, maximum = -(2**31), 2**31 - 1
    dates = numpy.array([minimum, maximum, minimum - 1, maximum + 1],
                        dtype='datetime64[D]')
    source = Dataset([
        Array('day', numpy.array([1, 1, 2, 3]), ('line', )),
        Array('date', dates, ('line', ))
    ])
    collection = create_collection('day', source,
                                   partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(source, distributed=False)
    index = VariableIndexer(path=tmp_path / 'dates.parquet',
                            variables=('date', ))
    index.update(collection, selected_partitions=['day=1'], distributed=False)

    for path, invalid in [('day=2', minimum - 1), ('day=3', maximum + 1)]:
        with pytest.raises(PartitionErrors) as error:
            index.update(collection,
                         selected_partitions=[path],
                         distributed=False)
        assert tuple(error.value.failed) == (path, )
        assert str(invalid) in error.value.failed[path]

    reopened = VariableIndexer.open(index.path)
    numpy.testing.assert_array_equal(
        reopened.for_partition('day=1').fields['date'], dates[:2], strict=True)
    assert list(reopened.query(
        pyarrow.compute.scalar(True)).partitions) == ['day=1']


def test_index_equality_across_parquet_row_groups(tmp_path):
    """Equality and queries do not depend on how the index file is split into
    row groups."""
    ds = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', [1, 1, 1, 2, 2]),
        'valid': ('line', [True, False, True, False, True]),
    }),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    index = VariableIndexer(path=tmp_path / 'original.parquet',
                            variables=('valid', ))
    index.update(collection, distributed=False)

    table = pyarrow.parquet.read_table(index.path)
    copy = tmp_path / 'two_rows_per_group.parquet'
    pyarrow.parquet.write_table(table, copy, row_group_size=2)
    reopened = VariableIndexer.open(copy)
    assert reopened == index
    assert reopened.for_partition('day=1') == index.for_partition('day=1')
    assert list(
        reopened.query(
            pyarrow.compute.field('valid')).partitions['day=1']) == [
                ((True, ), slice(0, 1)), ((True, ), slice(2, 3))
            ]

    changed = table.set_column(
        0, 'valid', pyarrow.array([True, False, True, False, False]))
    pyarrow.parquet.write_table(changed,
                                tmp_path / 'changed.parquet',
                                row_group_size=2)
    assert VariableIndexer.open(tmp_path / 'changed.parquet') != index


def test_for_partition_orders_all_columns_stably(tmp_path):
    """Partition lookups return fragments in start-row order, preserving
    extraction order for equal starts and retaining field dtypes."""

    class UnsortedIndexer(Indexer):

        def field_types(self, collection):
            return {
                'cell': numpy.dtype('S1'),
                'pass_number': numpy.dtype('uint16')
            }

        def extract(self, ds, *, dimension):
            fields = {
                'cell': numpy.array([b'A', b'A', b'B', b'C'], dtype='S1'),
                'pass_number': numpy.array([4, 5, 6, 7], dtype='uint16')
            }
            return Fragments(numpy.array([0, 5, 2, 0]),
                             numpy.array([2, 7, 5, 1]), fields)

    ds = Dataset.from_xarray(xarray.Dataset(
        {'day': ('line', numpy.ones(7, dtype='int32'))}),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    index = UnsortedIndexer(path=tmp_path / 'index.parquet',
                            variables=('day', ))
    index.update(collection, distributed=False)

    result = UnsortedIndexer.open(index.path).for_partition('day=1')
    assert list(result) == [
        ((b'A', 4), slice(0, 2)),
        ((b'C', 7), slice(0, 1)),
        ((b'B', 6), slice(2, 5)),
        ((b'A', 5), slice(5, 7)),
    ]
    assert result.fields['cell'].dtype == numpy.dtype('S1')
    assert result.fields['pass_number'].dtype == numpy.dtype('uint16')


@pytest.mark.parametrize(('offset', 'length'), [(0, 3), (1, 2), (3, 0)])
def test_fixed_binary_view(offset, length):
    """Fixed-width binary keys are returned as read-only views of the Arrow
    buffer, including when reading a slice."""
    values = numpy.array([b's1234', b'e\x00xyz', b's0000'], dtype='S5')
    column = pyarrow.array(values,
                           type=pyarrow.binary(5)).slice(offset, length)
    result = _field_values(column, values.dtype)
    numpy.testing.assert_array_equal(result,
                                     values[offset:offset + length],
                                     strict=True)
    assert not result.flags.writeable
    if length:
        assert numpy.shares_memory(result, column.buffers()[1])


@pytest.mark.parametrize('offset', [0, 1], ids=['aligned', 'misaligned'])
def test_arrow_columns_share_only_aligned_integer_buffers(offset):
    """Aligned NumPy integer buffers are reused by Arrow; misaligned buffers are
    copied without changing their values."""

    def array(values, dtype):
        buffer = bytearray(len(values) * numpy.dtype(dtype).itemsize + offset)
        result = numpy.ndarray(len(values),
                               dtype=dtype,
                               buffer=buffer,
                               offset=offset)
        result[:] = values
        return result

    starts, stops = array([0, 1], 'int64'), array([1, 2], 'int64')
    quality = array([7, 256], 'int32')
    batch = _fragment_batch('day=1',
                            Fragments(starts, stops, {'quality': quality}),
                            _resolve_field_types({'quality': quality.dtype}))
    for name, source in (('start', starts), ('stop', stops), ('quality',
                                                              quality)):
        view = batch.column(name).to_numpy(zero_copy_only=True)
        assert view.flags.aligned
        assert numpy.shares_memory(view, source) == (offset == 0)
        numpy.testing.assert_array_equal(view, source, strict=True)


@pytest.mark.usefixtures('dask_client')
def test_exact_binary_key_rejects_short_value(tmp_path):
    """A short fixed-width binary value causes a partition to fail with or
    without Dask, leaving the index file unchanged."""

    class CellIndexer(VariableIndexer):

        def field_types(self, collection):
            return {'cell': pyarrow.binary(5)}

    source = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', [1, 2, 3, 4]),
        'cell':
        ('line', numpy.array([b'PARIS', b'AB', b'LILLE', b'BREST'],
                             dtype='S5')),
    }),
                                 delayed=False)
    collection = create_collection('day', source,
                                   partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(source, distributed=False)
    for distributed in (False, True):
        index = CellIndexer(path=tmp_path / f"cells-{distributed}.parquet",
                            variables=('cell', ))
        index.update(collection,
                     selected_partitions=['day=3'],
                     distributed=distributed)
        published = index.filesystem.cat_file(index.path)
        with pytest.raises(PartitionErrors) as error:
            index.update(collection, distributed=distributed)
        assert tuple(error.value.failed) == ('day=2', )
        if not distributed:
            assert 'day=4' in error.value.not_attempted
        assert 'exactly 5 bytes' in error.value.failed['day=2']
        assert index.filesystem.cat_file(index.path) == published


def test_partial_update_rejects_changed_arrow_type(tmp_path, monkeypatch):
    """A partial update rejects a change in a field's Arrow type even when its
    NumPy dtype is unchanged, and preserves the index file."""
    source = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', [1, 2]),
        'station': ('line', numpy.array([b'AB', b'PARIS'], dtype='S5')),
    }),
                                 delayed=False)
    collection = create_collection('day', source,
                                   partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(source, distributed=False)
    index = VariableIndexer(path=tmp_path / 'stations.parquet',
                            variables=('station', ))
    index.update(collection, distributed=False)
    reopened = VariableIndexer.open(index.path)
    # Both declarations expect NumPy S5. Only the Arrow column type changes.
    monkeypatch.setattr(reopened, 'field_types',
                        lambda collection: {'station': pyarrow.binary(5)})
    with pytest.raises(
            ValueError,
            match=(r"Arrow type mismatch for field 'station': "
                   r'index file has binary, '
                   r'expected fixed_size_binary\[5\] for this collection')):
        reopened.update(collection,
                        selected_partitions=['day=2'],
                        distributed=False)

    assert pyarrow.parquet.read_schema(
        index.path).field('station').type == pyarrow.binary()
    assert list(VariableIndexer.open(index.path).for_partition('day=1')) == [
        ((b'AB', ), slice(0, 1))
    ]


@pytest.mark.parametrize(('keys', 'dtype', 'arrow_type'), [
    ((b'S', b'PARIS', b'A\x00B', b''), 'S5', pyarrow.binary()),
    (('A', 'Île🌊', 'A\x00B', ''), 'U5', pyarrow.string()),
],
                         ids=['binary', 'unicode'])
def test_text_and_binary_keys_round_trip(tmp_path, keys, dtype, arrow_type):
    """Text and binary keys retain their values when read and queried, including
    embedded NULs, empty values and non-ASCII text."""
    stations = numpy.array([keys[0], *keys], dtype=dtype)
    ds = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', numpy.ones(len(stations), dtype='int32')),
        'station': ('line', stations),
    }),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    index = VariableIndexer(path=tmp_path / 'stations.parquet',
                            variables=('station', ))
    index.update(collection, distributed=False)
    for handle in (index, VariableIndexer.open(index.path)):
        fragments = handle.for_partition('day=1')
        assert fragments.fields['station'].dtype == stations.dtype
        spans = [slice(0, 2), slice(2, 3), slice(3, 4), slice(4, 5)]
        assert list(fragments) == [
            ((key, ), span) for key, span in zip(keys, spans, strict=True)
        ]
        for (station, ), span in fragments:
            assert list(
                handle.query(pyarrow.compute.field('station') == station)) == [
                    ((('day', 1), ), span)
                ]

    assert pyarrow.parquet.read_schema(
        index.path).field('station').type == arrow_type


@pytest.mark.parametrize('dtype', ['U258', 'T'])
def test_large_unicode_key_column_fits_one_record_batch(dtype):
    """A large text key column builds a single record batch with its values
    intact."""
    key = '🌊' * 256 + '\0B'
    rows = numpy.arange(16384)
    values = numpy.broadcast_to(numpy.array(key, dtype=dtype), rows.shape)
    batch = _fragment_batch('day=1',
                            Fragments(rows, rows + 1, {'station': values}),
                            _resolve_field_types({'station': values.dtype}))
    assert batch.num_rows == rows.size
    assert pyarrow.compute.all(
        pyarrow.compute.equal(batch.column('station'), key)).as_py()


def test_for_partition_handles_uint64_partition_keys(tmp_path):
    """Partition lookups support uint64 partition keys above the int64 range
    and reject non-canonical paths or out-of-range keys."""
    large_id = 2**63 + 1
    source = Dataset.from_xarray(xarray.Dataset({
        'id': ('line', numpy.array([1, large_id, large_id], dtype='uint64')),
        'value': ('line', [10, 20, 20]),
    }),
                                 delayed=False)
    layout = partitioning.Sequence(('id', ), dtype=('uint64', ))
    collection = create_collection('id', source, layout,
                                   str(tmp_path / 'source'))
    collection.insert(source, distributed=False)
    index = VariableIndexer(path=tmp_path / 'index.parquet',
                            variables=('value', ))
    index.update(collection, distributed=False)

    # Keep both partition IDs in one row group to exercise filtering within it.
    assert pyarrow.parquet.read_metadata(index.path).num_row_groups == 1
    reopened = VariableIndexer.open(index.path)
    assert list(reopened.for_partition('id=1')) == [((10, ), slice(0, 1))]
    assert list(reopened.for_partition(f"id={large_id}")) == [((20, ),
                                                               slice(0, 2))]
    with pytest.raises(ValueError, match='relative partition path'):
        reopened.for_partition('id=01')
    for invalid in ('id=-1', f"id={2**64}"):
        with pytest.raises(ValueError, match=invalid):
            reopened.for_partition(invalid)


def test_query_spans_row_groups(tmp_path):
    """A query collects all matching fragments across row groups, accepts field
    names and positions, and rejects storage columns."""
    # Day 1 continues into the second Parquet row group.
    count = _FRAGMENTS_PER_ROW_GROUP + 2
    days = numpy.ones(count + 1, dtype='int32')
    days[-1] = 2
    ds = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', days),
        'start': ('line', numpy.full(count + 1, 42, dtype='int32')),
        'row': ('line', numpy.arange(count + 1)),
    }),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    owner = VariableIndexer(path=tmp_path / 'index.parquet',
                            variables=('start', 'row'))
    owner.update(collection, distributed=False)
    reopened = VariableIndexer.open(owner.path)
    where = pyarrow.compute.field('start') == 42
    selection = reopened.query(where)
    assert list(selection) == [((('day', 1), ), slice(0, count)),
                               ((('day', 2), ), slice(0, 1))]
    assert len(selection.partitions['day=1'].starts) == count
    assert list(
        reopened.query(pyarrow.compute.field(0) == 42)) == list(selection)
    with pytest.raises(pyarrow.ArrowInvalid, match='stop'):
        reopened.query(pyarrow.compute.field('stop') == 42)

    assert not reopened.query(pyarrow.compute.field('start') == 99).partitions
