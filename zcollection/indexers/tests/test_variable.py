# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Variable indexers and row selection across partitioning schemes."""

import numpy
import pyarrow
import pyarrow.compute
import pyarrow.dataset
import pyarrow.parquet
import pytest
import xarray

import zcollection
from zcollection import partitioning
from zcollection.indexers import VariableIndexer, variable_fragments

from . import data

PAIR = data.PAIR
LAYOUTS = {
    'date': partitioning.Date(('time', ), 'D'),
    'cycle': partitioning.Sequence(('cycle_number', )),
    'pair': partitioning.Sequence(PAIR),
    'group': partitioning.GroupedSequence(PAIR, size=3),
}


def load_ids(reader, selection):
    ds = reader.load(selected_rows=selection,
                     selected_variables=['source_id'],
                     distributed=False)
    return () if ds is None else tuple(ds['source_id'].values)


def collection_at(path, ds, layout):
    source = zcollection.Dataset.from_xarray(ds, delayed=False)
    collection = zcollection.create_collection('time', source, layout,
                                               str(path))
    if ds.sizes['line']:
        collection.insert(source, distributed=False)
    return collection


def test_passes_split_within_grouped_partition(tmp_path):
    """Passes within one grouped partition form separate fragments. An index
    file built from an empty selection differs from the full index until a
    full update."""
    # The first four observations are in cycle 1, with passes 3, 4, 4 and 5.
    source = data.orbits().isel(line=slice(0, 4))
    collection = collection_at(tmp_path / 'source', source, LAYOUTS['group'])
    path, = collection.partitions(relative=True)
    assert path == 'cycle_number=1/pass_number=3'

    indexer = VariableIndexer(path=tmp_path / 'a.parquet', variables=PAIR)
    assert indexer.update(collection, distributed=False) is None
    other = VariableIndexer(path=tmp_path / 'b.parquet', variables=list(PAIR))
    other.update(collection, selected_partitions=[], distributed=False)
    assert indexer != other
    other.update(collection, distributed=False)
    assert indexer == other
    assert list(indexer.for_partition(path)) == [
        ((1, 3), slice(0, 1)),
        ((1, 4), slice(1, 3)),
        ((1, 5), slice(3, 4)),
    ]


def test_masked_station_splits_row_intervals(tmp_path):
    """A masked value splits the interval of a 1D key and excludes its row from
    the loaded selection."""
    ds = xarray.Dataset({
        'time':
        ('line', numpy.arange(4) + numpy.datetime64('2020-01-01T12:00', 'm')),
        'source_id': ('line', numpy.arange(4)),
        'station': ('line', numpy.array(['A', 'A', '?', 'A'], dtype='U1')),
    })
    ds['station'].encoding['_FillValue'] = '?'
    collection = collection_at(tmp_path / 'source', ds, LAYOUTS['date'])
    source = collection.load(selected_partitions=[data.D1],
                             selected_variables=['station'],
                             distributed=False)
    numpy.testing.assert_array_equal(
        numpy.ma.getmaskarray(source['station'].values),
        [False, False, True, False])

    index = VariableIndexer(path=tmp_path / 'stations.parquet',
                            variables=('station', ))
    index.update(collection, distributed=False)
    assert list(index.for_partition(data.D1)) == [
        (('A', ), slice(0, 2)),
        (('A', ), slice(3, 4)),
    ]
    assert load_ids(
        collection,
        index.query(pyarrow.compute.field('station') == 'A')) == (0, 1, 3)


@pytest.mark.parametrize('mixed', [False, True], ids=['1d', '1d-and-2d'])
def test_variable_fragments_excludes_nan_source_components(mixed):
    """``variable_fragments`` excludes NaN components and keeps infinite
    values."""
    ds = xarray.Dataset(
        {'level': ('line', [1., 1., numpy.nan, 1., numpy.inf])})
    if mixed:
        ds['sample'] = (('line', 'channel'), [
            [12., numpy.nan, 14.],
            [numpy.nan, numpy.nan, 12.],
            [12., 14., 14.],
            [12., numpy.nan, -99.],
            [numpy.nan, numpy.nan, numpy.nan],
        ])
        ds['sample'].encoding['_FillValue'] = -99.
        variables = ('level', 'sample')
        expected = {
            (1., 12.): [slice(0, 2), slice(3, 4)],
            (1., 14.): [slice(0, 1)]
        }
    else:
        variables = ('level', )
        expected = {
            (1., ): [slice(0, 2), slice(3, 4)],
            (numpy.inf, ): [slice(4, 5)]
        }

    source = zcollection.Dataset.from_xarray(ds, delayed=False)
    fragments = variable_fragments(source, variables, dimension='line')
    assert dict(fragments.by_value()) == expected


@pytest.mark.parametrize(('name', 'dims', 'values'), [
    ('observed_at', ('line', ),
     numpy.array(['2020-01-01T10:00', 'NaT', '2020-01-01T10:00'],
                 dtype='datetime64[ns]')),
    ('delay', ('line', 'channel'),
     numpy.array([[5, 'NaT'], ['NaT', 'NaT'], ['NaT', 5]],
                 dtype='timedelta64[ms]')),
])
def test_variable_indexer_excludes_nat_components(tmp_path, name, dims,
                                                  values):
    """NaT values are excluded from 1D timestamp and 2D duration keys."""
    ds = xarray.Dataset({
        'time':
        ('line', numpy.arange(3) + numpy.datetime64('2020-01-01T12:00', 'm')),
        'source_id': ('line', numpy.arange(3)),
        name: (dims, values),
    })
    collection = collection_at(tmp_path / 'source', ds, LAYOUTS['date'])
    index = VariableIndexer(path=tmp_path / 'temporal.parquet',
                            variables=(name, ))
    index.update(collection, distributed=False)

    reopened = VariableIndexer.open(index.path)
    key = values.flat[0]
    fragments = reopened.for_partition(data.D1)
    assert list(fragments) == [((key, ), slice(0, 1)), ((key, ), slice(2, 3))]
    assert fragments.fields[name].dtype == values.dtype
    assert load_ids(collection,
                    reopened.query(pyarrow.compute.field(name) == key)) == (0,
                                                                            2)


def test_masked_components_keep_only_complete_channel_keys(tmp_path):
    """A key is indexed only where all its components are valid on the same
    channel."""
    ds = xarray.Dataset({
        'time':
        ('line', numpy.arange(5) + numpy.datetime64('2020-01-01T12:00', 'm')),
        'source_id': ('line', numpy.arange(5)),
        'mode': ('line', [5, 5, 5, 5, -1]),
        'station': (('line', 'channel'), [['A', '?'], ['?', 'A'], ['A', '?'],
                                          ['A', 'A'], ['A', 'A']]),
        'quality': (('line', 'channel'), [[1, 1], [1, 1], [-1, 1], [1, 1],
                                          [1, 1]]),
    })
    ds['quality'] = ds['quality'].transpose('channel', 'line')
    for name, fill in (('mode', -1), ('station', '?'), ('quality', -1)):
        ds[name].encoding['_FillValue'] = fill
    collection = collection_at(tmp_path / 'source', ds, LAYOUTS['date'])
    index = VariableIndexer(path=tmp_path / 'stations.parquet',
                            variables=('mode', 'station', 'quality'))
    index.update(collection, distributed=False)

    # On row 2 the valid station and quality belong to different channels.
    assert list(index.for_partition(data.D1)) == [
        ((5, 'A', 1), slice(0, 2)),
        ((5, 'A', 1), slice(3, 4)),
    ]
    assert load_ids(
        collection,
        index.query(pyarrow.compute.field('station') == 'A')) == (0, 1, 3)


@pytest.mark.parametrize('row_first', [True, False],
                         ids=['line-pixel', 'pixel-line'])
def test_row_indexed_under_each_station(tmp_path, row_first):
    """A row is indexed under every station present in its 2D values,
    regardless of axis order."""
    ds = xarray.Dataset({
        'day': ('line', [1, 1, 1]),
        'station': (('line', 'pixel'), [['A', 'A'], ['A', 'B'], ['B', 'B']]),
    })
    if not row_first:
        ds['station'] = ds['station'].transpose('pixel', 'line')
    source = zcollection.Dataset.from_xarray(ds, delayed=False)
    collection = zcollection.create_collection(
        'day',
        source,
        partitioning.Sequence(('day', )),
        str(tmp_path / 'source'),
    )
    collection.insert(source, distributed=False)

    index = VariableIndexer(path=tmp_path / 'stations.parquet',
                            variables=('station', ))
    index.update(collection, distributed=False)
    assert list(index.for_partition('day=1')) == [
        (('A', ), slice(0, 2)),
        (('B', ), slice(1, 3)),
    ]


@pytest.mark.parametrize(('variables', 'expected_keys'), [
    (('cycle_number', 'pass_number'), [(12, 3), (12, 4), (13, 4)]),
    (('pass_number', 'cycle_number'), [(3, 12), (4, 12), (4, 13)]),
])
def test_2d_values_paired_with_row_value(tmp_path, variables, expected_keys):
    """Each 2D value is paired with the 1D value on the same row, with fields in
    the declared variable order."""
    ds = xarray.Dataset({
        'time':
        ('line', numpy.arange(3) + numpy.datetime64('2020-01-01T12:00', 'm')),
        'cycle_number': ('line', numpy.array([12, 12, 13], dtype='uint64')),
        'pass_number':
        (('line', 'pixel'), numpy.array([[3, 3], [3, 4], [4, 4]],
                                        dtype='int16')),
    })
    collection = collection_at(tmp_path / 'source', ds, LAYOUTS['date'])
    index = VariableIndexer(path=tmp_path / 'pairs.parquet',
                            variables=variables)
    index.update(collection, distributed=False)

    fragments = index.for_partition(data.D1)
    spans = [slice(0, 2), slice(1, 2), slice(2, 3)]
    assert list(fragments) == list(zip(expected_keys, spans, strict=True))
    for name in variables:
        assert fragments.fields[name].dtype == ds[name].dtype


def test_1d_change_splits_constant_2d_key(tmp_path):
    """A change in a 1D key component starts a new fragment even when the 2D
    component remains constant."""
    source = data.dataset([(100, 1, 1, 4), (101, 1, 1, 4), (102, 1, 1, 5)])
    source['class_id'] = (('line', 'channel'), [[7, 7], [7, 7], [7, 7]])
    collection = collection_at(tmp_path / 'source', source, LAYOUTS['group'])
    index = VariableIndexer(path=tmp_path / 'classes.parquet',
                            variables=(*PAIR, 'class_id'))
    index.update(collection, distributed=False)

    reopened = VariableIndexer.open(index.path)
    assert list(reopened.for_partition(data.G1)) == [
        ((1, 4, 7), slice(0, 2)),
        ((1, 5, 7), slice(2, 3)),
    ]
    assert load_ids(
        collection,
        reopened.query(pyarrow.compute.field('pass_number') == 5)) == (102, )


def test_2d_values_paired_by_channel(tmp_path):
    """2D variables with different axis orders pair their values on the same
    channel."""
    ds = xarray.Dataset({
        'time': ('line', numpy.array(['2020-01-01'] * 3,
                                     dtype='datetime64[D]')),
        'state': (('line', 'channel'), [['A', 'B'], ['B', 'A'], ['A', 'A']]),
        'quality': (('line', 'channel'), [[1, 2], [2, 1], [2, 1]]),
    })
    ds['quality'] = ds['quality'].transpose('channel', 'line')
    collection = collection_at(tmp_path / 'source', ds, LAYOUTS['date'])
    index = VariableIndexer(path=tmp_path / 'pairs.parquet',
                            variables=('state', 'quality'))
    index.update(collection, distributed=False)

    assert dict(index.for_partition(data.D1).by_value()) == {
        ('A', 1): [slice(0, 3)],
        ('B', 2): [slice(0, 2)],
        ('A', 2): [slice(2, 3)],
    }


def test_key_of_ten_2d_variables(tmp_path):
    """A key made of ten 2D variables uses every component, including uint64
    values above the int64 range."""
    ds = xarray.Dataset({
        'time': ('line', numpy.array(['2020-01-01'] * 3,
                                     dtype='datetime64[D]'))
    })
    names = tuple(f"v{i}" for i in range(10))
    for i, name in enumerate(names[:-1]):
        ds[name] = (('line', 'channel'), numpy.full((3, 2), i, dtype='int16'))
    # The tenth component alone distinguishes the two keys.
    low = 2**63
    ds[names[-1]] = (('channel', 'line'),
                     numpy.array(
                         [[low, low + 1, low + 1], [low, low, low + 1]],
                         dtype='uint64'))
    collection = collection_at(tmp_path / 'source', ds, LAYOUTS['date'])
    index = VariableIndexer(path=tmp_path / 'ten.parquet', variables=names)
    index.update(collection, distributed=False)

    reopened = VariableIndexer.open(index.path)
    fragments = reopened.for_partition(data.D1)
    prefix = tuple(range(9))
    assert dict(fragments.by_value()) == {
        (*prefix, low): [slice(0, 2)],
        (*prefix, low + 1): [slice(1, 3)],
    }
    assert tuple(fragments.fields) == names
    assert fragments.fields[names[-1]].dtype == numpy.dtype('uint64')


@pytest.mark.parametrize('empty', [False, True], ids=['populated', 'empty'])
def test_2d_keys_require_same_extra_dimension(tmp_path, empty):
    """2D key variables with different additional dimensions are rejected,
    even in an empty collection."""
    ds = xarray.Dataset({
        'time': ('line', numpy.array(['2020-01-01'], dtype='datetime64[D]')),
        'state': (('line', 'channel'), [['A', 'B']]),
        'quality': (('line', 'level'), [[1, 2]]),
    })
    if empty:
        ds = ds.isel(line=slice(0, 0))
    collection = collection_at(tmp_path / 'source', ds, LAYOUTS['date'])
    index = VariableIndexer(path=tmp_path / 'pairs.parquet',
                            variables=('state', 'quality'))
    with pytest.raises(ValueError,
                       match='share the same additional dimension') as error:
        index.update(collection, distributed=False)
    for name in ('state', 'quality', 'channel', 'level'):
        assert name in str(error.value)


def test_parquet_grouped_partition_and_fragment_keys(tmp_path):
    """With grouped partitions, fragments retain their keys. The partition
    column supports direct PyArrow filtering, and indexer queries can be
    restricted to partitions."""
    source = data.dataset([
        (100, 1, 1, 3),
        (101, 1, 1, 4),
        (102, 1, 1, 4),
        (103, 1, 1, 5),
        (104, 1, 1, 6),
        (105, 1, 2, 3),
        (106, 1, 2, 4),
    ])
    layout = LAYOUTS['group']
    collection = collection_at(tmp_path / 'source', source, layout)
    file = tmp_path / 'grouped.parquet'
    index = VariableIndexer(path=file, variables=PAIR)
    index.update(collection, distributed=False)
    reopened = VariableIndexer.open(file)
    assert list(reopened.for_partition(data.G1)) == [
        ((1, 3), slice(0, 1)),
        ((1, 4), slice(1, 3)),
        ((1, 5), slice(3, 4)),
    ]
    assert reopened == index
    stored = pyarrow.dataset.dataset(file, format='parquet')

    # The filter selects partition (1, 3) among partitions sharing one
    # component of its key.
    cycle, number = layout.parse('cycle_number=1/pass_number=3')
    by_group = ((pyarrow.compute.field('partition', cycle[0]) == cycle[1])
                & (pyarrow.compute.field('partition', number[0]) == number[1]))
    local = stored.to_table(columns=[*PAIR, 'start', 'stop'], filter=by_group)
    assert local.to_pydict() == {
        'cycle_number': [1, 1, 1],
        'pass_number': [3, 4, 5],
        'start': [0, 1, 3],
        'stop': [1, 3, 4]
    }

    pass_four = pyarrow.compute.field('pass_number') == pyarrow.compute.scalar(
        4)
    for indexer in (index, reopened):
        selection = indexer.query(pass_four)
        assert list(selection) == [(layout.parse(data.G1), slice(1, 3)),
                                   (layout.parse(data.G2), slice(1, 2))]
        assert load_ids(collection, selection) == (101, 102, 106)

    selected = reopened.query(pass_four, selected_partitions=[data.G2])
    assert list(selected.partitions) == [data.G2]
    assert load_ids(collection, selected) == (106, )


def test_query_matches_complete_partition_keys(tmp_path):
    """A query restricted to partition paths matches complete partition keys
    and returns each partition once. An empty path list returns an empty
    selection."""
    collection = collection_at(tmp_path / 'source', data.orbits(),
                               LAYOUTS['pair'])
    index = VariableIndexer(path=tmp_path / 'pairs.parquet', variables=PAIR)
    index.update(collection, distributed=False)

    paths = ('cycle_number=1/pass_number=3', 'cycle_number=1/pass_number=4',
             'cycle_number=2/pass_number=5')
    selection = index.query(selected_partitions=(*paths, paths[0]))
    assert tuple(selection.partitions) == paths
    assert load_ids(collection, selection) == (100, 101, 102, 107)
    assert index.query(selected_partitions=[]).partitions == {}


def test_partial_update_rejects_reordered_fields(tmp_path, monkeypatch):
    """A change in field order fails compatibility checks and partial updates,
    leaving the index file unchanged."""
    source = data.dataset([(101, 1, 1, 4), (102, 2, 2, 5)])
    collection = collection_at(tmp_path / 'source', source, LAYOUTS['date'])
    index = VariableIndexer(path=tmp_path / 'orbits.parquet', variables=PAIR)
    index.update(collection, distributed=False)

    # Derived field types can change independently of the input variables.
    schema = index.field_types(collection)
    monkeypatch.setattr(index, 'field_types',
                        lambda collection: dict(reversed(schema.items())))
    with pytest.raises(ValueError, match='Field names or order do not match'):
        index.check_compatible(collection)
    with pytest.raises(ValueError,
                       match='Field names or order do not match') as error:
        index.update(collection,
                     selected_partitions=[data.D2],
                     distributed=False)
    assert str(error.value) == ('Field names or order do not match: '
                                f"index file has {PAIR!r}, "
                                f"expected {PAIR[::-1]!r} for this collection")

    reopened = VariableIndexer.open(index.path)
    assert reopened.variables == ('cycle_number', 'pass_number')
    assert list(reopened.for_partition(data.D1)) == [((1, 4), slice(0, 1))]


def test_partial_update_is_visible_after_reopening(tmp_path):
    """A partial update is visible to the indexer that performed it and to a
    newly opened indexer."""
    source = data.dataset([(101, 1, 1, 3), (102, 2, 1, 4)])
    source['code'] = ('line', numpy.array(['bad', '3'], dtype='U3'))
    collection = collection_at(tmp_path / 'source', source, LAYOUTS['date'])
    path = tmp_path / 'codes'
    index = VariableIndexer(path=path, variables=('code', ))
    index.update(collection, distributed=False)
    current = VariableIndexer.open(path)
    assert list(current.for_partition(data.D1)) == [(('bad', ), slice(0, 1))]

    def correct_code(ds):
        return {'code': numpy.full_like(ds['code'].values, '7')}

    collection.update(correct_code,
                      variables=['code'],
                      selected_partitions=[data.D1],
                      distributed=False)
    current.update(collection,
                   selected_partitions=[data.D1],
                   distributed=False)

    where = pyarrow.compute.field('code').cast('int64') == 7
    for indexer in (current, VariableIndexer.open(path)):
        assert list(indexer.for_partition(data.D1)) == [(('7', ), slice(0, 1))]
        assert list(indexer.for_partition(data.D2)) == [(('3', ), slice(0, 1))]
        assert load_ids(collection, indexer.query(where)) == (101, )


@pytest.mark.parametrize('layout', LAYOUTS)
@pytest.mark.parametrize('empty', [False, True], ids=['populated', 'empty'])
def test_query_pass4_lifecycle(tmp_path, layout, empty):
    """A pass-number query selects the same rows across the tested partitioning
    schemes, before and after reopening. On an empty collection, it returns an
    empty selection."""
    source = data.orbits()
    expected = data.PASS4[layout]
    if empty:
        source = source.isel(line=slice(0, 0))
        expected = data.EMPTY

    collection = collection_at(tmp_path / 'source', source, LAYOUTS[layout])
    index = VariableIndexer(path=tmp_path / 'orbits.parquet', variables=PAIR)
    index.update(collection, distributed=False)
    schema = pyarrow.parquet.read_schema(index.path)
    for name in PAIR:
        assert schema.field(name).type == pyarrow.from_numpy_dtype(
            source[name].dtype)

    def check_pass4(indexer):
        selection = indexer.query(pyarrow.compute.field('pass_number') == 4)
        records = [(path, span.start, span.stop, *key)
                   for path, fragments in selection.partitions.items()
                   for key, span in fragments]
        data.assert_selection(expected, records, selection.partitions.keys(),
                              load_ids(collection, selection))

    check_pass4(index)
    check_pass4(VariableIndexer.open(index.path))
