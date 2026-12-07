# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Partition lookups, queries and selection equality."""

import numpy
import pyarrow.compute
import pytest

import zcollection
from zcollection.indexers import Fragments, IndexSelection, VariableIndexer


def test_lookup_and_query_before_first_update(tmp_path):
    """Before the first update, an indexer has no fields and reports the same
    error for partition lookups and queries, referring to ``update()``."""
    index = VariableIndexer(path=tmp_path / 'stations.parquet',
                            variables=('station', ))
    assert index.fields == {}
    assert index._ipython_key_completions_() == []
    with pytest.raises(ValueError, match=r'update\(\)') as lookup_error:
        index.for_partition('day=1')
    with pytest.raises(ValueError, match=r'update\(\)') as query_error:
        index.query(pyarrow.compute.field('station') == 'A')
    assert str(query_error.value) == str(lookup_error.value)


def test_daily_partition_lookup_matches_path_components(tmp_path):
    """Daily partition lookups match the requested path and preserve field
    dtypes even for empty results. Absolute or malformed paths are rejected."""
    source = zcollection.Dataset([
        zcollection.Array('time',
                          numpy.array(['2020-02-28'], dtype='datetime64[s]'),
                          ('row', )),
        zcollection.Array('id', numpy.array([42], dtype='uint16'), ('row', )),
    ])
    layout = zcollection.partitioning.Date(('time', ), 'D')
    collection = zcollection.create_collection('time', source, layout,
                                               str(tmp_path / 'source'))
    collection.insert(source, distributed=False)
    index = VariableIndexer(path=tmp_path / 'ids.parquet', variables=('id', ))
    index.update(collection, distributed=False)

    assert list(index.for_partition('year=2020/month=02/day=28')) == [
        ((42, ), slice(0, 1))
    ]
    for day in (29, 31):
        fragments = index.for_partition(f"year=2020/month=02/day={day}")
        assert list(fragments) == []
        assert fragments.fields['id'].dtype == numpy.dtype('uint16')
    absolute = next(collection.partitions())
    with pytest.raises(ValueError, match='relative partition path'):
        index.for_partition(absolute)
    with pytest.raises(ValueError, match='relative partition path'):
        index.query(selected_partitions=[absolute])
    with pytest.raises(ValueError, match='relative partition path'):
        index.update(collection,
                     selected_partitions=[absolute],
                     distributed=False)
    with pytest.raises(ValueError, match='xx'):
        index.for_partition('year=2020/month=02/day=xx')


def test_single_partition_path_equals_one_item_list(tmp_path):
    """A single partition path is equivalent to a list containing that path."""
    source = zcollection.Dataset([
        zcollection.Array('day', numpy.array([1, 2]), ('row', )),
    ])
    collection = zcollection.create_collection(
        'day', source, zcollection.partitioning.Sequence(('day', )),
        str(tmp_path / 'source'))
    collection.insert(source, distributed=False)
    path = 'day=2'
    assert tuple(collection.partitions(selected_partitions=path,
                                       relative=True)) == (path, )

    index = VariableIndexer(path=tmp_path / 'days.parquet',
                            variables=('day', ))
    index.update(collection, selected_partitions=path, distributed=False)
    assert tuple(index.query().partitions) == (path, )
    index.update(collection, distributed=False)
    assert index.query(selected_partitions=path) == index.query(
        selected_partitions=[path])


def test_selection_equality_includes_keys_and_partitioning():
    """Selections reading the same rows differ when their keys or partitioning
    differ."""
    layout = zcollection.partitioning.Sequence(('day', ))

    def selection(cell, partitioning):
        fragments = Fragments(numpy.array([0]), numpy.array([1]),
                              {'cell': numpy.array([cell])})
        return IndexSelection({'day=1': fragments}, partitioning=partitioning)

    cell_e = selection(b'e', layout)
    cell_s = selection(b's', layout)
    assert list(cell_e) == list(cell_s)
    assert cell_e != cell_s

    day_uint32 = zcollection.partitioning.Sequence(('day', ),
                                                   dtype=('uint32', ))
    assert cell_e != selection(b'e', day_uint32)
