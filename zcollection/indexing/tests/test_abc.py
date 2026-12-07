# Copyright (c) 2023 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Test the base class for indexing."""
from __future__ import annotations

from typing import TYPE_CHECKING
import importlib
import itertools

import fsspec
import numpy
import pyarrow
import pytest

from ... import collection, convenience, dataset, indexing, partitioning, view
from ...indexers import VariableIndexer
from ...partitioning.tests import data
from ...tests.cluster import dask_client, dask_cluster  # noqa: F401
from ...tests.fs import local_fs  # noqa: F401

if TYPE_CHECKING:
    from collections.abc import Iterator
    import pathlib

    from ...type_hints import NDArray


def split_half_orbit(
    cycle_number: numpy.ndarray,
    pass_number: numpy.ndarray,
) -> Iterator[tuple[int, int]]:
    """Return the start and stop indices of each half-orbit.

    Args:
        cycle_number: Cycle numbers.
        pass_number: Pass numbers.

    Returns:
        Iterator of start and stop indices.
    """
    assert pass_number.shape == cycle_number.shape
    pass_idx = numpy.nonzero(numpy.roll(pass_number, 1) != pass_number)[0]
    cycle_idx = numpy.nonzero(numpy.roll(cycle_number, 1) != cycle_number)[0]

    half_orbit = numpy.unique(
        numpy.concatenate(
            (pass_idx, cycle_idx, numpy.array([pass_number.size],
                                              dtype='int64'))))
    del pass_idx, cycle_idx

    yield from itertools.pairwise(half_orbit)


# Match the signature required by zcollection.PartitionCallable.
def _half_orbit(
    zds: dataset.Dataset,
    *args,
    dtype: numpy.dtype | None = None,
    **kwargs,
) -> NDArray:
    """Return the start and stop indices of each half-orbit.

    Args:
        zds: Datasets stored in a partition to be indexed.

    Returns:
        Dictionary of start and stop indexes for each half-orbit.
    """
    pass_number_varname = kwargs.pop('pass_number', 'pass_number')
    cycle_number_varname = kwargs.pop('cycle_number', 'cycle_number')
    pass_number = zds.variables[pass_number_varname].values
    cycle_number = zds.variables[cycle_number_varname].values

    generator = ((
        i0,
        i1,
        cycle_number[i0],
        pass_number[i0],
    ) for i0, i1 in split_half_orbit(cycle_number, pass_number))

    return numpy.fromiter(generator, dtype)


class HalfOrbitIndexer(indexing.Indexer):
    """Index a SWOT collection by half-orbit."""
    #: Column name of the cycle number.
    CYCLE_NUMBER = 'cycle_number'

    #: Column name of the pass number.
    PASS_NUMBER = 'pass_number'

    def dtype(self, **kwargs) -> list[tuple[str, str]]:
        """Return the columns of the index.

        Returns:
            A list of (name, type) pairs.
        """
        return [
            *super().dtype(), (self.CYCLE_NUMBER, 'uint16'),
            (self.PASS_NUMBER, 'uint16')
        ]

    @classmethod
    def create(
        cls,
        path: pathlib.Path | str,
        zds: collection.Collection,
        *,
        filesystem: fsspec.AbstractFileSystem | None = None,
        **kwargs,
    ) -> HalfOrbitIndexer:
        """Create a new index.

        Args:
            path: The path to the index.
            zds: The collection to be indexed.
            filesystem: The file system to use.

        Returns:
            The created index.
        """
        return super()._create(  # type: ignore[return-value]
            path,
            zds,
            meta={'attribute': b'value'},
            filesystem=filesystem)

    def update(
        self,
        zds: collection.Collection,
        *,
        partition_size: int | None = None,
        npartitions: int | None = None,
        **kwargs,
    ) -> None:
        """Update the index.

        Args:
            zds: The collection to index.
            partition_size: The length of each bag partition.
            npartitions: The number of desired bag partitions.
            cycle_number: The name of the cycle number variable stored in the
                collection. Defaults to "cycle_number".
            pass_number: The name of the pass number variable stored in the
                collection. Defaults to "pass_number".
        """
        super()._update(zds,
                        _half_orbit,
                        partition_size,
                        npartitions,
                        dtype=self.dtype(),
                        **kwargs)


@pytest.mark.usefixtures('dask_client')
def test_both_indexers_select_the_same_rows(tmp_path):
    """The deprecated and new indexers select the same rows in collections and
    views after reopening their index files."""
    source = dataset.Dataset([
        dataset.Array('day', numpy.array([1, 1, 1, 2, 2]), ('line', )),
        dataset.Array('cycle_number', numpy.ones(5, dtype='uint16'),
                      ('line', )),
        dataset.Array('pass_number',
                      numpy.array([3, 4, 4, 4, 5], dtype='uint16'),
                      ('line', )),
        dataset.Array('source_id', numpy.array([10, 11, 12, 20, 21]),
                      ('line', )),
    ])
    root = str(tmp_path / 'source')
    zcol = convenience.create_collection('day', source,
                                         partitioning.Sequence(('day', )),
                                         root)
    zcol.insert(source, distributed=False)
    target = convenience.create_view(str(tmp_path / 'view'),
                                     view.ViewReference(root),
                                     filters='day == 2',
                                     distributed=False)

    legacy_path = tmp_path / 'legacy.parquet'
    HalfOrbitIndexer.create(legacy_path, zcol).update(zcol)
    path = tmp_path / 'passes.parquet'
    VariableIndexer(variables=('cycle_number', 'pass_number'),
                    path=path).update(zcol, distributed=False)
    legacy = HalfOrbitIndexer.open(legacy_path)
    current = VariableIndexer.open(path)
    legacy_selection = tuple(legacy.query({'pass_number': 4}))
    selection = current.query(pyarrow.compute.field('pass_number') == 4)
    for reader, expected in ((zcol, [11, 12, 20]), (target, [20])):
        for matches in (legacy_selection, selection):
            loaded = reader.load(selected_rows=matches,
                                 selected_variables='source_id',
                                 distributed=False)
            numpy.testing.assert_array_equal(loaded['source_id'].values,
                                             expected)


def test_indexer(
        dask_client,  # noqa: F811
        local_fs,  # noqa: F811
):
    """Test the base class of the indexer."""
    ds = dataset.Dataset.from_xarray(data.create_test_sequence(5, 20, 10))

    zcol = convenience.create_collection(
        axis='time',
        ds=ds,
        partition_handler=partitioning.Date(('time', ), 'M'),
        partition_base_dir=str(local_fs.collection),
        filesystem=local_fs.fs)
    zcol.insert(ds, merge_callable=collection.merging.merge_time_series)

    indexer = HalfOrbitIndexer.create(str(
        local_fs.collection.joinpath('index.parquet')),
                                      zcol,
                                      filesystem=local_fs.fs)

    # Index not yet created
    with pytest.raises(ValueError, match='The index is not initialized'):
        _ = indexer.table

    assert indexer.dtype() == [('start', 'int64'), ('stop', 'int64'),
                               ('cycle_number', 'uint16'),
                               ('pass_number', 'uint16')]
    indexer.update(zcol)
    assert isinstance(indexer.table, pyarrow.Table)

    selection = zcol.load(selected_rows=indexer.query({'cycle_number': 2}))
    assert selection is not None
    assert set(selection.variables['cycle_number'].values) == {2}

    with pytest.raises(ValueError, match='Invalid logical operator:'):
        indexer.query({'cycle_number': 3}, logical_op='X')

    with pytest.raises(ValueError, match='Invalid column names:'):
        indexer.query({'X': 3})

    # Updating the index should not change the indexer.
    indexer.update(zcol)
    other = zcol.load(selected_rows=indexer.query({'cycle_number': 2}))
    assert other is not None
    assert numpy.all(
        other['observation'].values == selection['observation'].values)

    selection = zcol.load(
        selected_rows=indexer.query({'cycle_number': [2, 4]}))
    assert selection is not None
    assert set(selection.variables['cycle_number'].values) == {2, 4}

    selection = zcol.load(selected_rows=indexer.query({
        'cycle_number': [2, 4],
        'pass_number': 1
    }))
    assert selection is not None
    assert set(selection.variables['cycle_number'].values) == {2, 4}
    assert set(selection.variables['pass_number'].values) == {1}

    selection = zcol.load(selected_rows=indexer.query({
        'cycle_number': [2, 4],
        'pass_number': [1, 5]
    }))
    assert selection is not None
    assert set(selection.variables['cycle_number'].values) == {2, 4}
    assert set(selection.variables['pass_number'].values) == {1, 5}

    indexer = HalfOrbitIndexer.open(str(
        local_fs.collection.joinpath('index.parquet')),
                                    filesystem=local_fs.fs)
    assert indexer.meta == {'attribute': b'value'}
    selection = zcol.load(selected_rows=indexer.query({
        'cycle_number': [2, 4],
        'pass_number': [1, 5]
    }))
    assert selection is not None
    assert set(selection.variables['cycle_number'].values) == {2, 4}
    assert set(selection.variables['pass_number'].values) == {1, 5}

    indices = tuple(
        indexer.query({'cycle_number': [2, 4]}, only_partition_keys=False))
    assert tuple(item[0] for item in indices[0][0]) == (
        'cycle_number',
        'pass_number',
        'year',
        'month',
    )

    indexer = HalfOrbitIndexer('', filesystem=fsspec.filesystem('memory'))
    assert indexer.query({'cycle_number': [2, 4]}) == ()


def test_a_partition_key_that_does_not_fit_its_type():
    """Reject a partition key that does not fit its declared data type."""
    indexer = HalfOrbitIndexer('', filesystem=fsspec.filesystem('memory'))
    indexer._set_schema(())
    name, column = indexer._partition_column('cycle_number', 2, 3)
    assert name == 'cycle_number'
    assert column.to_pylist() == [2, 2, 2]

    with pytest.raises(ValueError, match="of 'cycle_number' does not fit"):
        indexer._partition_column('cycle_number', 70000, 3)


def test_importing_the_module_warns_of_its_deprecation() -> None:
    """Importing ``zcollection.indexing`` emits a deprecation warning pointing
    to its replacement."""
    with pytest.warns(DeprecationWarning, match='zcollection.indexers'):
        importlib.reload(indexing)
