# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Index file storage, updates and persistent indexer settings."""

import dataclasses
import json
import os
import pathlib
import re
import shutil
import sys
from unittest import mock

import dask.distributed
import fsspec
import fsspec.asyn
import numpy
import pyarrow
import pyarrow.compute
import pyarrow.dataset
import pyarrow.parquet
import pytest
import xarray

from zcollection import (
    Dataset,
    PartitionErrors,
    create_collection,
    partitioning,
    storage,
)
from zcollection.indexers import Fragments, Indexer, VariableIndexer
from zcollection.tests.cluster import dask_client, dask_cluster  # noqa: F401

from .. import _parquet
from .._parquet import _METADATA


def test_open_requires_index_layout(tmp_path):
    """Opening an index file requires metadata describing its layout."""
    path = tmp_path / 'incomplete.parquet'
    state = {
        'class': 'VariableIndexer',
        'dimension': 'line',
        'config': {
            'variables': ['day']
        }
    }
    pyarrow.parquet.write_metadata(
        pyarrow.schema([], metadata={_METADATA: json.dumps(state)}), path)
    with pytest.raises(ValueError, match='Missing index layout'):
        VariableIndexer.open(path)


def test_open_rejects_float_key(tmp_path):
    """Opening an index file rejects a floating-point key declared in its
    metadata."""
    path = tmp_path / 'temperature.parquet'
    state = {
        'class': 'VariableIndexer',
        'dimension': 'line',
        'config': {
            'variables': ['temperature']
        },
        'index': {
            'prefix': '/source/',
            'schema': [('temperature', '<f4')],
            'partitioning': partitioning.Sequence(('day', )).get_config()
        }
    }
    schema = pyarrow.schema(
        [('temperature', pyarrow.float32()),
         ('partition', pyarrow.struct([('day', pyarrow.int64())])),
         ('start', pyarrow.int64()), ('stop', pyarrow.int64())],
        metadata={_METADATA: json.dumps(state)})
    pyarrow.parquet.write_metadata(schema, path)
    with pytest.raises(TypeError, match=r"'temperature'.*float32"):
        VariableIndexer.open(path)


@dataclasses.dataclass
class QualityIndexer(Indexer):
    min_quality: int = dataclasses.field(default=0, metadata={'persist': True})

    def extract(self, ds, *, dimension):
        quality = ds['quality'].values
        rows = numpy.flatnonzero(quality >= self.min_quality)
        return Fragments(
            rows, rows + 1,
            {name: ds[name].values[rows]
             for name in self.variables})


@pytest.mark.parametrize('extract_non_native', [False, True],
                         ids=['collection', 'non-native-extractor'])
def test_key_byte_order_survives_partial_update_and_reopen(
        tmp_path, extract_non_native):
    """Reopening and partially updating an index file preserves non-native NumPy
    byte order in its key fields."""
    declared = numpy.dtype('int32').newbyteorder('S')

    class NonNativeIndexer(VariableIndexer):

        def extract(self, ds, *, dimension):
            fragments = super().extract(ds, dimension=dimension)
            return Fragments(
                fragments.starts, fragments.stops,
                {'quality': fragments.fields['quality'].astype(declared)})

    source = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', [1, 1, 2]),
        'quality': ('line', numpy.array([1, 256, -7], dtype=declared)),
    }),
                                 delayed=False)
    collection = create_collection('day', source,
                                   partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(source, distributed=False)
    assert collection.metadata.variables['quality'].dtype == declared
    cls = NonNativeIndexer if extract_non_native else VariableIndexer
    index = cls(path=tmp_path / 'quality.parquet', variables=('quality', ))
    index.update(collection, distributed=False)
    index = cls.open(index.path)
    index.update(collection, selected_partitions=['day=2'], distributed=False)

    reopened = cls.open(index.path)
    matches = reopened.query(
        pyarrow.compute.field('quality') == 256).partitions
    assert list(matches) == ['day=1']
    assert list(matches['day=1']) == [((256, ), slice(1, 2))]
    for path, expected in [('day=1', [1, 256]), ('day=2', [-7])]:
        numpy.testing.assert_array_equal(
            reopened.for_partition(path).fields['quality'],
            numpy.array(expected, dtype=declared),
            strict=True)


def test_timestamp_unit_survives_reopen_and_update(tmp_path):
    """Timestamp fields retain their seconds unit after reopening and partial
    updates."""
    times = numpy.array(['2020-01-01T08:00:01', '2020-01-02T08:00:02'],
                        dtype='datetime64[s]')
    source = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', [1, 2]),
        'time': ('line', times),
    }),
                                 delayed=False)
    collection = create_collection('day', source,
                                   partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(source, distributed=False)
    index = VariableIndexer(path=tmp_path / 'times.parquet',
                            variables=('time', ))
    index.update(collection, distributed=False)
    index = VariableIndexer.open(index.path)

    def advance_one_second(ds):
        return {'time': ds['time'].values + numpy.timedelta64(1, 's')}

    collection.update(advance_one_second,
                      variables=['time'],
                      selected_partitions=['day=2'],
                      distributed=False)
    index.update(collection, selected_partitions=['day=2'], distributed=False)

    reopened = VariableIndexer.open(index.path)
    for day, expected in [(1, times[0]),
                          (2, numpy.datetime64('2020-01-02T08:00:03', 's'))]:
        values = reopened.for_partition(f"day={day}").fields['time']
        numpy.testing.assert_array_equal(values,
                                         numpy.array([expected]),
                                         strict=True)
        assert list(
            reopened.query(pyarrow.compute.field('time') == expected)) == [
                ((('day', day), ), slice(0, 1))
            ]
    assert not reopened.query(
        pyarrow.compute.field('time') == times[1]).partitions


def test_empty_extraction_matches_empty_selection(tmp_path):
    """Building an index with no extracted fragments or with an empty partition
    selection produces equivalent index files."""
    source = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', [1]),
        'quality': ('line', [0])
    }),
                                 delayed=False)
    collection = create_collection('day', source,
                                   partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(source, distributed=False)
    full = QualityIndexer(path=tmp_path / 'full.parquet',
                          variables=('quality', ),
                          min_quality=1)
    empty = QualityIndexer(path=tmp_path / 'empty.parquet',
                           variables=('quality', ),
                           min_quality=1)
    full.update(collection, distributed=False)
    empty.update(collection, selected_partitions=[], distributed=False)

    assert QualityIndexer.open(full.path) == QualityIndexer.open(empty.path)
    assert pyarrow.parquet.read_metadata(
        full.path).metadata == pyarrow.parquet.read_metadata(
            empty.path).metadata


def test_empty_selection_keeps_existing_index_file(tmp_path):
    """An update with an empty selection leaves an existing index file
    untouched."""
    source = Dataset.from_xarray(xarray.Dataset({'day': ('line', [1])}),
                                 delayed=False)
    collection = create_collection('day', source,
                                   partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(source, distributed=False)
    path = tmp_path / 'days.parquet'
    index = VariableIndexer(path=path, variables=('day', ))
    index.update(collection, distributed=False)

    # An old modification time makes even an immediate rewrite observable.
    os.utime(path, (1_000_000_000, 1_000_000_000))
    modified = path.stat().st_mtime_ns
    index.update(collection, selected_partitions=[], distributed=False)

    assert path.stat().st_mtime_ns == modified
    assert list(VariableIndexer.open(path).for_partition('day=1')) == [
        ((1, ), slice(0, 1))
    ]


def test_partial_update_replaces_selected_partitions(tmp_path):
    """A partial update replaces or removes fragments for selected partitions
    and preserves fragments for unselected partitions, even across row
    groups."""
    ds = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', [1, 1, 2, 3, 3]),
        'quality': ('line', numpy.array([4, 3, 2, 1, 1], dtype='uint16')),
        'station': ('line', numpy.array([10, 20, 30, 40, 50], dtype='int32')),
    }),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    index = QualityIndexer(path=tmp_path / 'quality.parquet',
                           variables=('quality', 'station'),
                           min_quality=1)
    index.update(collection,
                 selected_partitions=['day=1', 'day=3'],
                 distributed=False)
    initial = index.for_partition('day=1')
    # Days 1 and 3 each span two row groups. The update clears day 1 and
    # keeps day 3.
    split_path = tmp_path / 'split.parquet'
    pyarrow.parquet.write_table(pyarrow.parquet.read_table(index.path),
                                split_path,
                                row_group_size=1)
    index = QualityIndexer.open(split_path)
    assert index.variables == ('quality', 'station')
    assert index.min_quality == 1

    def clear_quality(ds):
        return {'quality': numpy.zeros_like(ds['quality'].values)}

    collection.update(clear_quality,
                      variables=['quality'],
                      selected_partitions=['day=1'],
                      distributed=False)
    index.update(collection,
                 selected_partitions=['day=1', 'day=2'],
                 distributed=False)
    reopened = QualityIndexer.open(index.path)
    assert reopened == index
    assert list(initial) == [((4, 10), slice(0, 1)), ((3, 20), slice(1, 2))]
    assert list(reopened.for_partition('day=1')) == []
    assert list(reopened.for_partition('day=2')) == [((2, 30), slice(0, 1))]
    assert list(reopened.for_partition('day=3')) == [((1, 40), slice(0, 1)),
                                                     ((1, 50), slice(1, 2))]
    assert list(reopened.query(
        pyarrow.compute.scalar(True)).partitions) == ['day=2', 'day=3']
    assert not reopened.query(pyarrow.compute.field('quality') == 4).partitions
    assert list(reopened.for_partition('day=9')) == []
    for path in ('day=1', 'day=2', 'day=3', 'day=9'):
        fields = reopened.for_partition(path).fields
        assert tuple(fields) == ('quality', 'station')
        assert fields['quality'].dtype == numpy.dtype('uint16')
        assert fields['station'].dtype == numpy.dtype('int32')


@pytest.mark.parametrize('backend', ['file', 'memory', 'dir', 's3'])
def test_index_storage_is_independent_of_collection(tmp_path, backend,
                                                    request):
    """The index file can be stored independently of the collection, on a local
    file system, in memory, through DirFileSystem or on S3."""
    relative = 'indexes/quality.parquet'
    if backend == 's3':
        if not request.config.getoption('s3', default=False):
            pytest.skip('Run with the project fixtures and --s3 to use MinIO')
        store = request.getfixturevalue('s3_fs')
        fs = store.fs
        bucket = store.collection.parent.as_posix()
        path = f"s3://{bucket}/{relative}"
    elif backend == 'dir':
        fs = fsspec.filesystem('dir',
                               path=str(tmp_path),
                               fs=fsspec.filesystem('file'))
        path = relative
    else:
        fs = fsspec.filesystem(backend)
        path = tmp_path / relative
        if backend == 'memory':
            path = f"memory://{path.as_posix()}"

    ds = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', [1, 1, 2]),
        'quality': ('line', [5, 6, 7]),
    }),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    index = QualityIndexer(path=path,
                           variables=('quality', ),
                           min_quality=5,
                           filesystem=fs)
    assert isinstance(index.path, str)
    index.update(collection, distributed=False)
    reopened = QualityIndexer.open(
        path, filesystem=backend if backend == 'memory' else fs)
    assert reopened.path == index.path
    assert list(reopened.for_partition('day=2')) == [((7, ), slice(0, 1))]

    def revise_quality(ds):
        return {'quality': ds['quality'].values + 2}

    collection.update(revise_quality,
                      variables=['quality'],
                      selected_partitions=['day=2'],
                      distributed=False)
    if backend == 's3':
        # Use a separate S3 client to test refresh with a stale listing cache.
        reader_fs = fsspec.filesystem('s3',
                                      **fs.storage_options,
                                      skip_instance_cache=True)

        def close_observer_session():
            if reader_fs._s3creator is not None:
                fsspec.asyn.sync(reader_fs.loop,
                                 reader_fs._s3creator.__aexit__,
                                 None,
                                 None,
                                 None,
                                 timeout=10)

        request.addfinalizer(close_observer_session)
        observer = QualityIndexer.open(path, filesystem=reader_fs)
        reader_fs.ls(f"{bucket}/indexes")
    reopened.update(collection,
                    selected_partitions=['day=2'],
                    distributed=False)
    latest = QualityIndexer.open(path, filesystem=fs)
    assert list(latest.for_partition('day=1')) == [((5, ), slice(0, 1)),
                                                   ((6, ), slice(1, 2))]
    assert not latest.query(pyarrow.compute.field('quality') == 7).partitions
    assert list(
        latest.query(
            pyarrow.compute.field('quality') == 9).partitions['day=2']) == [
                ((9, ), slice(0, 1))
            ]
    assert latest.min_quality == 5
    if backend == 's3':
        assert list(observer.for_partition('day=2')) == [((9, ), slice(0, 1))]
        fs.invalidate_cache()
        assert fs.find(bucket) == [f"{bucket}/{relative}"]
    if backend == 'memory':
        assert not (tmp_path / relative).exists()
        fs.rm(tmp_path.as_posix(), recursive=True)


def test_successive_updates_from_two_open_instances(tmp_path):
    """Successive updates from two indexers using the same index file preserve
    all indexed partitions."""
    ds = Dataset.from_xarray(xarray.Dataset({'day': ('line', [1, 2, 3])}),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    first = VariableIndexer(path=tmp_path / 'days.parquet',
                            variables=('day', ))
    first.update(collection, selected_partitions=['day=1'], distributed=False)
    second = VariableIndexer.open(first.path)
    archive = VariableIndexer.open(
        shutil.copyfile(first.path, tmp_path / 'day-one.parquet'))

    first.update(collection, selected_partitions=['day=2'], distributed=False)
    assert archive != second
    assert first == second
    second.update(collection, selected_partitions=['day=3'], distributed=False)

    for reader in (second, VariableIndexer.open(first.path)):
        for day in (1, 2, 3):
            assert list(reader.for_partition(f"day={day}")) == [((day, ),
                                                                 slice(0, 1))]


@pytest.mark.parametrize('method', ['for_partition', 'query'])
def test_next_read_sees_another_instances_publication(tmp_path, method):
    """A reader reuses the unchanged index file and reopens it after another
    instance replaces it, returning the new fragments."""
    ds = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', [1, 1]),
        'value': ('line', [7, 9]),
    }),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    writer = VariableIndexer(path=tmp_path / 'values.parquet',
                             variables=('value', ))
    writer.update(collection, distributed=False)
    reader = VariableIndexer.open(writer.path)

    def read():
        if method == 'for_partition':
            return reader.for_partition('day=1')
        return reader.query(
            pyarrow.compute.field('value') == 7).partitions['day=1']

    # Windows opens the local file for each scan so idle readers allow updates.
    opens_per_scan = 1 if sys.platform == 'win32' else 0
    with mock.patch.object(_parquet,
                           '_parquet_fragment',
                           wraps=_parquet._parquet_fragment) as open_file:
        original = read()
        assert open_file.call_count == opens_per_scan

    def swap_values(ds):
        return {'value': ds['value'].values[::-1].copy()}

    collection.update(swap_values, variables=['value'], distributed=False)
    writer.update(collection, distributed=False)
    with mock.patch.object(_parquet,
                           '_parquet_fragment',
                           wraps=_parquet._parquet_fragment) as open_file:
        current = read()
        assert open_file.call_count == opens_per_scan + 1
    if method == 'for_partition':
        assert list(original) == [((7, ), slice(0, 1)), ((9, ), slice(1, 2))]
        assert list(current) == [((9, ), slice(0, 1)), ((7, ), slice(1, 2))]
    else:
        assert list(original) == [((7, ), slice(0, 1))]
        assert list(current) == [((7, ), slice(1, 2))]


def test_query_reads_one_version_during_its_scan(tmp_path, monkeypatch):
    """A query on a local index file reads a single version even if another
    instance replaces the file during the scan."""
    ds = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', [1, 2]),
        'value': ('line', [7, 7]),
    }),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    writer = VariableIndexer(path=tmp_path / 'values.parquet',
                             variables=('value', ))
    write_dataset = pyarrow.dataset.write_dataset

    def write_one_row_per_group(*args, **kwargs):
        kwargs.update(min_rows_per_group=1, max_rows_per_group=1)
        return write_dataset(*args, **kwargs)

    # Put each day in a separate batch so the file can be replaced between
    # reads.
    monkeypatch.setattr(pyarrow.dataset, 'write_dataset',
                        write_one_row_per_group)
    writer.update(collection, distributed=False)
    assert pyarrow.parquet.read_metadata(writer.path).num_row_groups == 2
    reader = VariableIndexer.open(writer.path)

    def revise_values(ds):
        return {'value': ds['value'].values + 2}

    collection.update(revise_values, variables=['value'], distributed=False)
    scan_reader = reader._current_reader()
    pieces = scan_reader._iter_partition_pieces
    replacement_blocked = False

    def publish_between_partitions(*args, **kwargs):
        nonlocal replacement_blocked
        stream = pieces(*args, **kwargs)
        yield next(stream)
        try:
            writer.update(collection, distributed=False)
        except PermissionError as exc:
            # Windows may refuse to replace the file during an active scan.
            if (sys.platform != 'win32' or exc.winerror not in (5, 32)
                    or exc.filename2 is None or pathlib.Path(
                        exc.filename2) != pathlib.Path(writer.path)):
                raise
            replacement_blocked = True
        yield from stream

    monkeypatch.setattr(scan_reader, '_iter_partition_pieces',
                        publish_between_partitions)
    result = reader.query(pyarrow.compute.scalar(True))
    assert {
        path: list(group)
        for path, group in result.partitions.items()
    } == {
        'day=1': [((7, ), slice(0, 1))],
        'day=2': [((7, ), slice(0, 1))],
    }
    if replacement_blocked:
        assert list(writer.for_partition('day=2')) == [((7, ), slice(0, 1))]
        writer.update(collection, distributed=False)
    assert list(writer.for_partition('day=2')) == [((9, ), slice(0, 1))]


@pytest.mark.usefixtures('dask_client')
def test_update_and_failure_with_and_without_dask(tmp_path):
    """Partial updates produce the same fragments with and without Dask. In both
    modes, a failed partition leaves the index file unchanged."""

    class CheckedQualityIndexer(QualityIndexer):

        def extract(self, ds, *, dimension):
            if numpy.any(ds['quality'].values < 0):
                raise ValueError('negative quality')
            return super().extract(ds, dimension=dimension)

    class WorkerQualityIndexer(CheckedQualityIndexer):

        def extract(self, ds, *, dimension):
            dask.distributed.get_worker()
            return super().extract(ds, dimension=dimension)

    ds = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', [1, 2, 3]),
        'quality': ('line', [6, 3, 7]),
    }),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    selected = ['day=1', 'day=2']
    local = CheckedQualityIndexer(path=tmp_path / 'local.parquet',
                                  variables=('quality', ),
                                  min_quality=2)
    remote = WorkerQualityIndexer(path=tmp_path / 'remote.parquet',
                                  variables=('quality', ),
                                  min_quality=2)

    def lower_quality(ds):
        return {'quality': ds['quality'].values - 2}

    local.update(collection, distributed=False)
    remote.update(collection, distributed=True)
    remote = WorkerQualityIndexer.open(remote.path)
    collection.update(lower_quality, variables=['quality'], distributed=False)
    local.update(collection, selected_partitions=selected, distributed=False)
    remote.update(collection, selected_partitions=selected, distributed=True)

    reopened = WorkerQualityIndexer.open(remote.path)
    for path, expected in [('day=1', [((4, ), slice(0, 1))]), ('day=2', []),
                           ('day=3', [((7, ), slice(0, 1))])]:
        assert reopened.for_partition(path) == local.for_partition(path)
        assert list(reopened.for_partition(path)) == expected

    collection.update(lower_quality, variables=['quality'], distributed=False)
    for index, distributed, paths in ((local, False, [*selected, 'day=3']),
                                      (remote, True, selected)):
        published = index.filesystem.cat_file(index.path)
        with pytest.raises(PartitionErrors) as error:
            index.update(collection,
                         selected_partitions=paths,
                         distributed=distributed)
        assert error.value.completed == ('day=1', )
        assert tuple(error.value.failed) == ('day=2', )
        assert 'ValueError: negative quality' in error.value.failed['day=2']
        assert error.value.not_attempted == (() if distributed else
                                             ('day=3', ))
        assert index.filesystem.cat_file(index.path) == published
        assert list(index.for_partition('day=1')) == [((4, ), slice(0, 1))]


@pytest.mark.parametrize(
    ('dtype', 'dimension', 'partition_variable', 'message'), [
        ('int64', 'line', 'day', "NumPy dtype mismatch for field 'value': "
         'index file has int32, expected int64 for this collection'),
        ('int32', 'sample', 'day',
         "Row dimension mismatch: index file has 'line', "
         "expected 'sample' for this collection"),
        ('int32', 'line', 'value', 'Partitioning mismatch'),
    ])
def test_update_rejects_incompatible_collection(tmp_path, monkeypatch, dtype,
                                                dimension, partition_variable,
                                                message):
    """An update rejects incompatible key types, row dimension or partitioning
    before reading any partition."""

    def make_collection(name, dtype, dimension, partition_variable):
        source = Dataset.from_xarray(xarray.Dataset({
            'day': (dimension, [1]),
            'value': (dimension, numpy.array([7], dtype=dtype)),
        }),
                                     delayed=False)
        layout = partitioning.Sequence((partition_variable, ))
        collection = create_collection('day', source, layout,
                                       str(tmp_path / name))
        collection.insert(source, distributed=False)
        return collection

    original = make_collection('original', 'int32', 'line', 'day')
    changed = make_collection('changed', dtype, dimension, partition_variable)
    index = VariableIndexer(path=tmp_path / 'values.parquet',
                            variables=('value', ))
    index.update(original, distributed=False)

    def unexpected_load(*args, **kwargs):
        pytest.fail('Collection data was read during compatibility validation')

    monkeypatch.setattr(storage, 'read_partition', unexpected_load)
    with pytest.raises(ValueError, match=re.escape(message)) as error:
        index.update(changed, distributed=False)
    if partition_variable != 'day':
        message += (
            f": index file has {original.partitioning.get_config()!r}, "
            f"expected {changed.partitioning.get_config()!r} "
            'for this collection')
    assert str(error.value) == message


def test_update_publishes_single_arrow_file(tmp_path, monkeypatch):
    """An update publishes the single file reported by Arrow, regardless of its
    name, and rejects multiple output files without replacing the index file."""
    ds = Dataset.from_xarray(xarray.Dataset({'day': ('line', [1, 2])}),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    write_dataset = pyarrow.dataset.write_dataset
    options = {'basename_template': 'custom-{i}.parquet'}
    file_counts = []

    def write_with_options(data, base_dir, **kwargs):
        write_dataset(data, base_dir, **(kwargs | options))
        file_counts.append(len(list(pathlib.Path(base_dir).glob('*.parquet'))))

    monkeypatch.setattr(pyarrow.dataset, 'write_dataset', write_with_options)
    index = VariableIndexer(path=tmp_path / 'days.parquet',
                            variables=('day', ))
    index.update(collection, distributed=False)
    reopened = VariableIndexer.open(index.path)
    assert list(reopened.for_partition('day=2')) == [((2, ), slice(0, 1))]

    published = index.filesystem.cat_file(index.path)
    options.update(max_rows_per_file=1,
                   min_rows_per_group=1,
                   max_rows_per_group=1)
    with pytest.raises(ValueError, match='Expected one Parquet file'):
        index.update(collection, distributed=False)
    assert file_counts == [1, 2]
    assert index.filesystem.cat_file(index.path) == published


def test_update_propagates_read_error_after_replacing_file(
        tmp_path, monkeypatch):
    """If reopening the index file fails after replacement, the error propagates
    and the new file remains in place."""
    ds = Dataset.from_xarray(xarray.Dataset({'day': ('line', [1, 2])}),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    index = VariableIndexer(path=tmp_path / 'days.parquet',
                            variables=('day', ))
    index.update(collection, selected_partitions=['day=1'], distributed=False)

    def deny_read(fs, path):
        raise PermissionError(path)

    with monkeypatch.context() as patch:
        patch.setattr(_parquet, '_parquet_fragment', deny_read)
        with pytest.raises(PermissionError) as error:
            # A full update only reads the index file after replacing it.
            index.update(collection, distributed=False)

    assert error.value.args == (index.path, )
    reopened = VariableIndexer.open(index.path)
    assert list(reopened.for_partition('day=2')) == [((2, ), slice(0, 1))]


def test_write_failure_preserves_published_fragments(tmp_path, monkeypatch):
    """A write failure before the index file is replaced preserves the latest
    published version."""
    ds = Dataset.from_xarray(xarray.Dataset({'day': ('line', [1, 2, 3])}),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    index = VariableIndexer(path=tmp_path / 'days.parquet',
                            variables=('day', ))
    index.update(collection, selected_partitions=['day=1'], distributed=False)
    newer = VariableIndexer.open(index.path)
    newer.update(collection, selected_partitions=['day=2'], distributed=False)
    write_dataset = pyarrow.dataset.write_dataset

    def fail_during_publication(*args, **kwargs):
        write_dataset(*args, **kwargs)
        raise OSError('simulated write failure')

    monkeypatch.setattr(pyarrow.dataset, 'write_dataset',
                        fail_during_publication)
    with pytest.raises(OSError, match='simulated write failure'):
        index.update(collection,
                     selected_partitions=['day=3'],
                     distributed=False)

    published = VariableIndexer.open(index.path)
    for handle in (index, published):
        assert list(handle.for_partition('day=1')) == [((1, ), slice(0, 1))]
        assert list(handle.for_partition('day=3')) == []
    assert list(published.for_partition('day=2')) == [((2, ), slice(0, 1))]


def test_constructor_requires_persist_metadata(tmp_path):
    """An additional constructor parameter must be marked for persistence."""

    @dataclasses.dataclass
    class FlaggedIndexer(QualityIndexer):
        flag: int = 1

    with pytest.raises(TypeError, match=r"'flag'.*persist"):
        FlaggedIndexer(path=tmp_path / 'index.parquet',
                       variables=('day', ),
                       flag=2)


@pytest.mark.parametrize(('stations', 'message'), [
    ({
        12: 'Brest'
    }, r"'stations'.*string"),
    ([{
        'names': ({
            12: 'Brest',
            '12': 'Nice'
        }, )
    }], r"'stations'.*string"),
    ({
        'Brest': numpy.int64(12)
    }, r"'stations'.*int64"),
])
def test_constructor_rejects_invalid_json_setting(tmp_path, stations, message):
    """Persistent settings with non-string dictionary keys or values that cannot
    be JSON-encoded are rejected."""

    @dataclasses.dataclass
    class StationIndexer(VariableIndexer):
        stations: dict | list = dataclasses.field(metadata={'persist': True})

    with pytest.raises(TypeError, match=message):
        StationIndexer(path=tmp_path / 'stations.parquet',
                       variables=('day', ),
                       stations=stations)


def test_first_update_rejects_file_as_parent(tmp_path, monkeypatch):
    """The first update rejects a file as the parent of the index file before
    reading any partition."""
    ds = Dataset.from_xarray(xarray.Dataset({'day': ('line', [1])}),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    parent = tmp_path / 'destination'
    index = VariableIndexer(path=parent / 'days.parquet', variables=('day', ))
    parent.touch()

    def unexpected_read(*args, **kwargs):
        pytest.fail(
            'A partition was read before checking the destination directory')

    monkeypatch.setattr(storage, 'read_partition', unexpected_read)
    with pytest.raises(FileExistsError) as caught:
        index.update(collection, distributed=False)
    assert pathlib.Path(caught.value.filename) == parent


def test_new_indexer_rejects_existing_file(tmp_path, monkeypatch):
    """A new indexer targeting an existing file fails before reading any
    partition and directs the caller to ``open()``."""
    ds = Dataset.from_xarray(xarray.Dataset({'day': ('line', [1, 2, 3])}),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    path = tmp_path / 'days.parquet'
    first = VariableIndexer(path=path, variables=('day', ))
    second = VariableIndexer(path=path, variables=('day', ))
    first.update(collection,
                 selected_partitions=['day=1', 'day=2'],
                 distributed=False)

    def unexpected_read(*args, **kwargs):
        pytest.fail('A partition was read before checking the index path')

    monkeypatch.setattr(storage, 'read_partition', unexpected_read)
    with pytest.raises(FileExistsError, match=r'VariableIndexer\.open'):
        second.update(collection,
                      selected_partitions=['day=3'],
                      distributed=False)

    reopened = VariableIndexer.open(path)
    for day in (1, 2):
        assert list(reopened.for_partition(f"day={day}")) == [((day, ),
                                                               slice(0, 1))]
    assert list(reopened.for_partition('day=3')) == []


def test_full_update_drops_deleted_partitions(tmp_path):
    """A full update removes fragments of deleted partitions. A partial update
    of other partitions leaves them in the index file."""
    ds = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', [1, 2, 3]),
        'quality': ('line', [11, 22, 0]),
    }),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    index = QualityIndexer(path=tmp_path / 'quality.parquet',
                           variables=('quality', ),
                           min_quality=1)
    index.update(collection, distributed=False)

    collection.drop_partitions(selected_partitions=['day=2'],
                               distributed=False)
    index.update(collection, selected_partitions=['day=1'], distributed=False)
    assert list(index.for_partition('day=2')) == [((22, ), slice(0, 1))]

    index.update(collection, distributed=False)
    reopened = QualityIndexer.open(index.path)
    assert list(reopened.for_partition('day=2')) == []
    assert list(reopened.for_partition('day=3')) == []
    assert list(reopened.query(
        pyarrow.compute.scalar(True)).partitions) == ['day=1']

    collection.drop_partitions(distributed=False)
    reopened.update(collection, distributed=False)
    empty = QualityIndexer.open(index.path)
    assert not empty.query(pyarrow.compute.scalar(True)).partitions
    for day in (1, 2, 3):
        assert list(empty.for_partition(f"day={day}")) == []


def test_partial_update_drops_selected_deleted_partitions(tmp_path):
    """A partial update removes the fragments of deleted partitions only when
    they are selected."""
    ds = Dataset.from_xarray(xarray.Dataset({
        'day': ('line', [1, 2, 3]),
        'quality': ('line', [11, 22, 33]),
    }),
                             delayed=False)
    collection = create_collection('day', ds, partitioning.Sequence(('day', )),
                                   str(tmp_path / 'source'))
    collection.insert(ds, distributed=False)
    index = VariableIndexer(path=tmp_path / 'quality.parquet',
                            variables=('quality', ))
    index.update(collection, distributed=False)

    collection.drop_partitions(selected_partitions=['day=2', 'day=3'],
                               distributed=False)
    index.update(collection,
                 selected_partitions=iter(['day=2']),
                 distributed=False)
    reopened = VariableIndexer.open(index.path)
    assert list(reopened.for_partition('day=2')) == []
    assert list(reopened.query(
        pyarrow.compute.scalar(True)).partitions) == ['day=1', 'day=3']

    def revise_quality(ds):
        return {'quality': ds['quality'].values + 1}

    collection.update(revise_quality, variables=['quality'], distributed=False)
    reopened.update(collection,
                    selected_partitions=['day=1', 'day=3'],
                    distributed=False)
    latest = VariableIndexer.open(index.path)
    assert list(latest.query(
        pyarrow.compute.scalar(True)).partitions) == ['day=1']
    assert list(latest.for_partition('day=1')) == [((12, ), slice(0, 1))]


@pytest.mark.parametrize(('producer', 'diagnostic'), [
    ('parquet', 'Missing indexer metadata'),
    ('indexer', 'was created by VariableIndexer, not QualityIndexer'),
])
def test_open_rejects_unrelated_parquet(tmp_path, producer, diagnostic):
    """Opening a Parquet file requires indexer metadata written by the class
    used to open it."""
    path = tmp_path / 'quality.parquet'
    if producer == 'parquet':
        pyarrow.parquet.write_table(pyarrow.table({'quality': [7]}), path)
    else:
        ds = Dataset.from_xarray(xarray.Dataset({
            'day': ('line', [1]),
            'quality': ('line', [7])
        }),
                                 delayed=False)
        collection = create_collection('day', ds,
                                       partitioning.Sequence(('day', )),
                                       str(tmp_path / 'source'))
        collection.insert(ds, distributed=False)
        VariableIndexer(path=path,
                        variables=('quality', )).update(collection,
                                                        distributed=False)

    with pytest.raises(ValueError, match=diagnostic):
        QualityIndexer.open(path)
