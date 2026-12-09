# Copyright (c) 2023 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""
Migration of a collection
=========================

A collection written by an earlier release is migrated by copying it into a
new one, partition by partition. These tests pin what the copy holds —
values, masks, chunking, immutable variables, the configuration of the
target — what the migration functions report, and that the source stays as
it was.

Migration scenarios use the frozen collection ``deprecated_collection.zip``
or variants built from it: a collection chunked smaller than its shape,
a collection carrying an immutable variable, a view. Pruning guards also
use small collections in the current format.
"""
from __future__ import annotations

from typing import Any, cast
import contextlib
import copy
import dataclasses
import hashlib
import io
import json
import logging
import pathlib
import shutil
import warnings
import weakref
import zipfile

import fsspec
import numcodecs
import numpy
import pytest
import zarr

import zcollection
import zcollection.view

from . import reference
from .. import collection, fs_utils, meta, migration, store
from ..migration import (
    check,
    check_view,
    migrate,
    migrate_view,
    prune,
    prune_view,
    status,
    view_status,
)
from ..partitions import FILENAME as PARTITION_INDEX
from ..variable.abc import FILL_VALUE
from .cluster import dask_client, dask_cluster  # noqa: F401
from .fs import local_fs  # noqa: F401

#: The frozen collection.
ARCHIVE = pathlib.Path(__file__).parent / 'deprecated_collection.zip'

#: Partitions in the frozen collection, as named in reports.
PARTITIONS = (
    'year=2000/month=01/day=01',
    'year=2000/month=01/day=02',
    'year=2000/month=01/day=03',
)

#: Chunk size given to each dimension of the multi-chunk source.
SOURCE_CHUNKS = {
    reference.DIMENSION: 3,
    reference.IMMUTABLE_DIMENSION: 2,
}

#: Metadata files of a Zarr 2 store.
ZARR_2_FILES = frozenset({'.zarray', '.zattrs', '.zgroup', '.zmetadata'})

#: Metadata file of a Zarr 3 store.
ZARR_3_FILE = 'zarr.json'

#: The local file system, for the fixtures and the tests that stay on it.
local = fs_utils.get_fs('file')

#: Variable defined by the view.
VIEW_VARIABLE = meta.VariableSchema(
    name='derived',
    dtype=numpy.dtype('float64'),
    dimensions=(reference.DIMENSION, ),
    fill_value=reference.FILL_VALUE,
)


@pytest.fixture
def deprecated(tmp_path) -> str:
    """Extract the frozen collection, so that no test alters it."""
    path = tmp_path / 'deprecated_collection'
    with zipfile.ZipFile(ARCHIVE) as archive:
        archive.extractall(path)
    return str(path)


@pytest.fixture
def deprecated_view(deprecated, tmp_path) -> str:
    """Write a view on the frozen collection, in the deprecated format.

    The view defines one variable, filled with values read from the
    collection it references.
    """
    path = str(tmp_path / 'deprecated_view')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        zview = zcollection.create_view(path,
                                        zcollection.ViewReference(deprecated),
                                        distributed=False)
        zview.add_variable(VIEW_VARIABLE, distributed=False)
        zview.update(double_the_plain_variable,
                     VIEW_VARIABLE.name,
                     delayed=False,
                     distributed=False)

    for name in PARTITIONS:
        downgrade(fs_utils.join_path(path, name))

    local = fs_utils.get_fs('file')
    config = read_view_config(local, path)
    del config['version']
    config['metadata']['dimensions'] = list(zview.view_ref.metadata.dimensions)
    config['metadata']['chunks'] = []
    write_view_config(local, path, config)
    # An earlier release wrote no index of the partitions.
    local.rm(fs_utils.join_path(path, PARTITION_INDEX))
    return path


def double_the_plain_variable(zds, name) -> dict[str, Any]:
    """Return the values of the variable defined by the view."""
    return {name: zds.variables['plain'].values * 2.0}


def place(source: str, tested_fs) -> tuple[str, str]:
    """Copy a collection to the file system under test.

    Args:
        source: The collection to copy, on the local file system.
        tested_fs: The file system under test.

    Returns:
        The path of the copy, and the path for the target of a migration.
    """
    target = f'{tested_fs.collection}-source'
    fs_utils.copy_tree(source, target, fs_utils.get_fs('file'), tested_fs.fs)
    return target, f'{tested_fs.collection}-target'


def digest(fs: fsspec.AbstractFileSystem, path: str) -> dict[str, str]:
    """Return a digest for each file in a directory.

    Args:
        fs: The file system storing the directory.
        path: The directory to read.

    Returns:
        The checksum of each file, by path relative to the directory.
    """
    checksums: dict[str, str] = {}
    for root, _, files in fs_utils.fs_walk(fs, path):
        for name in files:
            item = fs_utils.join_path(root, name)
            checksums[item[len(path):]] = hashlib.sha256(
                fs.cat_file(item)).hexdigest()
    return checksums


def read_config(fs: fsspec.AbstractFileSystem, path: str) -> dict[str, Any]:
    """Read the configuration of a collection."""
    with fs.open(fs_utils.join_path(path,
                                    zcollection.Collection.CONFIG)) as stream:
        return json.load(stream)


def write_config(fs: fsspec.AbstractFileSystem, path: str,
                 config: dict[str, Any]) -> None:
    """Replace the configuration of a collection."""
    name = fs_utils.join_path(path, zcollection.Collection.CONFIG)
    with fs.open(name, 'w') as stream:
        json.dump(config, stream)
    fs.invalidate_cache(name)


def read_view_config(fs: fsspec.AbstractFileSystem,
                     path: str) -> dict[str, Any]:
    """Read the configuration of a view."""
    with fs.open(fs_utils.join_path(path, zcollection.View.CONFIG)) as stream:
        return json.load(stream)


def write_view_config(fs: fsspec.AbstractFileSystem, path: str,
                      config: dict[str, Any]) -> None:
    """Replace the configuration of a view."""
    name = fs_utils.join_path(path, zcollection.View.CONFIG)
    with fs.open(name, 'w') as stream:
        json.dump(config, stream)
    fs.invalidate_cache(name)


def point_view_at(fs: fsspec.AbstractFileSystem, path: str,
                  reference_path: str) -> None:
    """Update the paths stored in a copied view's configuration.

    Args:
        fs: The file system the view is held on.
        path: The directory of the view.
        reference_path: The collection the view references.
    """
    config = read_view_config(fs, path)
    config['base_dir'] = fs_utils.normalize_path(fs, path)
    config['view_ref'] = {
        'path': fs_utils.normalize_path(fs, reference_path),
        'fs': json.loads(fs.to_json()),
    }
    write_view_config(fs, path, config)


def checksum_of(fs: fsspec.AbstractFileSystem, partition: str) -> str:
    """Read the checksum stored for a partition of a view."""
    array = store.open_array(fs,
                             fs_utils.join_path(partition, '.checksum'),
                             mode='r')
    return cast('str', array.attrs['checksum'])


def unconsolidate(fs: fsspec.AbstractFileSystem, partition: str) -> None:
    """Drop the consolidated metadata of a Zarr 3 group."""
    name = fs_utils.join_path(partition, ZARR_3_FILE)
    with fs.open(name) as stream:
        metadata: dict[str, Any] = json.load(stream)
    del metadata['consolidated_metadata']
    with fs.open(name, 'w') as stream:
        json.dump(metadata, stream)
    fs.invalidate_cache(partition)


def rewrite_array(path: pathlib.Path, chunks: dict[str, int]) -> None:
    """Write a Zarr 2 array again, with the given chunking.

    Preserve the array codecs, fill value, attributes and values.

    Args:
        path: The directory of the array, on the local file system.
        chunks: The chunk size of each dimension.
    """
    metadata: dict[str, Any] = json.loads((path / '.zarray').read_text())
    attrs: dict[str, Any] = json.loads((path / '.zattrs').read_text())
    shape = tuple(metadata['shape'])
    values = zarr.open_array(store=str(path), mode='r')[...]
    compressor = metadata['compressor']

    shutil.rmtree(path)
    array: zarr.Array = zarr.create_array(
        store=str(path),
        shape=shape,
        chunks=tuple(
            min(chunks[name], size) for name, size in zip(
                attrs['_ARRAY_DIMENSIONS'], shape, strict=True)),
        dtype=metadata['dtype'],
        zarr_format=2,
        compressors=numcodecs.get_codec(compressor) if compressor else None,
        filters=[
            numcodecs.get_codec(item) for item in metadata['filters'] or []
        ],
        fill_value=metadata['fill_value'],
        attributes=attrs)
    array[...] = values


def rechunk(partition: str,
            chunks: dict[str, int],
            names: tuple[str, ...] | None = None) -> None:
    """Write the arrays of a Zarr 2 group again, with the given chunking.

    Args:
        partition: The directory of the group, on the local file system.
        chunks: The chunk size of each dimension.
        names: The arrays to write again. All of them when it is None.
    """
    directory = pathlib.Path(partition)
    for item in sorted(directory.iterdir()):
        if item.is_dir() and (names is None or item.name in names):
            rewrite_array(item, chunks)
    zarr.consolidate_metadata(str(directory), zarr_format=2)


def downgrade(partition: str) -> None:
    """Write the arrays of a view partition in the Zarr 2 format.

    Args:
        partition: The directory of the partition, on the local file system.
    """
    for path in sorted(item for item in pathlib.Path(partition).iterdir()
                       if item.is_dir()):
        array: zarr.Array = zarr.open_array(store=str(path), mode='r')
        attrs = dict(array.attrs)
        assert isinstance(array.metadata, zarr.core.metadata.ArrayV3Metadata)
        attrs['_ARRAY_DIMENSIONS'] = list(array.metadata.dimension_names or ())
        shape, dtype = array.shape, array.dtype
        fill_value, values = array.fill_value, array[...]

        shutil.rmtree(path)
        downgraded: zarr.Array = zarr.create_array(store=str(path),
                                                   shape=shape,
                                                   chunks=shape,
                                                   dtype=dtype,
                                                   zarr_format=2,
                                                   compressors=None,
                                                   filters=[],
                                                   fill_value=fill_value,
                                                   attributes=attrs)
        downgraded[...] = values


def add_immutable(path: str) -> None:
    """Add an immutable variable alongside the collection partitions.

    The frozen collection has none.

    Args:
        path: The directory of the collection, on the local file system.
    """
    values: numpy.ndarray = reference.pixel_values()
    immutable = fs_utils.join_path(path, collection.IMMUTABLE)
    array: zarr.Array = zarr.create_array(
        store=immutable,
        name='pixel',
        shape=values.shape,
        chunks=values.shape,
        dtype=values.dtype,
        zarr_format=2,
        compressors=None,
        filters=[],
        fill_value=None,
        attributes={'_ARRAY_DIMENSIONS': [reference.IMMUTABLE_DIMENSION]})
    array[...] = values
    zarr.consolidate_metadata(immutable, zarr_format=2)

    local = fs_utils.get_fs('file')
    config = read_config(local, path)
    config['dataset']['variables'].append({
        'attrs': [['units', '1']],
        'compressor':
        None,
        'dimensions': [reference.IMMUTABLE_DIMENSION],
        'dtype':
        values.dtype.str,
        'fill_value':
        None,
        'filters': [],
        'name':
        'pixel',
    })
    write_config(local, path, config)


def read_collection(path: str,
                    fs: fsspec.AbstractFileSystem) -> zcollection.Dataset:
    """Read every variable of a collection."""
    zcol = zcollection.open_collection(path, filesystem=fs)
    zds = zcol.load(delayed=False, distributed=False)
    assert zds is not None
    return zds


def assert_datasets_equal(expected, actual) -> None:
    """Assert two datasets hold the same variables, values and attributes.

    Args:
        expected: The dataset read from the source.
        actual: The dataset read from the target.
    """
    assert set(actual.variables) == set(expected.variables)
    assert attributes_of(actual.attrs) == attributes_of(expected.attrs)

    for name, variable in expected.variables.items():
        values = actual.variables[name].values
        assert values.dtype == variable.values.dtype
        assert attributes_of(actual.variables[name].attrs) == attributes_of(
            variable.attrs)

        mask = numpy.ma.getmaskarray(variable.values)
        numpy.testing.assert_array_equal(numpy.ma.getmaskarray(values), mask)
        numpy.testing.assert_array_equal(
            numpy.ma.getdata(values)[~mask],
            numpy.ma.getdata(variable.values)[~mask])


def attributes_of(attrs) -> dict[str, Any]:
    """Return the attributes of a dataset or of a variable, by name."""
    return dict(item.get_config() for item in attrs)


@pytest.mark.parametrize('dtype', ['datetime64[ns]', 'timedelta64[ns]'])
def test_temporal_comparison_handles_nat_and_preserves_units(dtype) -> None:
    """NaT compares equal while real differences and units remain
    significant."""
    values = numpy.array([1000, 'NaT'], dtype=dtype)

    assert not migration.detail._differ(values, values.copy())
    assert migration.detail._differ(values, numpy.array([1000, 0],
                                                        dtype=dtype))
    assert migration.detail._differ(
        values, values.astype(dtype.replace('[ns]', '[us]')))


def test_the_migration_module_holds_the_entry_points() -> None:
    """The migration module exports eight functions and two report classes.

    None of these names is exported at the top level of ``zcollection``.
    """
    assert set(migration.__all__) == {
        'Outcome', 'Status', 'check', 'check_view', 'migrate', 'migrate_view',
        'prune', 'prune_view', 'status', 'view_status'
    }
    assert all(
        getattr(migration, name) is value
        for name, value in (('migrate', migrate), ('status', status),
                            ('check', check), ('prune', prune),
                            ('migrate_view', migrate_view), ('check_view',
                                                             check_view),
                            ('view_status', view_status), ('prune_view',
                                                           prune_view)))
    assert not [
        name for name in migration.__all__ if hasattr(zcollection, name)
    ]


def test_the_reports_hold_the_fields_of_the_contract() -> None:
    """An outcome has three fields and a status has four."""
    assert tuple(
        item.name
        for item in dataclasses.fields(migration.Outcome)) == ('done',
                                                               'skipped',
                                                               'failed')
    assert tuple(
        item.name
        for item in dataclasses.fields(migration.Status)) == ('migrated',
                                                              'missing',
                                                              'pruned', 'lost')


def test_unstable_types_are_reported_with_all_variable_names(caplog) -> None:
    """One schema diagnostic names byte strings, including constants."""
    schema = meta.DatasetSchema([], [
        meta.VariableSchema('flag', 'S1', dimensions=('sample', )),
        meta.VariableSchema('other_flag', 'S1', dimensions=('sample', )),
        meta.VariableSchema('constant_label', 'S7'),
        meta.VariableSchema('stable_values', 'float64'),
    ])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with caplog.at_level(logging.WARNING, logger='zcollection.migration'):
            migration.detail.warn_unstable_dtypes(schema, '/source')

    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.WARNING
    assert caplog.records[0].getMessage() == (
        "Some variables in '/source' use data types whose storage format\n"
        'is not yet standardized in Zarr V3:\n'
        "  'constant_label' (|S7), 'flag' (|S1), 'other_flag' (|S1)\n\n"
        'Migration will proceed without changing the source collection.\n'
        'However, future Zarr versions or other Zarr libraries may not be\n'
        'able to read these variables from the migrated collection.')


def test_stable_types_need_no_preflight_warning(caplog) -> None:
    """A stable schema emits no diagnostic."""
    schema = meta.DatasetSchema([], [
        meta.VariableSchema('time', 'datetime64[ns]'),
        meta.VariableSchema('values', 'float64'),
        meta.VariableSchema('counts', 'int32'),
    ])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with caplog.at_level(logging.WARNING, logger='zcollection.migration'):
            migration.detail.warn_unstable_dtypes(schema, '/source')
    assert not caught
    assert not caplog.records


@pytest.mark.parametrize('is_view', [False, True])
def test_preflight_warns_before_reading_values_or_creating_the_target(
        is_view, request, tmp_path, monkeypatch, caplog) -> None:
    """The caller receives the diagnostic before any data is copied."""
    source = request.getfixturevalue(
        'deprecated_view' if is_view else 'deprecated')
    config = (read_view_config if is_view else read_config)(local, source)
    config['metadata' if is_view else 'dataset']['variables'].append(
        meta.VariableSchema('label', 'S7',
                            dimensions=(reference.DIMENSION, )).get_config())
    (write_view_config if is_view else write_config)(local, source, config)

    def forbid_read(*args, **kwargs):
        pytest.fail('The preflight must not read array values.')

    monkeypatch.setattr(zarr.Array, '__getitem__', forbid_read)
    target = tmp_path / 'target'

    def stop_before_target_creation(*args, **kwargs):
        assert "'label' (|S7)" in caplog.text
        assert not target.exists()
        raise RuntimeError('stop before target creation')

    if is_view:
        monkeypatch.setattr(local, 'makedirs', stop_before_target_creation)
    else:
        monkeypatch.setattr(migration.detail, '_open_target',
                            stop_before_target_creation)
    with caplog.at_level(logging.WARNING, logger='zcollection.migration'):
        with pytest.raises(RuntimeError, match='stop before target creation'):
            (migrate_view if is_view else migrate)(source,
                                                   str(target),
                                                   distributed=False)
    assert not target.exists()


def test_byte_string_migration_has_one_preflight_diagnostic(
        deprecated, tmp_path, caplog) -> None:
    """Preflight reports once, while Zarr's own warnings remain available."""
    config = read_config(local, deprecated)
    config['dataset']['variables'].append(
        meta.VariableSchema('label', 'S7',
                            dimensions=(reference.DIMENSION, )).get_config())
    write_config(local, deprecated, config)
    for partition in PARTITIONS:
        path = fs_utils.join_path(deprecated, partition)
        array = zarr.create_array(
            store=path,
            name='label',
            shape=(4, ),
            dtype='S7',
            zarr_format=2,
            compressors=None,
            fill_value=None,
            attributes={'_ARRAY_DIMENSIONS': [reference.DIMENSION]})
        array[...] = numpy.array([b'one', b'two', b'three', b'four'],
                                 dtype='S7')
        zarr.consolidate_metadata(path, zarr_format=2)

    target = str(tmp_path / 'target')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',
                              zarr.errors.UnstableSpecificationWarning)
        with caplog.at_level(logging.WARNING, logger='zcollection.migration'):
            outcome = migrate(deprecated, target, distributed=False)
    assert outcome.done == PARTITIONS
    assert not outcome.failed
    preflight = [
        item for item in caplog.records
        if item.getMessage().startswith('Some variables in')
    ]
    assert len(preflight) == 1
    assert "'label' (|S7)" in preflight[0].getMessage()
    assert any('NullTerminatedBytes' in str(item.message) for item in caught)
    assert check(deprecated, target, distributed=False).done == PARTITIONS


@pytest.mark.parametrize(('fs', 'distributed'), [('local_fs', False),
                                                 ('s3_fs', True)])
def test_the_values_of_every_variable_survive_the_copy(fs, request, deprecated,
                                                       distributed) -> None:
    """The target holds the values, the masks and the attributes of the
    source."""
    tested_fs = request.getfixturevalue(fs)
    source, target = place(deprecated, tested_fs)

    if distributed:
        request.getfixturevalue('dask_client')
    outcome = migrate(source,
                      target,
                      source_filesystem=tested_fs.fs,
                      target_filesystem=tested_fs.fs,
                      npartitions=1,
                      distributed=distributed)

    assert outcome.done == PARTITIONS
    assert outcome.skipped == ()
    assert outcome.failed == ()

    with pytest.warns(UserWarning, match='written by an earlier release'):
        expected = read_collection(source, tested_fs.fs)
    assert_datasets_equal(expected, read_collection(target, tested_fs.fs))


@pytest.mark.parametrize('fs', ['local_fs', 's3_fs'])
def test_the_target_is_a_writable_zarr_3_collection(fs, request,
                                                    deprecated) -> None:
    """The migrated Zarr 3 collection accepts a new variable whose values
    are entirely masked."""
    tested_fs = request.getfixturevalue(fs)
    source, target = place(deprecated, tested_fs)

    migrate(source,
            target,
            source_filesystem=tested_fs.fs,
            target_filesystem=tested_fs.fs,
            distributed=False)

    names = {
        name
        for _, _, files in fs_utils.fs_walk(tested_fs.fs, target)
        for name in files
    }
    assert ZARR_3_FILE in names
    assert names & ZARR_2_FILES == set()

    with warnings.catch_warnings():
        warnings.filterwarnings('error',
                                message='.*written by an earlier release')
        zcol = zcollection.open_collection(target,
                                           mode='w',
                                           filesystem=tested_fs.fs)

    zcol.add_variable(meta.VariableSchema(name='added',
                                          dtype=numpy.dtype('float64'),
                                          dimensions=(reference.DIMENSION, ),
                                          fill_value=reference.FILL_VALUE),
                      distributed=False)
    zds = zcol.load(delayed=False, distributed=False)
    assert zds is not None
    assert numpy.ma.getmaskarray(zds.variables['added'].values).all()


def test_the_target_is_configured_as_a_collection_written_today(
        deprecated, tmp_path) -> None:
    """The migrated collection has the same configuration as a collection
    created and populated by this release.

    The partitioned dimension has no fixed size because its length can
    vary between partitions.
    """
    target = str(tmp_path / 'target')
    today = str(tmp_path / 'today')
    zds = reference.make_dataset(immutable=False)
    written = zcollection.create_collection('time', zds,
                                            reference.make_partitioning(),
                                            today)
    written.insert(zds, distributed=False)

    migrate(deprecated, target, distributed=False)

    assert read_config(local, target) == read_config(local, today)


def test_a_target_configured_otherwise_is_refused(deprecated,
                                                  tmp_path) -> None:
    """An incompatible target configuration prevents migration."""
    target = str(tmp_path / 'target')
    migrate(deprecated, target, distributed=False)

    local = fs_utils.get_fs('file')
    config = read_config(local, target)
    config['dataset']['dimensions'] = [[
        name, -1 if name == reference.DIMENSION else 5, chunks
    ] for name, _, chunks in config['dataset']['dimensions']]
    write_config(local, target, config)

    # The contract names the type of the error.
    with pytest.raises(ValueError):  # noqa: PT011
        migrate(deprecated, target, distributed=False)


@pytest.mark.parametrize('fs', ['local_fs', 's3_fs'])
def test_a_filter_migrates_only_the_partitions_it_selects(
        fs, request, deprecated) -> None:
    """A filter selects the partitions written, and the status names the
    rest missing."""
    tested_fs = request.getfixturevalue(fs)
    source, target = place(deprecated, tested_fs)

    outcome = migrate(source,
                      target,
                      source_filesystem=tested_fs.fs,
                      target_filesystem=tested_fs.fs,
                      filters='day == 2',
                      distributed=False)

    assert outcome.done == (PARTITIONS[1], )
    assert not tested_fs.fs.exists(fs_utils.join_path(target, PARTITIONS[0]))

    report = status(source,
                    target,
                    source_filesystem=tested_fs.fs,
                    target_filesystem=tested_fs.fs)
    assert report.migrated == (PARTITIONS[1], )
    assert report.missing == (PARTITIONS[0], PARTITIONS[2])
    assert report.pruned == ()


def test_selected_partitions_migrates_only_the_partitions_it_names(
        deprecated, tmp_path) -> None:
    """Only the partitions the list names are written."""
    target = str(tmp_path / 'target')

    outcome = migrate(deprecated,
                      target,
                      selected_partitions=[PARTITIONS[0], PARTITIONS[2]],
                      distributed=False)

    assert outcome.done == (PARTITIONS[0], PARTITIONS[2])
    assert status(deprecated, target).missing == (PARTITIONS[1], )
    remaining = migrate(deprecated,
                        target,
                        selected_partitions=PARTITIONS[1],
                        distributed=False)
    assert remaining.done == (PARTITIONS[1], )


def test_a_status_on_an_empty_target_reports_every_partition_missing(
        deprecated, tmp_path) -> None:
    """Before migration, every source partition is reported as missing."""
    report = status(deprecated, str(tmp_path / 'target'))

    assert report.migrated == ()
    assert report.missing == PARTITIONS
    assert report.pruned == ()


def test_a_status_prints_the_counts_of_each_group(deprecated,
                                                  tmp_path) -> None:
    """A status reads as one line per value of the first partitioning key."""
    target = str(tmp_path / 'target')
    migrate(deprecated, target, filters='day == 2', distributed=False)

    assert str(status(deprecated, target)).splitlines() == [
        'year=2000 : 1 migrated, 2 missing',
    ]


def test_a_status_counts_as_pruned_what_the_source_no_longer_holds(
        deprecated, tmp_path) -> None:
    """A partition present only in the target is reported as pruned."""
    target = str(tmp_path / 'target')
    migrate(deprecated, target, distributed=False)
    prune(deprecated, target, filters='day == 1', distributed=False)

    report = status(deprecated, target)
    assert report.migrated == (PARTITIONS[1], PARTITIONS[2])
    assert report.missing == ()
    assert report.pruned == (PARTITIONS[0], )
    assert '1 pruned' in str(report)


@pytest.mark.parametrize('fs', ['local_fs', 's3_fs'])
def test_a_second_migration_changes_nothing(fs, request, deprecated) -> None:
    """A complete partition is skipped and left as it was written."""
    tested_fs = request.getfixturevalue(fs)
    source, target = place(deprecated, tested_fs)

    migrate(source,
            target,
            source_filesystem=tested_fs.fs,
            target_filesystem=tested_fs.fs,
            distributed=False)
    written = digest(tested_fs.fs, target)

    outcome = migrate(source,
                      target,
                      source_filesystem=tested_fs.fs,
                      target_filesystem=tested_fs.fs,
                      distributed=False)

    assert outcome.done == ()
    assert outcome.skipped == PARTITIONS
    assert outcome.failed == ()
    assert digest(tested_fs.fs, target) == written


@pytest.mark.parametrize('fs', ['local_fs', 's3_fs'])
def test_an_unconsolidated_partition_is_written_again(fs, request,
                                                      deprecated) -> None:
    """An interrupted partition is written again, and equals an
    uninterrupted copy.

    The interruption leaves the partition holding every variable but one,
    and its group metadata unconsolidated.
    """
    tested_fs = request.getfixturevalue(fs)
    source, target = place(deprecated, tested_fs)
    uninterrupted = f'{tested_fs.collection}-uninterrupted'

    for item in (uninterrupted, target):
        migrate(source,
                item,
                source_filesystem=tested_fs.fs,
                target_filesystem=tested_fs.fs,
                distributed=False)

    interrupted = fs_utils.join_path(target, PARTITIONS[1])
    tested_fs.fs.rm(fs_utils.join_path(interrupted, 'plain'), recursive=True)
    unconsolidate(tested_fs.fs, interrupted)

    outcome = migrate(source,
                      target,
                      source_filesystem=tested_fs.fs,
                      target_filesystem=tested_fs.fs,
                      distributed=False)

    assert outcome.done == (PARTITIONS[1], )
    assert outcome.skipped == (PARTITIONS[0], PARTITIONS[2])
    assert digest(tested_fs.fs, target) == digest(tested_fs.fs, uninterrupted)


@pytest.mark.parametrize('distributed', [False, True])
def test_a_partition_that_raises_does_not_stop_the_run(
        dask_client,  # noqa: F811
        deprecated,
        tmp_path,
        distributed) -> None:
    """A partition the copy stops on is recorded with its error as text,
    and the others are written.

    The partition that raises holds no consolidated metadata, and reading
    a Zarr 2 group requires it.
    """
    target = str(tmp_path / 'target')
    pathlib.Path(deprecated, PARTITIONS[1], '.zmetadata').unlink()

    outcome = migrate(deprecated, target, distributed=distributed)

    assert outcome.done == (PARTITIONS[0], PARTITIONS[2])
    assert len(outcome.failed) == 1
    partition, error = outcome.failed[0]
    assert partition == PARTITIONS[1]
    assert isinstance(error, str)
    assert error != ''
    assert status(deprecated, target).missing == (PARTITIONS[1], )


def test_parallel_migration_retries_a_partition_after_a_variable_write_fails(
        deprecated,
        tmp_path,
        dask_client,  # noqa: F811
) -> None:
    """A child task failure leaves the partition ready to be copied again."""
    partition = PARTITIONS[0]
    target = str(tmp_path / 'target')
    chunk = pathlib.Path(deprecated, partition, 'plain', '0')
    original = chunk.read_bytes()
    chunk.write_bytes(b'\x00')

    def copy_partition() -> migration.Outcome:
        return migrate(deprecated,
                       target,
                       selected_partitions=(partition, ),
                       npartitions=1)

    outcome = copy_partition()

    assert tuple(name for name, _ in outcome.failed) == (partition, )
    assert "while writing the variable 'plain'" in outcome.failed[0][1]
    assert not pathlib.Path(target, partition).exists()

    chunk.write_bytes(original)
    assert copy_partition().done == (partition, )


def test_a_failed_view_checksum_does_not_leave_a_complete_partition(
        deprecated_view, tmp_path, monkeypatch) -> None:
    """A view partition can be retried after a failure writing its checksum."""
    partition = PARTITIONS[0]
    target = tmp_path / 'target'

    def write_incomplete_checksum(path, _base, _view_ref, fs):
        store.create_array(fs,
                           fs_utils.join_path(path, '.checksum'),
                           shape=(1, ),
                           dtype=numpy.dtype('uint8'))
        raise OSError('injected checksum write failure')

    def copy_partition() -> migration.Outcome:
        return migrate_view(deprecated_view,
                            str(target),
                            selected_partitions=(partition, ),
                            distributed=False)

    with monkeypatch.context() as patch:
        patch.setattr(migration.detail, '_write_checksum',
                      write_incomplete_checksum)
        outcome = copy_partition()

    assert tuple(name for name, _ in outcome.failed) == (partition, )
    assert 'injected checksum write failure' in outcome.failed[0][1]
    assert not (target / partition).exists()
    assert copy_partition().done == (partition, )


@pytest.mark.parametrize('fs', ['local_fs', 's3_fs'])
def test_prune_removes_a_migrated_partition_and_refuses_the_others(
        fs, request, deprecated) -> None:
    """Prune only the partitions complete in the target.

    The files of the source collection itself are preserved.
    """
    tested_fs = request.getfixturevalue(fs)
    source, target = place(deprecated, tested_fs)
    migrate(source,
            target,
            source_filesystem=tested_fs.fs,
            target_filesystem=tested_fs.fs,
            filters='day == 2',
            distributed=False)

    outcome = prune(source,
                    target,
                    source_filesystem=tested_fs.fs,
                    target_filesystem=tested_fs.fs,
                    distributed=False)

    assert outcome.done == (PARTITIONS[1], )
    assert tuple(item for item, _ in outcome.failed) == (PARTITIONS[0],
                                                         PARTITIONS[2])
    assert not tested_fs.fs.exists(fs_utils.join_path(source, PARTITIONS[1]))
    assert tested_fs.fs.exists(fs_utils.join_path(source, PARTITIONS[0]))
    assert tested_fs.fs.exists(
        fs_utils.join_path(source, zcollection.Collection.CONFIG))


@pytest.mark.parametrize('fs', ['local_fs', 's3_fs'])
@pytest.mark.parametrize('distributed', [False, True])
def test_check_reads_every_value_as_equal(fs, request, deprecated,
                                          distributed) -> None:
    """Reading the copy returns the same values as the source."""
    tested_fs = request.getfixturevalue(fs)
    source, target = place(deprecated, tested_fs)
    migrate(source,
            target,
            source_filesystem=tested_fs.fs,
            target_filesystem=tested_fs.fs,
            distributed=False)

    if distributed:
        request.getfixturevalue('dask_client')
    outcome = check(source,
                    target,
                    source_filesystem=tested_fs.fs,
                    target_filesystem=tested_fs.fs,
                    npartitions=1,
                    distributed=distributed)

    assert outcome.done == PARTITIONS
    assert outcome.skipped == ()
    assert outcome.failed == ()


def test_check_releases_arrays_before_reading_the_next_variable(
        deprecated, tmp_path, monkeypatch) -> None:
    """Sequential reads retain just the source and target of one variable."""
    target = str(tmp_path / 'target')
    partition = PARTITIONS[0]
    migrate(deprecated, target, distributed=False)

    names = sorted(
        store.open_group(local, fs_utils.join_path(target, partition)))
    reads: list[str] = []
    held: list[weakref.ReferenceType[numpy.ndarray]] = []
    read = zarr.Array.__getitem__

    def track_read(array, selection):
        if reads and array.basename != reads[-1]:
            assert all(ref() is None for ref in held)
            held.clear()
        values = read(array, selection)
        held.append(weakref.ref(values))
        reads.append(array.basename)
        return values

    monkeypatch.setattr(zarr.Array, '__getitem__', track_read)
    outcome = check(deprecated,
                    target,
                    selected_partitions=(partition, ),
                    distributed=False)

    assert outcome.done == (partition, )
    assert reads == [name for name in names for _ in range(2)]


def test_check_names_the_variables_the_target_changed(deprecated,
                                                      tmp_path) -> None:
    """A partition whose values were changed is reported with the variables
    that differ."""
    target = str(tmp_path / 'target')
    migrate(deprecated, target, distributed=False)

    local = fs_utils.get_fs('file')
    for name in ('masked', 'grid'):
        array = store.open_array(local,
                                 fs_utils.join_path(target, PARTITIONS[2],
                                                    name),
                                 mode='r+')
        array[...] = numpy.ones(array.shape, dtype=array.dtype)

    outcome = check(deprecated, target, distributed=False)

    assert outcome.done == (PARTITIONS[0], PARTITIONS[1])
    assert len(outcome.failed) == 1
    partition, names = outcome.failed[0]
    assert partition == PARTITIONS[2]
    assert 'masked' in names
    assert 'grid' in names


def test_check_skips_a_partition_absent_from_the_target(deprecated,
                                                        tmp_path) -> None:
    """A partition the target does not hold is left uncompared."""
    target = str(tmp_path / 'target')
    migrate(deprecated, target, filters='day == 2', distributed=False)

    outcome = check(deprecated, target, distributed=False)

    assert outcome.done == (PARTITIONS[1], )
    assert outcome.skipped == (PARTITIONS[0], PARTITIONS[2])
    assert outcome.failed == ()


@pytest.mark.parametrize('fs', ['local_fs', 's3_fs'])
def test_the_immutable_variables_are_copied(fs, request, deprecated) -> None:
    """The immutable group is written, and read from the target."""
    add_immutable(deprecated)
    tested_fs = request.getfixturevalue(fs)
    source, target = place(deprecated, tested_fs)

    outcome = migrate(source,
                      target,
                      source_filesystem=tested_fs.fs,
                      target_filesystem=tested_fs.fs,
                      distributed=False)

    assert outcome.done == (collection.IMMUTABLE, *PARTITIONS)
    assert tested_fs.fs.exists(
        fs_utils.join_path(target, collection.IMMUTABLE, 'pixel', ZARR_3_FILE))

    zds = read_collection(target, tested_fs.fs)
    numpy.testing.assert_array_equal(zds.variables['pixel'].values,
                                     reference.pixel_values())

    again = migrate(source,
                    target,
                    source_filesystem=tested_fs.fs,
                    target_filesystem=tested_fs.fs,
                    distributed=False)
    assert again.skipped == (collection.IMMUTABLE, *PARTITIONS)
    assert again.done == ()


def test_collection_migration_reads_and_preserves_source_chunks(
        deprecated, tmp_path, monkeypatch) -> None:
    """A multi-chunk variable is copied without loading the entire array."""
    partition = PARTITIONS[0]
    target = str(tmp_path / 'target')
    rechunk(fs_utils.join_path(deprecated, partition), SOURCE_CHUNKS)
    read_sizes: list[int] = []
    read = zarr.Array.__getitem__

    def record_read(array, selection):
        values = read(array, selection)
        if array.basename == 'plain' and array.metadata.zarr_format == 2:
            read_sizes.append(values.size)
        return values

    monkeypatch.setattr(zarr.Array, '__getitem__', record_read)
    outcome = migrate(deprecated,
                      target,
                      selected_partitions=(partition, ),
                      distributed=False)

    assert outcome.done == (partition, )
    assert max(read_sizes, default=0) == SOURCE_CHUNKS[reference.DIMENSION]
    group = store.open_group(local, fs_utils.join_path(target, partition))
    expected = {
        'grid': (SOURCE_CHUNKS[reference.DIMENSION],
                 SOURCE_CHUNKS[reference.IMMUTABLE_DIMENSION]),
        'time': (SOURCE_CHUNKS[reference.DIMENSION], ),
    }
    assert {
        name: array.chunks
        for name, array in group.arrays() if name in expected
    } == expected


def test_variables_that_disagree_on_a_chunk_size_are_reported_failed(
        deprecated, tmp_path) -> None:
    """A partition holding two chunk sizes for one dimension is not
    written."""
    for name in PARTITIONS:
        rechunk(fs_utils.join_path(deprecated, name), SOURCE_CHUNKS)
    rechunk(fs_utils.join_path(deprecated, PARTITIONS[1]), {
        reference.DIMENSION: 2,
        reference.IMMUTABLE_DIMENSION: 2,
    },
            names=('grid', ))
    target = str(tmp_path / 'target')

    outcome = migrate(deprecated, target, distributed=False)

    assert outcome.done == (PARTITIONS[0], PARTITIONS[2])
    assert tuple(item for item, _ in outcome.failed) == (PARTITIONS[1], )


def test_the_source_is_unchanged(deprecated, tmp_path) -> None:
    """Migrating, checking and reading a status write nothing to the source."""
    local = fs_utils.get_fs('file')
    target = str(tmp_path / 'target')
    before = digest(local, deprecated)

    migrate(deprecated, target, distributed=False)
    assert digest(local, deprecated) == before

    check(deprecated, target, distributed=False)
    assert digest(local, deprecated) == before

    status(deprecated, target)
    assert digest(local, deprecated) == before


def test_a_migration_reads_and_writes_on_two_filesystems(deprecated) -> None:
    """Each side of a migration is read through the file system given for it."""
    target = '/migrated-collection'
    memory: fsspec.AbstractFileSystem = fsspec.filesystem('memory')
    try:
        outcome = migrate(deprecated,
                          target,
                          source_filesystem='file',
                          target_filesystem='memory',
                          distributed=False)

        assert outcome.done == PARTITIONS
        with pytest.warns(UserWarning, match='written by an earlier release'):
            expected = read_collection(deprecated, fs_utils.get_fs('file'))
        assert_datasets_equal(expected, read_collection(target, memory))
    finally:
        if memory.exists(target):
            memory.rm(target, recursive=True)


@pytest.mark.parametrize(('fs', 'distributed'), [('local_fs', True),
                                                 ('s3_fs', False)])
def test_a_view_migrates_and_keeps_its_checksum(fs, request, deprecated,
                                                deprecated_view,
                                                distributed) -> None:
    """The migrated view points at the reference and holds its checksum."""
    tested_fs = request.getfixturevalue(fs)
    source, target = place(deprecated, tested_fs)
    view_source = f'{tested_fs.view}-source'
    view_target = f'{tested_fs.view}-target'
    fs_utils.copy_tree(deprecated_view, view_source, fs_utils.get_fs('file'),
                       tested_fs.fs)
    point_view_at(tested_fs.fs, view_source, source)

    migrate(source,
            target,
            source_filesystem=tested_fs.fs,
            target_filesystem=tested_fs.fs,
            distributed=False)
    if distributed:
        request.getfixturevalue('dask_client')
    outcome = migrate_view(view_source,
                           view_target,
                           reference=target,
                           source_filesystem=tested_fs.fs,
                           target_filesystem=tested_fs.fs,
                           npartitions=1,
                           distributed=distributed)

    assert outcome.done == PARTITIONS

    config = read_view_config(tested_fs.fs, view_target)
    assert config['view_ref']['path'] == fs_utils.normalize_path(
        tested_fs.fs, target)
    assert config['base_dir'] == fs_utils.normalize_path(
        tested_fs.fs, view_target)

    for name in PARTITIONS:
        assert checksum_of(tested_fs.fs, fs_utils.join_path(
            view_target,
            name)) == checksum_of(tested_fs.fs,
                                  fs_utils.join_path(view_source, name))

    zview = zcollection.open_view(view_target, filesystem=tested_fs.fs)
    assert zview.is_synced(distributed=False)
    zds = zview.load(delayed=False, distributed=False)
    assert zds is not None
    numpy.testing.assert_array_equal(zds.variables[VIEW_VARIABLE.name].values,
                                     reference.plain_values() * 2.0)


def test_a_view_migrates_keeping_the_path_it_references(
        deprecated, deprecated_view, tmp_path) -> None:
    """A migration without a reference keeps the path the source holds."""
    target = str(tmp_path / 'view_target')

    migrate_view(deprecated_view, target, distributed=False)

    local = fs_utils.get_fs('file')
    config = read_view_config(local, target)
    assert config['view_ref']['path'] == fs_utils.normalize_path(
        local, deprecated)


@pytest.mark.parametrize('distributed', [False, True])
def test_check_compares_the_immutable_variables(deprecated, tmp_path, request,
                                                distributed) -> None:
    """The immutable group is compared, and its differences are reported.

    Nothing else in a migration reads the copy of an immutable variable: it
    is written once, and the partitions hold nothing of it.
    """
    add_immutable(deprecated)
    local = fs_utils.get_fs('file')
    target = str(tmp_path / 'target')
    migrate(deprecated, target, distributed=False)

    if distributed:
        request.getfixturevalue('dask_client')
    outcome = check(deprecated, target, distributed=distributed)
    assert outcome.done == (collection.IMMUTABLE, *PARTITIONS)
    assert not outcome.failed

    array = store.open_array(local,
                             fs_utils.join_path(target, collection.IMMUTABLE,
                                                'pixel'),
                             mode='r+')
    array[...] = reference.pixel_values() + 1

    outcome = check(deprecated, target, distributed=distributed)
    assert outcome.failed == ((collection.IMMUTABLE, 'pixel'), )
    assert outcome.done == PARTITIONS


def test_check_names_the_arrays_the_source_holds_no_chunk_of(
        deprecated, tmp_path, caplog) -> None:
    """An array with no chunks in the source is reported in a warning.

    Zarr reads it as the fill value on both sides, so a value comparison
    cannot detect the missing chunks.
    """
    local = fs_utils.get_fs('file')
    target = str(tmp_path / 'target')

    # Remove only the chunk file, leaving the array metadata intact.
    local.rm(fs_utils.join_path(deprecated, PARTITIONS[0], 'masked', '0'))
    # The whole array.
    local.rm(fs_utils.join_path(deprecated, PARTITIONS[1], 'grid'),
             recursive=True)

    migrate(deprecated, target, distributed=False)
    with caplog.at_level(logging.WARNING, logger='zcollection.migration'):
        outcome = check(deprecated, target, distributed=False)

    assert outcome.done == PARTITIONS
    assert not outcome.failed
    named: str = ' '.join(item.getMessage() for item in caplog.records)
    assert 'masked' in named
    assert 'grid' in named


def test_the_deprecated_source_emits_no_warning(deprecated, tmp_path) -> None:
    """The four functions read a collection written by an earlier release
    without warning."""
    target = str(tmp_path / 'target')

    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        migrate(deprecated, target, distributed=False)
        status(deprecated, target)
        check(deprecated, target, distributed=False)
        prune(deprecated, target, distributed=False)


def fill_the_masked_variable(partition: str) -> None:
    """Write nothing but its fill value into the ``masked`` array.

    The reference collection holds no such array, and one is needed to see
    a chunk the copy leaves out.

    Args:
        partition: The directory of the partition.
    """
    array = store.open_array(local,
                             fs_utils.join_path(partition, 'masked'),
                             mode='r+')
    array[...] = reference.FILL_VALUE


def test_a_chunk_sits_beside_the_metadata_of_its_array(deprecated,
                                                       tmp_path) -> None:
    """An array chunk uses a name starting with ``c`` followed by a dot."""
    target = str(tmp_path / 'target')
    migrate(deprecated, target, distributed=False)

    held = sorted(
        item.name
        for item in pathlib.Path(target, PARTITIONS[0], 'grid').iterdir())
    assert held == ['c.0.0', ZARR_3_FILE]


def test_a_chunk_holding_nothing_but_the_fill_value_is_not_written(
        deprecated, tmp_path) -> None:
    """A fill-value-only chunk is omitted without losing metadata or values."""
    for name in PARTITIONS:
        fill_the_masked_variable(fs_utils.join_path(deprecated, name))
    with pytest.warns(UserWarning, match='written by an earlier release'):
        source = read_collection(deprecated, local)
    target = str(tmp_path / 'target')

    migrate(deprecated, target, distributed=False)

    written = pathlib.Path(target, PARTITIONS[0], 'masked')
    assert sorted(item.name for item in written.iterdir()) == [ZARR_3_FILE]

    values = read_collection(target, local).variables['masked'].values
    assert numpy.ma.getmaskarray(values).all()
    numpy.testing.assert_array_equal(
        numpy.ma.getdata(values),
        numpy.ma.getdata(source.variables['masked'].values))


def test_check_accepts_a_migrated_float32_variable_masked_by_nan(
        deprecated, tmp_path) -> None:
    """The Zarr 2 fill value and the Zarr 3 attribute decode to float32."""
    dtype = numpy.dtype('float32')
    config = read_config(local, deprecated)
    variable = next(item for item in config['dataset']['variables']
                    if item['name'] == 'masked')
    variable.update(dtype=dtype.str, fill_value='NaN')
    write_config(local, deprecated, config)

    for partition in PARTITIONS:
        path = fs_utils.join_path(deprecated, partition)
        group = zarr.open_group(path, mode='r+', zarr_format=2)
        original = group['masked']
        assert isinstance(original, zarr.Array)
        array = group.create_array('masked',
                                   shape=original.shape,
                                   chunks=original.chunks,
                                   dtype=dtype,
                                   fill_value=numpy.nan,
                                   attributes=dict(original.attrs),
                                   config={'write_empty_chunks': True},
                                   overwrite=True)
        array[...] = numpy.nan
        zarr.consolidate_metadata(path, zarr_format=2)

    target = str(tmp_path / 'target')
    assert migrate(deprecated, target, distributed=False).done == PARTITIONS
    outcome = check(deprecated, target, distributed=False)
    assert outcome.failed == ()
    assert outcome.done == PARTITIONS


def test_a_status_counts_as_lost_what_neither_collection_holds(
        deprecated, tmp_path) -> None:
    """A partition pruned and then damaged is named, not passed over."""
    target = str(tmp_path / 'target')
    migrate(deprecated, target, distributed=False)
    prune(deprecated, target, filters='day == 1', distributed=False)
    unconsolidate(local, fs_utils.join_path(target, PARTITIONS[0]))

    report = status(deprecated, target)

    assert report.lost == (PARTITIONS[0], )
    assert report.pruned == ()
    assert '1 lost' in str(report)


def test_a_second_view_migration_holds_what_it_wrote(deprecated_view,
                                                     tmp_path) -> None:
    """A partition the target holds in full is not written again."""
    target = str(tmp_path / 'view-target')
    first = migrate_view(deprecated_view, target, distributed=False)
    assert first.done == PARTITIONS

    second = migrate_view(deprecated_view, target, distributed=False)

    assert second.done == ()
    assert second.skipped == PARTITIONS
    assert check_view(deprecated_view, target,
                      distributed=False).done == PARTITIONS


def test_prune_refuses_a_target_that_is_not_the_copy(deprecated,
                                                     tmp_path) -> None:
    """A different collection cannot serve as the source copy."""
    other = str(tmp_path / 'other')
    zds = reference.make_dataset(immutable=False)
    zds = zds.select_vars(names=['time', 'plain'])
    zcollection.create_collection('time', zds, reference.make_partitioning(),
                                  other).insert(zds, distributed=False)

    with pytest.raises(ValueError, match='is not the copy of'):
        prune(deprecated, other, distributed=False)

    assert local.exists(fs_utils.join_path(deprecated, PARTITIONS[0]))


def test_prune_removes_what_both_the_filter_and_the_list_name(
        deprecated, tmp_path) -> None:
    """A partition is pruned only if both the filter and list select it."""
    target = str(tmp_path / 'target')
    migrate(deprecated, target, distributed=False)

    outcome = prune(deprecated,
                    target,
                    filters='day == 2',
                    selected_partitions=PARTITIONS,
                    distributed=False)

    assert outcome.done == (PARTITIONS[1], )
    assert local.exists(fs_utils.join_path(deprecated, PARTITIONS[0]))
    assert local.exists(fs_utils.join_path(deprecated, PARTITIONS[2]))


def test_a_view_status_names_what_the_source_view_no_longer_holds(
        deprecated_view, tmp_path) -> None:
    """A partition present only in the copy is reported as pruned."""
    target = str(tmp_path / 'view-target')
    migrate_view(deprecated_view, target, distributed=False)
    local.rm(fs_utils.join_path(deprecated_view, PARTITIONS[0]),
             recursive=True)

    report = view_status(deprecated_view, target)

    assert report.migrated == PARTITIONS[1:]
    assert report.pruned == (PARTITIONS[0], )
    assert report.missing == ()
    assert report.lost == ()


def test_check_names_a_variable_whose_attributes_changed(deprecated,
                                                         tmp_path) -> None:
    """Changes to a variable's attributes are reported by the check."""
    target = str(tmp_path / 'target')
    migrate(deprecated, target, distributed=False)

    array = store.open_array(local,
                             fs_utils.join_path(target, PARTITIONS[0],
                                                'counts'),
                             mode='r+')
    array.attrs['units'] = 'furlongs'
    store.consolidate(local, fs_utils.join_path(target, PARTITIONS[0]))

    outcome = check(deprecated, target, distributed=False)

    assert len(outcome.failed) == 1
    partition, error = outcome.failed[0]
    assert partition == PARTITIONS[0]
    assert error.endswith('RuntimeError: counts\n')
    assert outcome.done == PARTITIONS[1:]


def test_check_names_a_variable_whose_chunking_changed(deprecated,
                                                       tmp_path) -> None:
    """Changes to a variable's chunking are detected by the check."""
    for name in PARTITIONS:
        rechunk(fs_utils.join_path(deprecated, name), SOURCE_CHUNKS)
    target = str(tmp_path / 'target')
    migrate(deprecated, target, distributed=False)

    partition = fs_utils.join_path(target, PARTITIONS[0])
    held = store.open_array(local, fs_utils.join_path(partition, 'plain'))
    again = store.create_array(local,
                               partition,
                               name='plain',
                               shape=held.shape,
                               chunks=(1, ),
                               dtype=held.dtype,
                               fill_value=held.fill_value,
                               dimensions=('num_lines', ),
                               attributes=dict(held.attrs),
                               overwrite=True)
    again[...] = held[...]
    store.consolidate(local, partition)

    outcome = check(deprecated, target, distributed=False)

    assert len(outcome.failed) == 1
    partition, error = outcome.failed[0]
    assert partition == PARTITIONS[0]
    assert error.endswith('RuntimeError: plain\n')


def test_check_names_an_array_short_of_one_chunk_of_several(
        deprecated, tmp_path, caplog) -> None:
    """Missing chunks are detected against the array's expected chunk grid."""
    partition = fs_utils.join_path(deprecated, PARTITIONS[0])
    rechunk(partition, SOURCE_CHUNKS)
    held = sorted(pathlib.Path(partition, 'plain').glob('[0-9]*'))
    assert len(held) > 1
    held[-1].unlink()

    target = str(tmp_path / 'target')
    migrate(deprecated, target, distributed=False)
    with caplog.at_level(logging.WARNING, logger='zcollection.migration'):
        check(deprecated, target, distributed=False)

    named = ' '.join(item.getMessage() for item in caplog.records)
    assert 'plain' in named


def test_check_view_names_the_variables_the_target_changed(
        deprecated_view, tmp_path) -> None:
    """A changed view partition is reported with the name of the variable
    that differs."""
    target = str(tmp_path / 'view-target')
    migrate_view(deprecated_view, target, distributed=False)

    array = store.open_array(local,
                             fs_utils.join_path(target, PARTITIONS[0],
                                                VIEW_VARIABLE.name),
                             mode='r+')
    array[...] = cast('numpy.ndarray', array[...]) + 1

    outcome = check_view(deprecated_view, target, distributed=False)

    assert len(outcome.failed) == 1
    partition, error = outcome.failed[0]
    assert partition == PARTITIONS[0]
    assert error.endswith(f'RuntimeError: {VIEW_VARIABLE.name}\n')
    assert outcome.done == PARTITIONS[1:]


def test_check_names_the_attributes_of_a_group_that_changed(
        deprecated, tmp_path) -> None:
    """Changes to dataset attributes are detected by the check."""
    target = str(tmp_path / 'target')
    migrate(deprecated, target, distributed=False)

    partition = fs_utils.join_path(target, PARTITIONS[0])
    store.write_group_attributes(local, partition, {'title': 'another'})
    store.consolidate(local, partition)

    outcome = check(deprecated, target, distributed=False)

    assert len(outcome.failed) == 1
    partition, error = outcome.failed[0]
    assert partition == PARTITIONS[0]
    assert error.endswith('RuntimeError: attributes\n')


def test_check_names_a_variable_whose_fill_value_changed(deprecated,
                                                         tmp_path) -> None:
    """A fill value is read even where it masks no element.

    ``plain`` declares none and ``counts`` declares one, so the two sides
    of the comparison are both read here.
    """
    target = str(tmp_path / 'target')
    migrate(deprecated, target, distributed=False)

    partition = fs_utils.join_path(target, PARTITIONS[0])
    for name, value in (('plain', -1234.0), ('counts', -98)):
        array = store.open_array(local,
                                 fs_utils.join_path(partition, name),
                                 mode='r+')
        array.attrs[FILL_VALUE] = value
    store.consolidate(local, partition)

    outcome = check(deprecated, target, distributed=False)

    assert len(outcome.failed) == 1
    partition, error = outcome.failed[0]
    assert partition == PARTITIONS[0]
    assert error.endswith('RuntimeError: counts, plain\n')


def test_a_selection_that_holds_no_partition_writes_nothing(
        deprecated, tmp_path) -> None:
    """A filter matching nothing leaves every field of the outcome empty."""
    target = str(tmp_path / 'target')

    outcome = migrate(deprecated,
                      target,
                      filters='day == 99',
                      distributed=False)

    assert outcome == migration.Outcome((), (), ())
    assert status(deprecated, target).missing == PARTITIONS


def test_check_view_skips_a_partition_the_target_does_not_hold(
        deprecated_view, tmp_path) -> None:
    """Without a migrated view partition, ``check_view`` skips comparison."""
    target = str(tmp_path / 'view-target')

    outcome = check_view(deprecated_view, target, distributed=False)

    assert outcome.skipped == PARTITIONS
    assert outcome.done == ()
    assert outcome.failed == ()


def test_check_names_a_variable_the_target_masks_otherwise(
        deprecated, tmp_path) -> None:
    """A difference in which values are masked is detected."""
    target = str(tmp_path / 'target')
    migrate(deprecated, target, distributed=False)

    array = store.open_array(local,
                             fs_utils.join_path(target, PARTITIONS[0],
                                                'masked'),
                             mode='r+')
    with pytest.warns(UserWarning, match='written by an earlier release'):
        source = read_collection(deprecated, local)
    assert numpy.ma.getmaskarray(source.variables['masked'].values).any()
    array[...] = numpy.ones(array.shape, dtype=array.dtype)

    outcome = check(deprecated, target, distributed=False)

    assert len(outcome.failed) == 1
    partition, error = outcome.failed[0]
    assert partition == PARTITIONS[0]
    assert error.endswith('RuntimeError: masked\n')


def test_a_filter_migrates_only_the_view_partitions_it_selects(
        deprecated_view, tmp_path) -> None:
    """A filter also limits which view partitions are migrated."""
    target = str(tmp_path / 'view-target')

    outcome = migrate_view(deprecated_view,
                           target,
                           filters='day == 2',
                           distributed=False)

    assert outcome.done == (PARTITIONS[1], )
    assert not local.exists(fs_utils.join_path(target, PARTITIONS[0]))
    assert view_status(deprecated_view,
                       target).missing == (PARTITIONS[0], PARTITIONS[2])

    checked = check_view(deprecated_view,
                         target,
                         filters='day == 2',
                         distributed=False)
    assert checked.done == (PARTITIONS[1], )


def test_prune_view_removes_a_migrated_partition_and_refuses_the_others(
        deprecated_view, tmp_path) -> None:
    """Pruning a view removes only partitions complete in its copy."""
    target = str(tmp_path / 'view-target')
    migrate_view(deprecated_view,
                 target,
                 filters='day == 2',
                 distributed=False)

    outcome = prune_view(deprecated_view, target, distributed=False)

    assert outcome.done == (PARTITIONS[1], )
    assert [name
            for name, _ in outcome.failed] == [PARTITIONS[0], PARTITIONS[2]]
    assert not local.exists(fs_utils.join_path(deprecated_view, PARTITIONS[1]))
    assert local.exists(fs_utils.join_path(deprecated_view, PARTITIONS[0]))
    assert local.exists(
        fs_utils.join_path(deprecated_view, zcollection.view.View.CONFIG))


@pytest.mark.parametrize('fs', ['local_fs', 's3_fs'])
def test_migration_updates_an_existing_partition_index(deprecated, fs,
                                                       request) -> None:
    """Later migration batches become visible through an existing index."""
    tested_fs = request.getfixturevalue(fs)
    target = str(tested_fs.collection)
    migrate(deprecated,
            target,
            filters='day == 1',
            target_filesystem=tested_fs.fs,
            distributed=False)
    zcol = zcollection.open_collection(target,
                                       mode='w',
                                       filesystem=tested_fs.fs)
    assert len(zcol.reindex()) == 1

    outcome = migrate(deprecated,
                      target,
                      filters='day > 1',
                      target_filesystem=tested_fs.fs,
                      distributed=False)

    assert not outcome.failed
    assert tuple(zcol.partitions(relative=True)) == PARTITIONS


def test_view_migration_updates_an_existing_partition_index(
        deprecated_view, tmp_path) -> None:
    """Later view migration batches become visible through an existing index."""
    target = str(tmp_path / 'view-target')
    migrate_view(deprecated_view,
                 target,
                 filters='day == 1',
                 distributed=False)
    with pytest.warns(UserWarning, match='written by an earlier release'):
        zview = zcollection.open_view(target)
    assert len(zview.reindex()) == 1

    outcome = migrate_view(deprecated_view,
                           target,
                           filters='day > 1',
                           distributed=False)

    assert not outcome.failed
    assert len(tuple(zview.partitions())) == len(PARTITIONS)


def test_prune_updates_the_source_partition_index(deprecated,
                                                  tmp_path) -> None:
    """Pruning removes the source entries of migrated partitions."""
    target = str(tmp_path / 'target')
    migrate(deprecated, target, distributed=False)
    source = migration.detail._open_source(deprecated, local)
    from ..partitions import PartitionIndex

    index = PartitionIndex(local,
                           deprecated,
                           source.partitioning,
                           writable=True)
    index.write(index.walk())

    outcome = prune(deprecated, target, filters='day == 1', distributed=False)

    assert outcome.done == (PARTITIONS[0], )
    assert tuple(source.partitions(relative=True)) == PARTITIONS[1:]


@pytest.mark.parametrize(('protocol', 'source', 'target'), [
    ('file', '/collection', '/collection'),
    ('file', '/collection', '/collection/'),
    ('file', '/collection', 'file:///collection'),
    ('file', '/collection', '/other/../collection/.'),
    ('s3', 'bucket/collection', 'bucket/collection'),
    ('s3', 'bucket/collection', 'bucket/collection/'),
    ('s3', 'bucket/collection', 's3://bucket/collection'),
    ('memory', '/collection', '/collection'),
    ('memory', '/collection', '/collection/'),
    ('memory', '/collection', 'memory:///collection'),
])
def test_prune_paths_reject_aliases(protocol, source, target) -> None:
    """Equivalent paths identify the same source location."""
    if protocol == 's3':
        pytest.importorskip('s3fs')
    fs = fsspec.filesystem(protocol)

    with pytest.raises(ValueError, match='same'):
        migration.detail._require_distinct_paths(source, target, fs, fs)


def test_prune_paths_accept_distinct_filesystems() -> None:
    """Equal paths on different file systems denote distinct locations."""
    migration.detail._require_distinct_paths('/collection',
                                             '/collection', local,
                                             fsspec.filesystem('memory'))


@pytest.mark.parametrize('fs', ['local_fs', 's3_fs'])
@pytest.mark.parametrize('is_view', [False, True])
def test_prune_refuses_its_own_source(fs, request, is_view) -> None:
    """Pruning an identical location preserves every source file."""
    tested_fs = request.getfixturevalue(fs)
    zds = reference.make_dataset(immutable=False).select_vars(
        ['time', 'plain']).isel({reference.DIMENSION: slice(0, 1)})
    source = str(tested_fs.collection)
    zcol = zcollection.create_collection('time',
                                         zds,
                                         reference.make_partitioning(),
                                         source,
                                         filesystem=tested_fs.fs)
    zcol.insert(zds, distributed=False)
    if is_view:
        zview = zcollection.create_view(str(tested_fs.view),
                                        zcollection.ViewReference(
                                            source, tested_fs.fs),
                                        filesystem=tested_fs.fs,
                                        distributed=False)
        zview.add_variable(VIEW_VARIABLE, distributed=False)
        source = str(tested_fs.view)
    before = digest(tested_fs.fs, source)

    with pytest.raises(ValueError, match='same'):
        (prune_view if is_view else prune)(source,
                                           source,
                                           source_filesystem=tested_fs.fs,
                                           target_filesystem=tested_fs.fs,
                                           distributed=False)

    assert digest(tested_fs.fs, source) == before


@pytest.mark.parametrize('is_view', [False, True])
def test_prune_accepts_the_same_path_on_distinct_filesystems(request,
                                                             is_view) -> None:
    """Equal paths on local and memory file systems identify two copies."""
    source = request.getfixturevalue(
        'deprecated_view' if is_view else 'deprecated')
    memory = fsspec.filesystem('memory')
    try:
        (migrate_view if is_view else migrate)(source,
                                               source,
                                               target_filesystem=memory,
                                               distributed=False)
        before = digest(memory, source)

        outcome = (prune_view if is_view else prune)(source,
                                                     source,
                                                     target_filesystem=memory,
                                                     distributed=False)

        assert outcome.done == PARTITIONS
        assert digest(memory, source) == before
        assert all(not local.exists(fs_utils.join_path(source, item))
                   for item in PARTITIONS)
    finally:
        memory.rm(source, recursive=True)


@pytest.mark.parametrize('fs', ['local_fs', 's3_fs'])
@pytest.mark.parametrize('mismatch', ['dtype', 'attributes', 'reference'])
def test_view_migration_refuses_an_incompatible_target(fs, request, deprecated,
                                                       deprecated_view,
                                                       tmp_path,
                                                       mismatch) -> None:
    """A conflicting schema or reference leaves the target untouched."""
    tested_fs = request.getfixturevalue(fs)
    target = str(tested_fs.view)
    reference_path = None
    variable = copy.deepcopy(VIEW_VARIABLE)
    if mismatch == 'reference':
        reference_path = str(tested_fs.collection)
        migrate(deprecated,
                reference_path,
                target_filesystem=tested_fs.fs,
                distributed=False)
    elif mismatch == 'dtype':
        variable.dtype = numpy.dtype('int16')
    else:
        variable.attrs = (meta.Attribute('units', 'm'), )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        staging = str(tmp_path / 'incompatible-view')
        zview = zcollection.create_view(staging,
                                        zcollection.ViewReference(deprecated),
                                        distributed=False)
        zview.add_variable(variable, distributed=False)
    migrate_view(staging,
                 target,
                 reference=reference_path,
                 target_filesystem=tested_fs.fs,
                 distributed=False)
    before = digest(tested_fs.fs, target)
    source_before = digest(local, deprecated_view)

    with pytest.raises(ValueError, match='configured'):
        migrate_view(deprecated_view,
                     target,
                     target_filesystem=tested_fs.fs,
                     distributed=False)

    assert digest(tested_fs.fs, target) == before
    assert digest(local, deprecated_view) == source_before


@pytest.mark.parametrize('fs', ['local_fs', 's3_fs'])
@pytest.mark.parametrize('use_reference', [False, True])
def test_view_migration_resumes_with_a_compatible_target(
        fs, request, deprecated, deprecated_view, use_reference) -> None:
    """A compatible target resumes with the requested reference."""
    tested_fs = request.getfixturevalue(fs)
    target = str(tested_fs.view)
    reference_path = None
    if use_reference:
        reference_path = str(tested_fs.collection)
        migrate(deprecated,
                reference_path,
                target_filesystem=tested_fs.fs,
                distributed=False)
    migrate_view(deprecated_view,
                 target,
                 reference=reference_path,
                 target_filesystem=tested_fs.fs,
                 filters='day == 1',
                 distributed=False)

    outcome = migrate_view(deprecated_view,
                           target,
                           reference=reference_path,
                           target_filesystem=tested_fs.fs,
                           distributed=False)

    assert outcome.done == PARTITIONS[1:]
    assert outcome.skipped == PARTITIONS[:1]
    assert not outcome.failed
    with contextlib.nullcontext() if use_reference else pytest.warns(
            UserWarning, match='written by an earlier release'):
        zview = zcollection.open_view(target, filesystem=tested_fs.fs)
    assert len(tuple(zview.partitions())) == len(PARTITIONS)
    zds = zview.load(delayed=False, distributed=False)
    assert zds is not None
    numpy.testing.assert_array_equal(zds.variables[VIEW_VARIABLE.name].values,
                                     reference.plain_values() * 2.0)


def test_a_deprecated_view_is_read(deprecated, deprecated_view) -> None:
    """A deprecated view opens with a warning and can be read."""
    with pytest.warns(UserWarning, match='written by an earlier release'):
        zview = zcollection.open_view(deprecated_view)

    assert len(tuple(zview.partitions())) == len(PARTITIONS)
    zds = zview.load(delayed=False, distributed=False)
    assert zds is not None
    numpy.testing.assert_array_equal(zds.variables[VIEW_VARIABLE.name].values,
                                     reference.plain_values() * 2.0)


def test_a_deprecated_view_refuses_what_writes(deprecated,
                                               deprecated_view) -> None:
    """A deprecated view refuses write operations."""
    with pytest.warns(UserWarning, match='written by an earlier release'):
        zview = zcollection.open_view(deprecated_view)

    calls = (
        lambda: zview.add_variable(VIEW_VARIABLE),
        lambda: zview.drop_variable(VIEW_VARIABLE.name),
        zview.reindex,
        zview.sync,
        lambda: zview.update(double_the_plain_variable, VIEW_VARIABLE.name),
        lambda: zview.update_from(reference.make_dataset(), align_on='time'),
    )
    for call in calls:
        with pytest.raises(io.UnsupportedOperation, match='not writable'):
            call()


def test_a_deprecated_view_repairs_no_partition(deprecated,
                                                deprecated_view) -> None:
    """Repairing a deprecated view fails without changing its partitions."""
    with pytest.warns(UserWarning, match='written by an earlier release'):
        zview = zcollection.open_view(deprecated_view)

    partition = fs_utils.join_path(deprecated_view, PARTITIONS[1])
    zview.fs.rm(fs_utils.join_path(partition, VIEW_VARIABLE.name),
                recursive=True)
    zview.fs.invalidate_cache()

    with pytest.warns(RuntimeWarning, match='Invalid partition'):
        assert zview.validate_partitions(
            distributed=False) == (PARTITIONS[1], )

    with pytest.warns(RuntimeWarning, match='Invalid partition'), \
            pytest.raises(PermissionError, match='read only'):
        zview.validate_partitions(distributed=False, fix=True)

    assert len(tuple(zview.partitions())) == len(PARTITIONS)
