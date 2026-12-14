# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""GeoHash extraction, filtering and updates on collection rows."""
import shutil

import numpy
import pyarrow
import pytest
import xarray

import zcollection
from zcollection.indexers import GeoHashIndexer, extract_geohash
from zcollection.partitioning import Date
from zcollection.tests.cluster import dask_client, dask_cluster  # noqa: F401

from . import data

geohash = pytest.importorskip('pyinterp.geohash')


def create_collection(path, ds):
    """Create a daily collection of coordinate observations."""
    return zcollection.create_collection('time', ds, Date(('time', ), 'D'),
                                         str(path))


def load_ids(collection, selection):
    """Read the selected source IDs in collection order."""
    loaded = collection.load(selected_rows=selection,
                             selected_variables=['source_id'],
                             distributed=False)
    assert loaded is not None
    return tuple(loaded['source_id'].values)


def spatial_data():
    """Create six rows with overlapping cells and missing coordinates."""
    ds = data.dataset([(301, 1, 1, 3), (302, 1, 1, 4), (303, 1, 1, 4),
                       (304, 1, 1, 4), (305, 2, 1, 4), (306, 3, 1, 4)])
    ds = ds.drop_vars(['cycle_number', 'pass_number'])
    # At precision 1, (10, 10) belongs to s and (-10, 10) to e.
    ds['lon_obs'] = (('line', 'num_pixels'), [[10., 10.], [-10., 10.],
                                              [-10., -10.], [10., 10.],
                                              [10., 10.], [-999., 10.]])
    ds['lon_obs'].encoding['_FillValue'] = -999.
    latitude = numpy.full((6, 2), 10.)
    latitude[-1, 1] = numpy.nan
    ds['lat_obs'] = (('line', 'num_pixels'), latitude)
    return ds


@pytest.mark.parametrize('geometry', ['nadir', 'single_pixel', 'swath'])
def test_spatial_geohash(tmp_path, geometry):
    """Index occupied cells and read each matching row once."""
    source = spatial_data()
    if geometry == 'nadir':
        source = source.isel(num_pixels=1)
    elif geometry == 'single_pixel':
        source = source.isel(num_pixels=slice(1, 2))
    ds = zcollection.Dataset.from_xarray(source, delayed=False)
    collection = create_collection(tmp_path / 'source', ds)
    collection.insert(ds, distributed=False)
    index = GeoHashIndexer(path=tmp_path / 'spatial.parquet',
                           longitude='lon_obs',
                           latitude='lat_obs',
                           precision=1)
    index.update(collection, distributed=False)
    reopened = GeoHashIndexer.open(index.path)
    assert reopened.precision == 1
    assert reopened.fields['geohash'] == pyarrow.binary(1)
    day1 = dict(reopened.for_partition(data.D1).by_value())
    assert day1 == {
        (b's', ): [slice(0, 2), slice(3, 4)],
        (b'e', ): [slice(1 if geometry == 'swath' else 2, 3)]
    }
    assert list(reopened.for_partition(data.D2)) == [((b's', ), slice(0, 1))]
    assert list(reopened.for_partition(data.D3)) == []
    selection = reopened.query(reopened['geohash'] == b's')
    assert load_ids(collection, selection) == (301, 302, 304, 305)


def test_nadir_fragments_split_at_missing_coordinates():
    """A missing row splits consecutive visits to the same cell."""
    source = xarray.Dataset({
        'lon': ('line', [10., 10., -999., 10.]),
        'lat': ('line', [10., 10., 10., 10.]),
    })
    source['lon'].encoding['_FillValue'] = -999.
    ds = zcollection.Dataset.from_xarray(source, delayed=False)
    fragments = extract_geohash(ds, ('lon', 'lat'),
                                precision=1,
                                dimension='line')
    assert list(fragments) == [
        ((b's', ), slice(0, 2)),
        ((b's', ), slice(3, 4)),
    ]


def test_query_geohash_codes_after_open(tmp_path):
    """Combine cell codes at different precisions with row and partition filters."""
    # Row 102 matches two cells in u09. Row 104 matches only its upper bound.
    codes = numpy.array([[b'u08zz', b'u0900'], [b'u09tv', b'u09zz'],
                         [b'u0b00', b'u0b01'], [b'u09zz', b'u0b01']])
    lon, lat = geohash.decode(codes.ravel())
    source = data.dataset([(101, 1, 1, 1), (102, 1, 1, 1), (103, 1, 1, 1),
                           (104, 1, 1, 1)])
    source['lon'] = (('line', 'pixel'), lon.reshape(codes.shape))
    source['lat'] = (('line', 'pixel'), lat.reshape(codes.shape))
    ds = zcollection.Dataset.from_xarray(source, delayed=False)
    collection = create_collection(tmp_path / 'source', ds)
    collection.insert(ds, distributed=False)
    index = GeoHashIndexer(path=tmp_path / 'cells.parquet',
                           longitude='lon',
                           latitude='lat',
                           precision=5)
    index.update(collection, distributed=False)
    index = GeoHashIndexer.open(index.path)

    assert load_ids(collection, index.query(geohash='u09')) == (101, 102, 104)
    assert load_ids(collection,
                    index.query(selected_partitions=[data.D1])) == (101, 102,
                                                                    103, 104)
    assert not index.query(geohash='u09', selected_partitions=[]).partitions
    assert load_ids(collection, index.query(geohash=b'u09tvx')) == (102, )
    assert load_ids(collection, index.query(
        geohash=['u09', b'u09tv', 'u0b00'])) == (101, 102, 103, 104)
    mixed = index.query(geohash=['u08', 'u0b', b'u09z', b'u0900'])
    assert set(mixed.partitions[data.D1].fields['geohash']) == {
        b'u08zz', b'u0b00', b'u0b01', b'u09zz', b'u0900'
    }
    assert load_ids(
        collection,
        index.query(where=index['geohash'] == b'u0900',
                    geohash='u09')) == (101, )
    assert not index.query(geohash=[]).partitions
    with pytest.raises(ValueError, match='GeoHash'):
        index.query(geohash='u09tv!')


@pytest.mark.usefixtures('dask_client')
def test_distributed_geohash_update_after_open(tmp_path):
    """Both execution modes replace the same fragments after reopening an index."""
    ds = zcollection.Dataset.from_xarray(spatial_data(), delayed=False)
    collection = create_collection(tmp_path / 'source', ds)
    collection.insert(ds, distributed=False)
    local_path = tmp_path / 'sequential.parquet'
    distributed_path = tmp_path / 'distributed.parquet'
    index = GeoHashIndexer(path=local_path,
                           longitude='lon_obs',
                           latitude='lat_obs',
                           precision=1)
    index.update(collection, distributed=False)
    shutil.copyfile(local_path, distributed_path)

    def reflect_longitude(ds):
        return {'lon_obs': -ds['lon_obs'].values}

    collection.update(reflect_longitude,
                      variables=['lon_obs'],
                      selected_partitions=[data.D1],
                      distributed=False)
    for path, distributed in ((local_path, False), (distributed_path, True)):
        GeoHashIndexer.open(path).update(collection,
                                         selected_partitions=[data.D1],
                                         distributed=distributed)

    # On day one the two cells per row are now ee, se, ss, ee.
    expected = {(b'e', ): [slice(0, 2), slice(3, 4)], (b's', ): [slice(1, 3)]}
    for path in (local_path, distributed_path):
        reader = GeoHashIndexer.open(path)
        assert dict(reader.for_partition(data.D1).by_value()) == expected
        assert list(reader.for_partition(data.D2)) == [((b's', ), slice(0, 1))]
        assert list(reader.for_partition(data.D3)) == []
        selection = reader.query(reader['geohash'] == b's')
        assert load_ids(collection, selection) == (302, 303, 305)


@pytest.mark.parametrize(('lon_axis', 'lat_axis'), [(0, 0), (1, 1), (0, 1),
                                                    (1, 0)])
def test_geohash_uses_partition_dimension(tmp_path, lon_axis, lat_axis):
    """Each coordinate uses its own row axis when the axes are transposed."""
    source = data.dataset([(100, 1, 1, 1), (101, 1, 1, 1), (102, 1, 1, 1)])
    source = source[['time', 'source_id']].rename_dims({'line': 'sample'})
    # Only pixel 0 of observation 101 has positive longitude and latitude.
    source['lon_obs'] = (('sample', 'pixel'), [[-10., -10.], [10., -10.],
                                               [-10., -10.]])
    source['lat_obs'] = (('sample', 'pixel'), [[-10., -10.], [10., -10.],
                                               [-10., -10.]])
    if lon_axis:
        source['lon_obs'] = source['lon_obs'].transpose('pixel', 'sample')
    if lat_axis:
        source['lat_obs'] = source['lat_obs'].transpose('pixel', 'sample')
    ds = zcollection.Dataset.from_xarray(source, delayed=False)
    collection = create_collection(tmp_path / 'source', ds)
    collection.insert(ds, distributed=False)
    index = GeoHashIndexer(path=tmp_path / 'spatial.parquet',
                           longitude='lon_obs',
                           latitude='lat_obs',
                           precision=1)
    before = index.extract(ds, dimension='sample')
    assert dict(before.by_value()) == {
        (b'7', ): [slice(0, 3)],
        (b's', ): [slice(1, 2)]
    }
    index.update(collection, distributed=False)
    selection = index.query(index['geohash'] == b's')
    assert index.extract(ds, dimension='sample') == before
    assert index.for_partition(data.D1) == before
    assert load_ids(collection, selection) == (101, )


@pytest.mark.parametrize(('name', 'dims', 'diagnostic'), [
    ('lon_obs', ('channel_a', ), "lon_obs.*row dimension 'sample'"),
    ('lat_obs', ('channel_a', ), "lat_obs.*row dimension 'sample'"),
    ('lat_obs',
     ('sample', ), 'Longitude and latitude must have the same dimensions'),
    ('lat_obs', ('sample', 'channel_b'),
     'share the same additional dimension.*channel_a.*channel_b'),
],
                         ids=[
                             'longitude-missing-row', 'latitude-missing-row',
                             'different-ranks', 'different-channels'
                         ])
def test_rejects_incompatible_dimensions_on_empty_collection(
        tmp_path, name, dims, diagnostic):
    """Reject incompatible coordinate dimensions before reading partitions."""
    source = spatial_data().rename_dims({
        'line': 'sample',
        'num_pixels': 'channel_a'
    })
    coordinate = source[name]
    if len(dims) == 1:
        removed_axis = next(axis for axis in coordinate.dims
                            if axis not in dims)
        coordinate = coordinate.isel({removed_axis: 0})
    source[name] = (dims, coordinate.values)
    ds = zcollection.Dataset.from_xarray(source, delayed=False)
    empty = create_collection(tmp_path / 'empty', ds)
    index = GeoHashIndexer(path=tmp_path / 'spatial.parquet',
                           longitude='lon_obs',
                           latitude='lat_obs')
    with pytest.raises(ValueError, match=diagnostic):
        index.update(empty, distributed=False)


@pytest.mark.parametrize(('precision', 'expected'), [(1, b's'), (5, b's1z0g')])
def test_precision_on_empty_and_populated_sources(tmp_path, precision,
                                                  expected):
    """Persist the named coordinates and precision even for an empty source."""
    definition = GeoHashIndexer(path=tmp_path / 'spatial.parquet',
                                latitude='lat_obs',
                                longitude='lon_obs',
                                precision=numpy.int64(precision))
    ds = zcollection.Dataset.from_xarray(spatial_data(), delayed=False)
    fragments = definition.extract(ds, dimension='line')
    assert fragments.fields['geohash'].dtype == numpy.dtype(f"S{precision}")
    assert expected in fragments.fields['geohash']
    collection = create_collection(tmp_path / 'source', ds)
    definition.update(collection, distributed=False)
    reopened = GeoHashIndexer.open(definition.path)
    assert (reopened.longitude, reopened.latitude) == ('lon_obs', 'lat_obs')
    assert reopened.variables == ('lon_obs', 'lat_obs')
    assert reopened.precision == precision
    assert reopened.fields['geohash'] == pyarrow.binary(precision)
    assert not reopened.query(reopened['geohash'] == expected).partitions

    collection.insert(ds, distributed=False)
    reopened.update(collection, distributed=False)
    reader = GeoHashIndexer.open(definition.path)
    ((code, ), _) = next(iter(reader.for_partition(data.D2)))
    assert code == expected
    matches = reader.query(reader['geohash'] == code).partitions
    assert list(matches[data.D1]) == [((code, ), slice(0, 2)),
                                      ((code, ), slice(3, 4))]
    assert list(matches[data.D2]) == [((code, ), slice(0, 1))]
