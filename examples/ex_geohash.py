"""
Indexing observations by GeoHash cell
=====================================

Use a GeoHash indexer to find satellite observations in a geographic area.
Then build a custom indexer to identify passes of a particular cycle with
observations in the selected cells. Finally, update the GeoHash indexer
after adding another day of observations. See :doc:`/indexers`.
"""

import dataclasses
import pathlib
import tempfile

import matplotlib.patches
import matplotlib.pyplot
import numpy
import pyarrow
from pyinterp import geohash
from pyinterp.geometry.geographic import Box
import xarray

import zcollection
from zcollection.indexers import (
    Fragments,
    GeoHashIndexer,
    Indexer,
    extract_geohash,
    geohash_filter,
    variable_fragments,
)
from zcollection.partitioning import Date


# %%
# Creating the collection
# -----------------------
#
# Create two days of synthetic observations over the North Atlantic, with
# one cycle of four passes per day. Each pass contains 200 observations
# along a straight track heading northeast or southeast. The collection
# uses daily partitions, with one cycle in each partition.
def cycle(number):
    """Return the observations of one cycle."""
    passes = []
    for pass_number, start in enumerate((-35, -30, -25, -20), start=1):
        position = numpy.linspace(0, 1, 200)
        latitude = 30 + 35 * position
        if pass_number % 2 == 0:
            latitude = latitude[::-1]
        passes.append(
            xarray.Dataset({
                'time': ('obs', numpy.datetime64('2026-06-01', 'D') +
                         numpy.timedelta64(number - 1, 'D') +
                         numpy.timedelta64(6 * (pass_number - 1), 'h') +
                         numpy.arange(200) * numpy.timedelta64(1, 's')),
                'cycle_number': ('obs', numpy.full(200, number, 'uint16')),
                'pass_number': ('obs', numpy.full(200, pass_number, 'uint16')),
                'lon': ('obs', start + 20 * position),
                'lat': ('obs', latitude),
            }))
    return zcollection.Dataset.from_xarray(xarray.concat(passes, 'obs'),
                                           delayed=False)


workspace = tempfile.TemporaryDirectory()
root = pathlib.Path(workspace.name)
first = cycle(1)
by_day = Date(('time', ), 'D')
collection = zcollection.create_collection('time', first, by_day,
                                           str(root / 'observations'))
collection.insert(first, distributed=False)
collection.insert(cycle(2), distributed=False)

# %%
# Building the indexer
# --------------------
#
# At precision 3, a cell spans about 1.4 degrees of longitude and latitude.
# Build the indexer from the longitude and latitude variables, then inspect
# its fields and the first five fragments of the first day.
cells = GeoHashIndexer(path=root / 'cells.parquet',
                       longitude='lon',
                       latitude='lat',
                       precision=3)
cells.update(collection, distributed=False)
print(cells.fields)
first_day = cells.for_partition('year=2026/month=06/day=01')
for (code, ), span in list(first_day)[:5]:
    print(code, span)

# %%
# Searching an area
# -----------------
#
# Find the GeoHash cells that intersect the area and load the observations
# in those cells. Some cells extend beyond the area, so filter the loaded
# coordinates to retain only the observations inside the box.
west, south, east, north = -25, 44, -15, 50
area = Box((west, south), (east, north))
codes = geohash.bounding_boxes(area, precision=cells.precision)
rows = collection.load(selected_rows=cells.query(geohash=codes),
                       distributed=False)
assert rows is not None
lon, lat = rows['lon'].values, rows['lat'].values
inside = (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)
inside_rows = rows.isel({'obs': numpy.flatnonzero(inside)})
print(f'{len(codes)} cells, {lon.size} rows loaded, {inside.sum()} inside')

# %%
# The black rectangle marks the area, and the blue rectangles mark the
# selected cells. Red points are loaded observations inside the area;
# orange points are loaded observations outside it. Gray points show the
# original tracks, which are identical for both cycles.
everything = collection.load(distributed=False)
assert everything is not None
figure, axes = matplotlib.pyplot.subplots(figsize=(7, 6))
axes.plot(everything['lon'].values,
          everything['lat'].values,
          '.',
          markersize=1,
          color='lightgray',
          label='passes')
for i, code in enumerate(codes):
    cell = geohash.GeoHash.from_string(code.decode()).bounding_box()
    axes.add_patch(
        matplotlib.patches.Rectangle(
            (cell.min_corner.lon, cell.min_corner.lat),
            cell.max_corner.lon - cell.min_corner.lon,
            cell.max_corner.lat - cell.min_corner.lat,
            fill=False,
            edgecolor='tab:blue',
            linewidth=0.5,
            label='selected cells' if i == 0 else None))
axes.add_patch(
    matplotlib.patches.Rectangle((west, south),
                                 east - west,
                                 north - south,
                                 fill=False,
                                 edgecolor='black',
                                 linewidth=1.5,
                                 label='area'))
axes.plot(lon[~inside],
          lat[~inside],
          '.',
          markersize=3,
          color='tab:orange',
          label='outside area')
axes.plot(inside_rows['lon'].values,
          inside_rows['lat'].values,
          '.',
          markersize=3,
          color='tab:red',
          label='inside area')
axes.set_xlabel('Longitude (degrees)')
axes.set_ylabel('Latitude (degrees)')
axes.set_aspect('equal')
axes.legend(loc='lower right')
matplotlib.pyplot.show()


# %%
# Combining cells with passes
# ---------------------------
#
# To identify passes with observations in the selected cells, build a custom
# indexer with three fields: the cycle number, pass number, and cell code.
# :py:func:`~zcollection.indexers.variable_fragments` first groups rows by
# cycle and pass, then :py:func:`~zcollection.indexers.extract_geohash`
# groups the rows of each of these fragments by cell.
@dataclasses.dataclass
class PassCellIndexer(Indexer):
    precision: int = dataclasses.field(default=3, metadata={'persist': True})

    def field_types(self, collection):
        variables = collection.metadata.variables
        return {
            'cycle_number': variables['cycle_number'].dtype,
            'pass_number': variables['pass_number'].dtype,
            'cell': pyarrow.binary(self.precision),
        }

    def extract(self, ds, *, dimension):
        starts, stops, cycles, numbers, cell_codes = [], [], [], [], []
        pass_fragments = variable_fragments(ds,
                                            ('cycle_number', 'pass_number'),
                                            dimension)
        for (cycle_number, pass_number), span in pass_fragments:
            part = ds.isel({dimension: span})
            cell_fragments = extract_geohash(part, ('lon', 'lat'),
                                             precision=self.precision,
                                             dimension=dimension)
            for (code, ), section in cell_fragments:
                # Convert pass-local bounds to positions in the partition.
                starts.append(span.start + section.start)
                stops.append(span.start + section.stop)
                cycles.append(cycle_number)
                numbers.append(pass_number)
                cell_codes.append(code)
        fields = {
            'cycle_number': numpy.array(cycles, ds['cycle_number'].dtype),
            'pass_number': numpy.array(numbers, ds['pass_number'].dtype),
            'cell': numpy.array(cell_codes, f'S{self.precision}'),
        }
        return Fragments(numpy.array(starts, 'int64'),
                         numpy.array(stops, 'int64'), fields)


inputs = ('cycle_number', 'pass_number', 'lon', 'lat')
pass_cells = PassCellIndexer(path=root / 'pass-cells.parquet',
                             variables=inputs,
                             precision=cells.precision)
pass_cells.update(collection, distributed=False)

# %%
# Use :py:func:`~zcollection.indexers.geohash_filter` to select the same
# cells, and restrict the query to cycle 2. Read the cycle and pass numbers
# directly from the matching fragments, without loading the observations.
selection = pass_cells.query(
    geohash_filter('cell', codes, precision=pass_cells.precision)
    & (pass_cells['cycle_number'] == 2))
matching_passes = {(int(cycle_number), int(pass_number))
                   for fragments in selection.partitions.values()
                   for (cycle_number, pass_number, _code), _span in fragments}
print(sorted(matching_passes))

# %%
# Adding a day of observations
# ----------------------------
#
# Insert another day and update the GeoHash indexer only for the partitions
# returned by insert(). The same query now includes observations from
# cycle 3.
changed = collection.insert(cycle(3), distributed=False)
cells.update(collection, selected_partitions=changed, distributed=False)
rows = collection.load(selected_rows=cells.query(geohash=codes),
                       distributed=False)
assert rows is not None
print(numpy.unique(rows['cycle_number'].values))
