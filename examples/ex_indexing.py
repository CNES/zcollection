"""
Indexing measurements by station
================================

Each measurement row contains two station codes. Find the rows associated
with station 10 or 20, inspect their fragments, and update the indexer after
inserting another day of measurements. See :doc:`/indexers` for details.
"""

import pathlib
import tempfile

import xarray

import zcollection
from zcollection.indexers import VariableIndexer
from zcollection.partitioning import Sequence

# %%
# Building the indexer
# ---------------------
#
# The first day has four measurements (IDs 100 to 103).
# Measurement 101 includes both stations 10 and 20.
measurements = xarray.Dataset({
    'day': ('row', [1, 1, 1, 1]),
    'measurement_id': ('row', [100, 101, 102, 103]),
    'station': (('row', 'channel'), [[10, 10], [10, 20], [20, 20], [30, 30]]),
})
workspace = tempfile.TemporaryDirectory()
root = pathlib.Path(workspace.name)
source = zcollection.Dataset.from_xarray(measurements, delayed=False)
collection = zcollection.create_collection('day', source, Sequence(('day', )),
                                           str(root / 'measurements'))
collection.insert(source, distributed=False)

path = root / 'stations.parquet'
indexer = VariableIndexer(path=path, variables=('station', ))
indexer.update(collection, distributed=False)

# %%
# Inspecting the fragments of a day
# ---------------------------------
#
# Station 10 occupies rows 0 and 1. Station 20 occupies rows 1 and 2.
for (station, ), span in indexer.for_partition('day=1'):
    print(station, span)

# %%
# Loading measurements for either station
# ----------------------------------------
#
# Open the saved index file and query the station field. The fragments for
# stations 10 and 20 overlap at row 1, which is loaded only once.
# The selected measurement IDs are 100, 101 and 102.
indexer = VariableIndexer.open(path)
stations = indexer['station'].isin([10, 20])
selection = indexer.query(stations)
rows = collection.load(selected_rows=selection, distributed=False)
assert rows is not None
print(rows['measurement_id'].values)

# %%
# Adding a day of measurements
# ----------------------------
#
# Update the indexer for the partitions written by the insert. Running the
# same query again now includes measurement 105 from day 2.
next_day = xarray.Dataset({
    'day': ('row', [2, 2]),
    'measurement_id': ('row', [104, 105]),
    'station': (('row', 'channel'), [[30, 30], [20, 30]]),
})
changed = collection.insert(next_day, distributed=False)
indexer.update(collection, selected_partitions=changed, distributed=False)

rows = collection.load(selected_rows=indexer.query(stations),
                       distributed=False)
assert rows is not None
print(rows['measurement_id'].values)
