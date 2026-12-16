Indexing and selecting rows
===========================

An indexer lets you find rows in a collection without reading every
partition. It records groups of consecutive rows and their associated
values in a Parquet file. These named values are called **fields**. A
query selects rows by field values, and the resulting selection can be
passed to a collection or view through ``selected_rows``.

The **input variables** are the collection variables that an indexer
reads to obtain its field values. Choose an indexer according to the
fields you want to query:

.. list-table::
   :header-rows: 1

   * - Indexer
     - Input variables
     - Fields
   * - :py:class:`~zcollection.indexers.VariableIndexer`
     - One or more variables, such as ``cycle_number`` and ``pass_number``
     - The same names, in the same order
   * - :py:class:`~zcollection.indexers.GeoHashIndexer`
     - Longitude and latitude, in degrees
     - ``geohash``, the code of a GeoHash cell

.. note::

   Both indexers require PyArrow. Building or updating a GeoHash indexer
   also requires pyinterp. See :doc:`install` for versions and
   installation commands.


Indexing variable values
------------------------

:py:class:`~zcollection.indexers.VariableIndexer` indexes the values of
existing variables. Each variable provides a field with the same name.

A satellite collection may contain several passes in each partition, and
a pass may span several partitions. To load pass 4 of every cycle, build
an indexer on the cycle and pass numbers with
:py:meth:`~zcollection.indexers.Indexer.update`, select the rows with
:py:meth:`~zcollection.indexers.Indexer.query`, and load them with
:py:meth:`~zcollection.collection.Collection.load`:

.. code-block:: python

    from zcollection.indexers import VariableIndexer

    passes = VariableIndexer(
        path='passes.parquet', variables=('cycle_number', 'pass_number')
    )
    passes.update(collection, distributed=False)
    selection = passes.query(passes['pass_number'] == 4)
    rows = collection.load(selected_rows=selection, distributed=False)

``passes['pass_number']`` refers to a field in a query. See
`Writing query expressions`_ to combine conditions.

Several values per row
~~~~~~~~~~~~~~~~~~~~~~

A two-dimensional variable can associate several field values with the
same row. The :doc:`station example <auto_examples/ex_indexing>` uses a
collection in which each measurement records two station codes:

.. code-block:: text

    measurement_id    station
    100               10, 10
    101               10, 20
    102               20, 20
    103               30, 30

Measurement 101 belongs to both stations 10 and 20. With this collection,
index ``station`` and load the measurements for station 10, station 20,
and either station:

.. code-block:: python

    stations = VariableIndexer(path='stations.parquet', variables=('station',))
    stations.update(collection, distributed=False)
    for condition in (
        stations['station'] == 10,
        stations['station'] == 20,
        stations['station'].isin([10, 20]),
    ):
        selection = stations.query(condition)
        rows = collection.load(selected_rows=selection, distributed=False)
        print(rows['measurement_id'].values)

.. code-block:: text

    [100 101]
    [101 102]
    [100 101 102]

The last query matches measurement 101 through both station codes.
``load`` returns the full row only once, including both station values.

When indexing several variables, all two-dimensional variables must share
the same additional dimension. Their values at corresponding positions
are indexed together. Each one-dimensional variable contributes its row
value to every position on that row.

A fill value or NaT in a one-dimensional variable excludes the entire
row; in a two-dimensional variable, it excludes the corresponding
position.


Indexing GeoHash cells
----------------------

:py:class:`~zcollection.indexers.GeoHashIndexer` indexes collection rows
by the GeoHash cells containing their coordinates. A GeoHash code
identifies a geographic cell. Each additional character divides that cell
into 32 smaller cells.

The ``precision`` parameter sets the number of characters per code, from
1 to 12. At precision 3 (the default), a cell spans about 1.4 degrees in
both longitude and latitude. At precision 5, it spans about 0.044 degrees.
Higher precision gives smaller cells and can increase the size of the
index file.

To load rows in cells with the prefix ``u09``, use a collection containing
``lon`` and ``lat``, build an indexer at precision 5 with
:py:meth:`~zcollection.indexers.Indexer.update`, and select rows with
:py:meth:`~zcollection.indexers.GeoHashIndexer.query`. Pass the selection to
:py:meth:`~zcollection.collection.Collection.load`:

.. code-block:: python

    from zcollection.indexers import GeoHashIndexer

    cells = GeoHashIndexer(
        path='cells.parquet', longitude='lon', latitude='lat', precision=5
    )
    cells.update(collection, distributed=False)
    selection = cells.query(geohash='u09')
    rows = collection.load(selected_rows=selection, distributed=False)

The indexer reads the coordinates as follows:

- Longitude and latitude have the same dimensions, in any order: the
  partitioned dimension and, optionally, one additional dimension, such as
  the pixels of a swath.
- A row belongs to every cell that contains one of its coordinate pairs.
  With one pair per row, that is a single cell.
- A pair with a fill value, NaN, or an infinite coordinate is ignored.
- Loading a selected row returns the whole row, including its pairs in
  other cells.

Pass one or more cell codes to ``geohash=``, as text or bytes:

- A code shorter than the precision matches any indexed cell with that
  prefix. At precision 5, ``'u09'`` covers the 1024 possible cells from
  ``'u0900'`` to ``'u09zz'``.
- A longer code selects its parent cell at the indexer's precision.
  For example, ``'u09tvx'`` selects ``'u09tv'`` at precision 5.

Searching an area
~~~~~~~~~~~~~~~~~

To find rows in a geographic area, use
:py:func:`pyinterp.geohash.bounding_boxes` to obtain the cells that
intersect the area at the indexer's precision. Then query their codes. For
example, use a :py:class:`~pyinterp.geometry.geographic.Box` defined by
two (longitude, latitude) pairs:

.. code-block:: python

    from pyinterp import geohash
    from pyinterp.geometry.geographic import Box

    area = Box((2.2, 48.8), (2.5, 48.95))
    codes = geohash.bounding_boxes(area, precision=cells.precision)
    selection = cells.query(geohash=codes)
    rows = collection.load(selected_rows=selection, distributed=False)

:py:func:`~pyinterp.geohash.bounding_boxes` also accepts a
:py:class:`~pyinterp.geometry.geographic.Polygon` or a
:py:class:`~pyinterp.geometry.geographic.MultiPolygon`.

The selection includes rows in cells that intersect the area. Those cells
may extend beyond its boundaries, and a selected row may also contain
coordinate pairs in other cells. To keep only the pairs inside the area,
filter the loaded coordinates.

See the :doc:`GeoHash example <auto_examples/ex_geohash>` for a visual
comparison of the selected cells and the geographic area.


Loading the selected rows
-------------------------

:py:meth:`~zcollection.indexers.Indexer.query` returns an
:py:class:`~zcollection.indexers.IndexSelection`. Pass it to
:py:meth:`~zcollection.collection.Collection.load` with ``selected_rows``:

.. code-block:: python

    rows = collection.load(selected_rows=selection, distributed=False)

- The rows follow collection order: first by partition, then by row
  position within each partition.
- Each matching row is loaded only once.
- If no selected rows are available, ``load`` returns ``None``.

The selection can be reused. To load the matching rows in a view, pass it
to :py:meth:`view.load(selected_rows=selection, distributed=False)
<zcollection.view.View.load>`. Only the partitions included in the view
are read.


Writing query expressions
-------------------------

:py:meth:`~zcollection.indexers.Indexer.query` selects rows with a PyArrow
:py:class:`~pyarrow.dataset.Expression` on the fields. Write
``passes['pass_number']`` to refer to a field; it is equivalent to
``pyarrow.compute.field('pass_number')``. Without an expression,
``query`` selects every indexed row.

Expressions work with every indexer. For GeoHash cells and prefixes, use
``geohash=`` as described in `Indexing GeoHash cells`_.

You can build expressions using:

- Comparisons: ``==``, ``!=``, ``<``, ``<=``, ``>``, and ``>=``.
- ``isin`` to match any of several values.
- ``&`` (and) and ``|`` (or) to combine conditions, and ``~`` (not) to
  negate a condition.
- Many :doc:`PyArrow compute functions <pyarrow:python/api/compute>` to
  transform or test field values.

For example, to select passes 10 to 19 of cycles 2 and 4:

.. code-block:: python

    selection = passes.query(
        passes['cycle_number'].isin([2, 4])
        & (passes['pass_number'] >= 10)
        & (passes['pass_number'] < 20)
    )

To select a range of passes spanning several cycles, for example from
cycle 2, pass 4, to cycle 6, pass 60 (both inclusive), combine conditions
for the first cycle, the intervening cycles, and the last cycle:

.. code-block:: python

    cycle = passes['cycle_number']
    pass_number = passes['pass_number']
    selection = passes.query(
        ((cycle == 2) & (pass_number >= 4))
        | ((cycle > 2) & (cycle < 6))
        | ((cycle == 6) & (pass_number <= 60))
    )

For an indexer with a text field named ``platform``, you can use
``pyarrow.compute.starts_with(indexer['platform'], 'jason')`` to match
values starting with ``jason``.

When writing an expression:

- Enclose comparisons in parentheses when combining or negating them:
  ``&``, ``|``, and ``~`` take precedence over comparison operators.
  Python's ``and``, ``or``, and ``not`` cannot be used with PyArrow
  expressions and raise ``ValueError``.
- Use values compatible with the field's Arrow type. For example, comparing
  ``pass_number`` to ``'4'`` instead of ``4`` raises
  ``pyarrow.ArrowNotImplementedError`` when calling ``query``.
  See `Limitations and considerations`_ for date fields.
- Use only the indexer's fields. A reference to another name raises
  ``pyarrow.ArrowInvalid`` when calling ``query``.
- Partition keys are fields only when the indexer records them. To
  restrict a query to particular partitions, use ``selected_partitions``
  as described in `Inspecting and selecting partitions`_.

Use :py:attr:`indexer.fields <zcollection.indexers.Indexer.fields>` to
check field names and their Arrow types. For example, ``cells.fields``
maps ``geohash`` to ``fixed_size_binary[5]``. In IPython, press Tab after
``passes['`` to complete a field name.

See :ref:`filtering by expressions <pyarrow:py-filter-expr>` in the PyArrow
user guide for more examples.


Inspecting and selecting partitions
-----------------------------------

A **fragment** associates a set of field values with a contiguous slice
of rows within a partition. To list the fragments of one partition, pass
its relative path to :py:meth:`~zcollection.indexers.Indexer.for_partition`.
:py:meth:`collection.partitions(relative=True)
<zcollection.collection.Collection.partitions>` returns these paths.

For example, consider a collection using :ref:`grouped sequence
partitioning <grouped-sequence>`. Suppose ``passes`` covers a partition
with four rows for cycle 1, with pass numbers 3, 4, 4, and 5:

.. code-block:: python

    path = 'cycle_number=1/pass_number=3'
    for (cycle, number), span in passes.for_partition(path):
        print(f'cycle {cycle}, pass {number}: rows {span.start}:{span.stop}')

.. code-block:: text

    cycle 1, pass 3: rows 0:1
    cycle 1, pass 4: rows 1:3
    cycle 1, pass 5: rows 3:4

Pass 4 occupies rows 1 and 2.

To restrict a query to specific partitions, pass their paths to
``selected_partitions``. :py:attr:`selection.partitions
<zcollection.indexers.IndexSelection.partitions>` gives the matching
fragments of each partition, by path:

.. code-block:: python

    selection = passes.query(
        passes['pass_number'] == 4, selected_partitions=[path]
    )
    fragments = selection.partitions[path]

Without an expression, ``passes.query(selected_partitions=[path])``
selects every indexed row in that partition.


Keeping an indexer up to date
-----------------------------

Reopen an existing indexer with
:py:meth:`~zcollection.indexers.Indexer.open`, using the class that
created it:

.. code-block:: python

    passes = VariableIndexer.open('passes.parquet')
    cells = GeoHashIndexer.open('cells.parquet')

The index file is stored locally by default. To use another fsspec file
system, pass ``filesystem=`` when creating or reopening the indexer.

An open indexer can answer queries and inspect partitions without access
to the collection.

After changing collection data, update each affected indexer.
:py:meth:`~zcollection.collection.Collection.insert`,
:py:meth:`~zcollection.collection.Collection.update`, and
:py:meth:`~zcollection.collection.Collection.drop_partitions` return
relative paths that you can pass to ``selected_partitions``. For example,
update only partitions written by an insertion:

.. code-block:: python

    changed = collection.insert(new_data, distributed=False)
    cells.update(collection, selected_partitions=changed, distributed=False)

An update with ``selected_partitions`` indexes those partitions again and
keeps the others. If a selected partition no longer exists, the indexer
removes it and logs a warning. Without this parameter, ``update``
rebuilds the indexer from all current partitions of the collection.

Use ``distributed=True`` to read and index partitions on Dask workers. To
display progress during :py:meth:`indexer.update()
<zcollection.indexers.Indexer.update>`, wrap the call in a
``with zcollection.progress():`` block. See :doc:`progress`.

An open indexer picks up subsequent changes to its index file. Run updates
to the same file sequentially: concurrent updates can overwrite each
other's changes.


Writing your own indexer
------------------------

Subclass :py:class:`~zcollection.indexers.Indexer` to compute your own
fields. Supply these two methods:

- :py:meth:`~zcollection.indexers.Indexer.field_types` declares the names
  and data types of the fields.
- :py:meth:`~zcollection.indexers.Indexer.extract` returns a
  :py:class:`~zcollection.indexers.Fragments` object for one partition,
  with the start (inclusive), stop (exclusive), and field values of each
  fragment.

Declare each field type as a NumPy dtype, such as
``numpy.dtype('datetime64[D]')`` or ``numpy.dtype('T')`` for
variable-length text, or as ``pyarrow.binary(width)`` for fixed-width
binary values. ``extract`` returns the values with these types.

The :py:attr:`~zcollection.indexers.Indexer.variables` attribute lists the
input variables loaded for ``extract``. Supply their names when
constructing the indexer.

For example, the following indexer groups consecutive rows by day. It
uses a one-dimensional ``time`` variable along the partitioned dimension and
assumes that every row has a valid time.
Use :py:meth:`~zcollection.indexers.Indexer.update` to build the indexer
and :py:meth:`~zcollection.indexers.Indexer.query` to select a day:

.. code-block:: python

    import datetime

    import numpy

    from zcollection.indexers import Fragments, Indexer


    class DayIndexer(Indexer):

        def field_types(self, collection):
            return {'day': numpy.dtype('datetime64[D]')}

        def extract(self, ds, *, dimension):
            days = ds['time'].values.astype('datetime64[D]')
            # A fragment starts at each row where the day changes.
            starts = numpy.flatnonzero(numpy.r_[True, days[1:] != days[:-1]])
            stops = numpy.r_[starts[1:], days.size]
            return Fragments(starts, stops, {'day': days[starts]})


    days = DayIndexer(path='days.parquet', variables=('time',))
    days.update(collection, distributed=False)
    selection = days.query(days['day'] == datetime.date(2026, 6, 12))

To add a constructor setting, declare the subclass as a dataclass and
use ``dataclasses.field`` with ``metadata={'persist': True}``. The setting
is saved with the indexer and restored by
:py:meth:`~zcollection.indexers.Indexer.open`.
See :py:class:`~zcollection.indexers.Indexer` for the requirements on
persistent settings.

You can also subclass :py:class:`~zcollection.indexers.VariableIndexer`
to filter the fragments returned by its ``extract`` method. For example,
to keep only pass fragments of at least three consecutive rows:

.. code-block:: python

    import dataclasses

    from zcollection.indexers import Fragments, VariableIndexer


    @dataclasses.dataclass
    class LongIntervalIndexer(VariableIndexer):
        min_rows: int = dataclasses.field(default=3, metadata={'persist': True})

        def extract(self, ds, *, dimension):
            fragments = super().extract(ds, dimension=dimension)
            keep = fragments.stops - fragments.starts >= self.min_rows
            fields = {
                name: values[keep] for name, values in fragments.fields.items()
            }
            return Fragments(
                fragments.starts[keep], fragments.stops[keep], fields
            )


    long_passes = LongIntervalIndexer(
        path='long-passes.parquet', variables=('cycle_number', 'pass_number')
    )
    long_passes.update(collection, distributed=False)

Fragment lengths are measured separately in each partition.

Combining GeoHash cells with other fields
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To combine geographic cells with other field values in a custom indexer,
use these functions:

- :py:func:`~zcollection.indexers.variable_fragments` groups consecutive
  rows by the values of other variables, such as the cycle and pass
  numbers.
- :py:func:`~zcollection.indexers.extract_geohash` returns the fragments
  for the GeoHash cells occupied by rows in a partition, with a field
  named ``geohash``.
- :py:func:`~zcollection.indexers.geohash_filter` builds a query expression
  matching cell codes or prefixes in a given field.

For example, consider a custom indexer that records the cycle number, the
pass number, and the cell code at precision 5, in a field named ``cell``.
With ``codes`` from `Searching an area`_, select the rows of cycle 2 in the
area:

.. code-block:: python

    from zcollection.indexers import geohash_filter

    selection = indexer.query(
        geohash_filter('cell', codes, precision=5)
        & (indexer['cycle_number'] == 2)
    )

The :doc:`GeoHash example <auto_examples/ex_geohash>` includes a complete
implementation of an indexer combining cycle and pass numbers with
GeoHash cell codes.


Limitations and considerations
------------------------------

- **Field types:** Fields support integers, booleans, dates, timestamps,
  durations, text, and binary values. Floating-point, complex, and object
  field types are not supported. Time types with a unit multiplier, such
  as ``datetime64[10s]``, are also unsupported.
- **Dates:** A ``datetime64[D]`` field uses Arrow's ``date32`` type.
  Compare it to a Python date, for example
  ``indexer['day'] == datetime.date(2026, 6, 12)``. For years 1 through
  9999, ``day.item()`` converts a day returned by ``for_partition`` to a
  Python date.
- **Days from xarray:** Converting a dataset from xarray may store a day
  variable with second precision. Its field is then a timestamp.
- **Storage:** Local index files are replaced atomically. On Windows, an
  update may raise ``PermissionError`` if a query is reading the file.
  Retry the update once the read finishes. On other file systems, a failed
  write may leave an incomplete file.
- **Existing files:** To update an existing indexer, reopen it with
  :py:meth:`~zcollection.indexers.Indexer.open`. Calling
  :py:meth:`~zcollection.indexers.Indexer.update` on a new indexer
  targeting an existing file raises ``FileExistsError``.

If reading or indexing a partition fails, ``update`` raises
:py:class:`~zcollection.PartitionErrors` and leaves the index file
unchanged. See :doc:`failures` for failure reporting.


Migrating from the previous indexing API
----------------------------------------

``zcollection.indexing`` is deprecated in favor of ``zcollection.indexers``.
Existing index files cannot be opened with the new indexers and must be
rebuilt. The main changes are:

- Replace a custom indexer that identifies cycles and passes with
  :py:class:`~zcollection.indexers.VariableIndexer` using
  ``variables=('cycle_number', 'pass_number')`` and a file path.
- Replace ``MyIndexer.create(path, collection).update(collection)`` with
  :py:meth:`VariableIndexer(...).update(collection, distributed=...)
  <zcollection.indexers.Indexer.update>`.
- Replace ``query({'pass_number': 4})`` with
  :py:meth:`query(indexer['pass_number'] == 4)
  <zcollection.indexers.Indexer.query>`.
- Replace a list of values such as ``{'cycle_number': [2, 4]}`` with
  ``indexer['cycle_number'].isin([2, 4])``, and combine conditions on
  several fields with ``&``. See `Writing query expressions`_.
- Pass the query result to :py:meth:`load(selected_rows=...)
  <zcollection.collection.Collection.load>` rather than ``load(indexer=...)``.
  Selections returned by the previous API remain accepted by
  ``selected_rows``.

The new ``query`` no longer accepts ``logical_op``, ``mask`` or
``only_partition_keys``.

Instead of passing ``logical_op``, combine conditions directly in the
query expression. For two conditions ``a`` and ``b``, use:

- ``a & b`` for ``'and'`` (the previous default).
- ``a | b`` for ``'or'``.
- ``a & ~b`` for ``'and_not'``.
- ``pyarrow.compute.xor(a, b)`` for ``'xor'``.

For example, to select all passes of cycle 2, as well as passes 4 and 5
of any other cycle:

.. code-block:: python

    # Before
    indexer.query({'cycle_number': 2, 'pass_number': [4, 5]}, logical_op='or')

    # Now
    indexer.query(
        (indexer['cycle_number'] == 2) | indexer['pass_number'].isin([4, 5])
    )

Replace ``mask`` with a condition in the query expression when filtering
indexed fields. For example, to select passes below 100 in cycle 2:

.. code-block:: python

    # Before
    mask = pyarrow.compute.less(indexer.table['pass_number'], 100)
    indexer.query({'cycle_number': 2}, mask=mask)

    # Now
    indexer.query(
        (indexer['cycle_number'] == 2) & (indexer['pass_number'] < 100)
    )

To restrict a query to particular partitions, use ``selected_partitions``.
For example, in a collection partitioned by ``day``, select pass 4 in
the partition ``day=1``:

.. code-block:: python

    # Before
    indexer.query(
        {'pass_number': 4}, mask=pyarrow.compute.equal(indexer.table['day'], 1)
    )

    # Now
    indexer.query(indexer['pass_number'] == 4, selected_partitions=['day=1'])

The new indexer does not expose ``indexer.table`` or accept precomputed
boolean masks. See `Writing query expressions`_ for the available operations.

With ``only_partition_keys=False``, the previous ``query`` returned the
partition key and the indexed values together. The new selection groups
fragments by relative partition path in :py:attr:`selection.partitions
<zcollection.indexers.IndexSelection.partitions>`. Iterate over these
fragments to retrieve the indexed values and their row slices:

.. code-block:: python

    # Before
    for key, span in indexer.query(
        {'pass_number': 4}, only_partition_keys=False
    ):
        ...  # key contains the partition key and indexed values

    # Now
    selection = indexer.query(indexer['pass_number'] == 4)
    for path, fragments in selection.partitions.items():
        for (cycle, number), span in fragments:
            ...

Iterating over the selection itself yields partition keys and row slices,
merging overlapping or adjacent slices.

For computed fields, see `Writing your own indexer`_.
