Indexers
========

An indexer lets you find rows by the values of one or more variables,
without reading every partition. For example, a satellite collection may
contain several passes in each partition. An indexer built from
``cycle_number`` and ``pass_number`` can locate a particular pass across
the collection.

An indexer records **keys** and their row intervals in a separate Parquet
**index file**. Each **fragment** associates a key with a contiguous slice
of rows in one partition. A query returns a selection that a collection or
view can load with ``selected_rows``. This index file is separate from the
collection's :doc:`partition index <partition_index>`, which lists its
partitions.

The indexers require PyArrow 21 or later. Install ZCollection with the
``indexers`` extra using pip, or add PyArrow to a conda installation:

.. code-block:: console

    $ pip install "zcollection[indexers]"

.. code-block:: console

    $ conda install -c conda-forge "pyarrow>=21"


Build and query an indexer
--------------------------

Use :py:class:`~zcollection.indexers.VariableIndexer` to index the values
of existing variables. Choose their names in key order and a path for the
Parquet file. Then call
:py:meth:`~zcollection.indexers.VariableIndexer.update` to build the index
file:

.. code-block:: python

    from zcollection.indexers import VariableIndexer

    indexer = VariableIndexer(
        path='passes.parquet', variables=('cycle_number', 'pass_number')
    )
    indexer.update(collection, distributed=False)

By default, the index file is stored on the local file system. Use
``filesystem=`` to specify another fsspec file system when creating or
reopening the indexer.

Each variable becomes a named **field** in a key. The expression
``indexer['pass_number']`` refers to that field in a query. To load pass 4
from every cycle, pass the result of
:py:meth:`~zcollection.indexers.VariableIndexer.query` to
:py:meth:`~zcollection.collection.Collection.load`:

.. code-block:: python

    selection = indexer.query(indexer['pass_number'] == 4)
    rows = collection.load(selected_rows=selection, distributed=False)

The loaded rows follow collection order: first by partition key, then by
row position within each partition. Rows covered by multiple fragments
are loaded only once.

Combine expressions to narrow the selection, for example to pass 4 of
cycle 2:

.. code-block:: python

    selection = indexer.query(
        (indexer['cycle_number'] == 2) & (indexer['pass_number'] == 4)
    )

Calling ``query()`` without an expression selects all indexed keys.

A view can load the same selection using
:py:meth:`view.load(selected_rows=selection, distributed=False)
<zcollection.view.View.load>`, restricted to the partitions included in
the view.


Write query expressions
-----------------------

Use ``indexer['pass_number']`` to refer to an indexed field. It returns a
PyArrow :py:class:`~pyarrow.dataset.Expression`, equivalent to
``pyarrow.compute.field('pass_number')``. Pass an expression to
:py:meth:`~zcollection.indexers.VariableIndexer.query` to select fragments
with matching key values.

You can build expressions using:

- Comparisons: ``==``, ``!=``, ``<``, ``<=``, ``>``, and ``>=``.
- ``isin()`` to match any of several values.
- ``&`` (and) and ``|`` (or) to combine conditions, and ``~`` (not) to
  negate a condition.
- Many :doc:`PyArrow compute functions <pyarrow:python/api/compute>` to
  transform or test field values.

For example, to select passes 10 to 19 of cycles 2 and 4:

.. code-block:: python

    selection = indexer.query(
        indexer['cycle_number'].isin([2, 4])
        & (indexer['pass_number'] >= 10)
        & (indexer['pass_number'] < 20)
    )

To select a range of passes spanning several cycles, for example from
cycle 2, pass 4, to cycle 6, pass 60 (both inclusive), combine conditions
for the first cycle, the intervening cycles, and the last cycle:

.. code-block:: python

    cycle = indexer['cycle_number']
    pass_number = indexer['pass_number']
    selection = indexer.query(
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
  ``pyarrow.ArrowNotImplementedError`` when calling ``query()``.
  See `Limitations and considerations`_ for date fields.
- Use only indexed fields in expressions. A reference to an unknown field
  raises ``pyarrow.ArrowInvalid`` when calling ``query()``. To restrict a
  query to particular partitions, use ``selected_partitions`` as described
  in `Inspect and select partitions`_.

Use :py:attr:`indexer.fields <zcollection.indexers.VariableIndexer.fields>`
to check field names and their Arrow types. In IPython, press Tab after
``indexer['`` to complete a field name.

See :ref:`filtering by expressions <pyarrow:py-filter-expr>` in the PyArrow
user guide for more examples.


Inspect and select partitions
-----------------------------

:py:meth:`~zcollection.indexers.VariableIndexer.for_partition` retrieves
the fragments of one partition. Pass a relative path, as returned by
:py:meth:`collection.partitions(relative=True)
<zcollection.collection.Collection.partitions>`. Each fragment provides a
key and a slice of row positions.

For example, in a separate collection using grouped sequence
partitioning, consider a partition containing the successive pass numbers
3, 4, 4, and 5 for cycle 1:

.. code-block:: python

    path = 'cycle_number=1/pass_number=3'
    for (cycle, number), span in indexer.for_partition(path):
        print(f'cycle {cycle}, pass {number}: rows {span.start}:{span.stop}')

.. code-block:: text

    cycle 1, pass 3: rows 0:1
    cycle 1, pass 4: rows 1:3
    cycle 1, pass 5: rows 3:4

Pass 4 occupies rows 1 and 2. You can also use
:py:meth:`~zcollection.indexers.VariableIndexer.query` to restrict the
search to specific partitions and inspect the matching fragments by path
in :py:attr:`selection.partitions
<zcollection.indexers.IndexSelection.partitions>`:

.. code-block:: python

    selection = indexer.query(
        indexer['pass_number'] == 4, selected_partitions=[path]
    )
    fragments = selection.partitions[path]

``indexer.query(selected_partitions=[path])`` selects all indexed keys in
that partition.


Keep the index file up to date
------------------------------

Reopen an existing index file with
:py:meth:`~zcollection.indexers.VariableIndexer.open`, using the class
that created it:

.. code-block:: python

    indexer = VariableIndexer.open('passes.parquet')

The indexer can answer queries and inspect fragments without access to the
collection.
:py:attr:`indexer.variables <zcollection.indexers.VariableIndexer.variables>`
lists the variables used to build the keys.

After changing collection data, update the index file.
:py:meth:`~zcollection.collection.Collection.insert`,
:py:meth:`~zcollection.collection.Collection.update`, and
:py:meth:`~zcollection.collection.Collection.drop_partitions` return
relative paths that you can pass to ``selected_partitions``. For example,
update only partitions written by an insertion:

.. code-block:: python

    changed = collection.insert(new_data, distributed=False)
    indexer.update(collection, selected_partitions=changed, distributed=False)

An update with ``selected_partitions`` replaces the fragments for those
paths while keeping the others. It also removes entries for selected
partitions that no longer exist, and logs a warning that lists them.
Without this parameter, ``update(collection, distributed=False)``
rebuilds the entire index file from the collection's current partitions.

Use ``distributed=True`` to extract fragments on Dask workers. To display
progress during :py:meth:`indexer.update()
<zcollection.indexers.VariableIndexer.update>`, wrap the call in a
``with zcollection.progress():`` block. See :doc:`progress`.

An open indexer sees subsequent updates to its index file. Run updates to
the same file sequentially: concurrent updates can overwrite each other's
changes.

Index multiple values per row
-----------------------------

A two-dimensional variable can associate a row with several keys. The
:doc:`station example <auto_examples/ex_indexing>` uses a collection in
which each measurement records two station codes:

.. code-block:: text

    measurement_id    station
    100               10, 10
    101               10, 20
    102               20, 20
    103               30, 30

Measurement 101 belongs to both stations 10 and 20. Build an indexer for
``station`` using :py:meth:`~zcollection.indexers.VariableIndexer.update`,
then use :py:meth:`~zcollection.indexers.VariableIndexer.query` and
:py:meth:`~zcollection.collection.Collection.load` to retrieve measurements
for station 10, station 20, and either station, respectively:

.. code-block:: python

    indexer = VariableIndexer(path='stations.parquet', variables=('station',))
    indexer.update(collection, distributed=False)
    for expression in (
        indexer['station'] == 10,
        indexer['station'] == 20,
        indexer['station'].isin([10, 20]),
    ):
        selection = indexer.query(expression)
        rows = collection.load(selected_rows=selection, distributed=False)
        print(rows['measurement_id'].values)

.. code-block:: text

    [100 101]
    [101 102]
    [100 101 102]

The last query matches measurement 101 through both station codes.
``load()`` returns the full row only once, including both station values.

If a key uses several two-dimensional variables, they must share the same
additional dimension. Their values are paired at corresponding positions,
and each one-dimensional variable contributes its row value to every pair.
Only complete keys are indexed. A fill value or NaT in a one-dimensional
variable excludes its row; in a two-dimensional variable, it excludes the
corresponding position.

Write your own indexer
----------------------

To index values computed from the data, subclass
:py:class:`~zcollection.indexers.Indexer` and implement two methods:

- :py:meth:`~zcollection.indexers.Indexer.key_schema` declares the names
  and data types of the key fields.
- :py:meth:`~zcollection.indexers.Indexer.extract` returns a
  :py:class:`~zcollection.indexers.Fragments` object for one partition,
  with the start (inclusive), stop (exclusive), and key of each fragment.

Use ``variables`` to specify which input variables are loaded for
``extract()``. For example, given a collection with a one-dimensional
``time`` variable along the row dimension, the following indexer groups
consecutive rows by day. It assumes that every row has a defined time.
Use :py:meth:`~zcollection.indexers.Indexer.update` to build the index file
and :py:meth:`~zcollection.indexers.Indexer.query` to select a day:

.. code-block:: python

    import datetime

    import numpy

    from zcollection.indexers import Fragments, Indexer


    class DayIndexer(Indexer):

        def key_schema(self, collection):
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

For a variable-length text field, declare ``numpy.dtype('T')`` in
``key_schema()`` and return the values with ``dtype='T'``.

To add a constructor setting, declare the subclass as a dataclass and
mark the setting with ``metadata={'persist': True}``. The setting is saved
in the index file and restored by
:py:meth:`~zcollection.indexers.Indexer.open`.
See :py:class:`~zcollection.indexers.Indexer` for the requirements on
persistent settings.

You can also subclass :py:class:`~zcollection.indexers.VariableIndexer`
to filter the fragments returned by its ``extract()`` method. For example,
to keep only pass fragments of at least three consecutive rows:

.. code-block:: python

    import dataclasses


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

Limitations and considerations
------------------------------

- **Key types:** Keys support integers, booleans, dates, timestamps,
  durations, text, and binary values. Floating-point, complex, and object
  key types are not supported. Time types with a unit multiplier, such as
  ``datetime64[10s]``, are also unsupported.
- **Dates:** A field based on ``datetime64[D]`` uses Arrow's ``date32``
  type. Compare it to a Python date, for example
  ``indexer['day'] == datetime.date(2026, 6, 12)``. A day returned by
  ``for_partition()`` can be converted with ``day.item()`` for years 1
  through 9999. Be aware that conversion from xarray may change a day
  variable to seconds, in which case its key is a timestamp.
- **Storage:** Local index files are replaced atomically. On Windows, an
  update may raise ``PermissionError`` if a query is reading the file.
  Retry the update once the read finishes. On other file systems, a failed
  write may leave an incomplete file.
- **Existing files:** To update an existing index file, reopen it with
  :py:meth:`~zcollection.indexers.VariableIndexer.open`. Calling
  :py:meth:`~zcollection.indexers.VariableIndexer.update` on a new indexer
  targeting an existing file raises ``FileExistsError``.

If fragment extraction fails for a partition, ``update()`` raises
:py:class:`~zcollection.PartitionErrors` and leaves the previous index
file unchanged. See :doc:`failures` for failure reporting.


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
  <zcollection.indexers.VariableIndexer.update>`.
- Replace ``query({'pass_number': 4})`` with
  :py:meth:`query(indexer['pass_number'] == 4)
  <zcollection.indexers.VariableIndexer.query>`.
- Replace a list of values such as ``{'cycle_number': [2, 4]}`` with
  ``indexer['cycle_number'].isin([2, 4])``, and combine conditions on
  several fields with ``&``. See `Write query expressions`_.
- Pass the query result to :py:meth:`load(selected_rows=...)
  <zcollection.collection.Collection.load>` rather than ``load(indexer=...)``.
  Selections returned by the previous API remain accepted by
  ``selected_rows``.

The new ``query()`` no longer accepts ``logical_op``, ``mask`` or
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
boolean masks. See `Write query expressions`_ for the available operations.

With ``only_partition_keys=False``, the previous ``query()`` returned the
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

For computed keys, see `Write your own indexer`_.
