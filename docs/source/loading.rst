Loading data
============

:py:meth:`~zcollection.collection.Collection.load` reads the selected
data from a collection into a single
:py:class:`~zcollection.dataset.Dataset`. By default, all partitions and
variables are selected. Data from the partitions are concatenated along
the partitioned dimension, and immutable variables are included once.

The following examples use nine daily samples divided into three segments
of three, two, and four samples. The ``lon`` variable does not span the
partitioned dimension and is stored once as an immutable variable.

.. jupyter-execute::

    import pathlib
    import tempfile

    import fsspec
    import numpy

    import zcollection
    from zcollection import meta

    root = pathlib.Path(tempfile.mkdtemp())
    origin = numpy.datetime64('2026-01-01', 'D')
    data = zcollection.Dataset(
        [
            zcollection.Array(
                'time',
                origin + numpy.arange(9).astype('timedelta64[D]'),
                ('sample',),
            ),
            zcollection.Array(
                'segment', numpy.repeat([1, 2, 3], [3, 2, 4]), ('sample',)
            ),
            zcollection.Array(
                'signal', numpy.arange(9, dtype='float64') ** 2, ('sample',)
            ),
            zcollection.Array('lon', numpy.array([10.0, 20.0]), ('pixel',)),
        ],
        delayed=False,
    )
    collection = zcollection.create_collection(
        'time',
        data,
        zcollection.partitioning.Sequence(('segment',)),
        str(root / 'collection'),
    )
    collection.insert(data, distributed=False)

The examples use ``distributed=False`` to run without a Dask cluster.
See `Execution with and without a Dask cluster`_ for the execution
options of ``load``.

Loading the whole collection returns the nine samples and the two values
of ``lon``:

.. jupyter-execute::

    loaded = collection.load(distributed=False)
    print(loaded['segment'].values)
    print(loaded['lon'].values)


.. _selecting-partitions:

Selecting partitions
--------------------

Two parameters select the partitions to read:

- ``filters`` selects partitions by their keys, using an expression or a
  function.
- ``selected_partitions`` selects partitions by their paths, relative to
  the collection.

An expression uses the keys defined by the partitioning scheme. For
example, load segments 2 and 3:

.. jupyter-execute::

    loaded = collection.load(filters='segment >= 2', distributed=False)
    loaded['segment'].values

A function receives the partition keys as a dictionary and returns
``True`` for each partition to read. For example, select odd-numbered
segments:

.. jupyter-execute::

    loaded = collection.load(
        filters=lambda keys: keys['segment'] % 2 == 1, distributed=False
    )
    loaded['segment'].values

``selected_partitions`` reads the listed partitions. The rows follow
collection order, whatever the order of the paths:

.. jupyter-execute::

    loaded = collection.load(
        selected_partitions=['segment=3', 'segment=1'], distributed=False
    )
    loaded['segment'].values

When both parameters are given, only the partitions matching both are
read:

.. jupyter-execute::

    loaded = collection.load(
        filters='segment >= 2',
        selected_partitions=['segment=1', 'segment=3'],
        distributed=False,
    )
    loaded['segment'].values

If ``filters`` or ``selected_partitions`` selects no partition, ``load``
returns ``None``:

.. jupyter-execute::

    print(collection.load(filters='segment == 9', distributed=False))

The keys available in ``filters`` depend on the partitioning scheme; see
:ref:`selecting-partitions-by-key`.


Selecting variables
-------------------

Use ``selected_variables`` to read only the named variables, including
any immutable variables you want to load. To read a single variable,
pass its name as a string:

.. jupyter-execute::

    loaded = collection.load(selected_variables='signal', distributed=False)
    list(loaded.variables)

To read several variables, pass their names as a sequence. For example,
load ``time`` and the immutable variable ``lon``:

.. jupyter-execute::

    loaded = collection.load(
        selected_variables=('time', 'lon'), distributed=False
    )
    list(loaded.variables)


Selecting rows
--------------

An indexer selects rows within partitions by the values of their
variables. ``load`` receives this selection through ``selected_rows``.
See :doc:`indexers`.


Choosing NumPy or Dask arrays
-----------------------------

The ``delayed`` parameter controls when the data is read and which type
of array is returned:

- ``delayed=False`` reads the values immediately into NumPy arrays.
- ``delayed=True`` returns Dask arrays, whose values are read when a
  computation requires them.

By default (``delayed=None``), ``delayed`` follows ``distributed``:
Dask arrays with ``distributed=True``, NumPy arrays with
``distributed=False``.

Dask arrays do not require a Dask cluster. The following example loads
a dataset lazily and accesses the Dask array of ``signal`` through its
``.array`` property:

.. jupyter-execute::

    loaded = collection.load(delayed=True, distributed=False)
    loaded['signal'].array

Accessing ``.values`` computes the Dask array and returns a NumPy array:

.. jupyter-execute::

    loaded['signal'].values

With ``delayed=False``, the selected data must fit in memory. With
``delayed=True``, memory use depends on the computation. Accessing
``.values`` requires the entire variable to fit in memory.

Chunk sizes in Dask arrays
~~~~~~~~~~~~~~~~~~~~~~~~~~

When loading whole partitions as Dask arrays, the Dask chunks follow
the stored Zarr chunks. Each Dask chunk lies within a single partition.

For example, the following collection stores the same data in chunks of
two samples:

.. jupyter-execute::

    schema = meta.DatasetSchema(
        dimensions=(
            meta.Dimension('sample', -1, chunks=2),
            meta.Dimension('pixel', 2),
        ),
        variables=tuple(data.metadata().variables.values()),
    )
    chunked = zcollection.Collection(
        'time',
        schema,
        zcollection.partitioning.Sequence(('segment',)),
        str(root / 'chunked'),
        mode='w',
    )
    chunked.insert(data, distributed=False)
    chunked.load(delayed=True, distributed=False)['signal'].array.chunks

The result, ``((2, 1, 2, 2, 2),)``, gives the chunk lengths along the
``sample`` dimension. The first two chunks (2, 1) come from segment 1,
the next chunk (2) from segment 2, and the last two chunks (2, 2) from
segment 3.

The chunk size is part of the schema; see :ref:`getting-started-schema`.


Execution with and without a Dask cluster
-----------------------------------------

The ``distributed`` parameter controls where and how the partitions are
opened:

- ``distributed=True`` (the default) opens the partitions in parallel
  using a Dask client.
- ``distributed=False`` opens them one after the other in the calling
  process.

See :ref:`execution` for the choice of Dask client.

You can set ``delayed`` and ``distributed`` independently:

- With ``delayed=True``, ``load`` opens the arrays without reading their
  values. Computing the returned Dask arrays is a separate step.
- With ``delayed=False`` and ``distributed=True``, the workers read the
  values and transfer them to the calling process.


Working with the loaded dataset
-------------------------------

:py:meth:`~zcollection.dataset.Dataset.to_xarray` converts the loaded
dataset to an :py:class:`xarray.Dataset`. Dask arrays remain Dask arrays.

.. jupyter-execute::

    collection.load(distributed=False).to_xarray()

By default, the conversion applies CF decoding. For example, an integer
variable with a fill value can become a floating-point variable with
missing values represented as ``NaN``. Use
``to_xarray(mask_and_scale=False)`` to disable CF masking and scaling.

See :py:class:`~zcollection.dataset.Dataset` for the other operations
available on the loaded dataset.


Loading data from a view
------------------------

:py:meth:`View.load <zcollection.view.View.load>` reads data from a
view. By default, the returned dataset includes the variables of the
reference collection and those of the view. Only the partitions included
in the view are read.

The same selection and execution parameters apply. Partition paths are
relative to the view, and ``selected_variables`` accepts names from both
the view and the reference collection.

For example, create a view with a ``doubled`` variable, then load it
along with ``signal`` from the reference collection:

.. jupyter-execute::

    fs = fsspec.filesystem('file')
    view = zcollection.create_view(
        str(root / 'view'),
        zcollection.ViewReference(str(root / 'collection'), fs),
        filesystem=fs,
        distributed=False,
    )
    view.add_variable(
        meta.VariableSchema('doubled', 'float64', dimensions=('sample',)),
        distributed=False,
    )
    view.update(
        lambda ds: {'doubled': ds['signal'].values * 2},
        variables=('doubled',),
        delayed=False,
        distributed=False,
    )

    loaded = view.load(
        selected_variables=('signal', 'doubled'), distributed=False
    )
    print(loaded['signal'].values)
    print(loaded['doubled'].values)

To read a new partition of the reference collection through the view,
first synchronize the view with
:py:meth:`View.sync <zcollection.view.View.sync>` to include that
partition. See :doc:`auto_examples/ex_view` for a complete example.
