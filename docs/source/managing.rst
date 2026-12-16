Managing dimensions and variables
=================================

You can change the schema of an existing collection by adding or
removing dimensions and variables:

- :py:meth:`~zcollection.collection.Collection.add_dimension` declares a
  dimension.
- :py:meth:`~zcollection.collection.Collection.add_variable` adds a
  variable.
- :py:meth:`~zcollection.collection.Collection.drop_variable` removes a
  variable.
- :py:meth:`~zcollection.collection.Collection.drop_dimension` removes a
  dimension.

The following examples use nine daily samples divided into three segments
of three, two, and four samples.

.. jupyter-execute::

    import pathlib
    import tempfile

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
    list(collection.partitions(relative=True))


Adding a dimension
------------------

:py:meth:`~zcollection.collection.Collection.add_dimension` declares a
new dimension in the collection's schema. It does not modify any
partition.

Choose a unique name and a fixed size for the dimension. You can also
specify its chunk size; see :ref:`getting-started-schema`.

For example, declare a ``band`` dimension of size 4 with a chunk size
of 2:

.. jupyter-execute::

    collection.add_dimension(meta.Dimension('band', 4, chunks=2))
    collection.metadata.dimensions['band']


Adding a variable
-----------------

:py:meth:`~zcollection.collection.Collection.add_variable` adds a variable
to the collection's schema and creates its array in every partition.

The new variable must have a unique name and use only dimensions
declared by the collection.

Where the array is stored depends on the variable's dimensions:

- Variables spanning the partitioned dimension are stored separately
  in each partition.
- Variables without the partitioned dimension are immutable and stored
  only once, in the ``.immutable`` directory.

Add a ``quality`` variable using the new ``band`` dimension, with one
flag per sample and band and a fill value of ``-1``:

.. jupyter-execute::

    collection.add_variable(
        meta.VariableSchema(
            'quality', 'int8', dimensions=('sample', 'band'), fill_value=-1
        ),
        distributed=False,
    )
    loaded = collection.load(
        selected_variables=('quality',), delayed=False, distributed=False
    )
    loaded['quality'].shape

When a ``fill_value`` is specified, all values are initially masked.
Use :py:meth:`~zcollection.collection.Collection.update` to populate the
variable; see :doc:`updating` for details.

Without a ``fill_value``, Zarr initializes the array with the default
value for its data type: zero for numbers, ``False`` for booleans,
``NaT`` for dates and durations, and an empty string for strings.


Removing a variable
-------------------

:py:meth:`~zcollection.collection.Collection.drop_variable` removes
a variable's stored arrays and its declaration from the collection's
schema.

For example, remove the ``quality`` variable:

.. jupyter-execute::

    collection.drop_variable('quality', distributed=False)
    list(collection.metadata.variables)

Variables used by the partitioning scheme cannot be removed.


Removing a dimension
--------------------

:py:meth:`~zcollection.collection.Collection.drop_dimension` removes an
unused dimension from the collection's schema. Remove any
collection variables that use it first. The partitioned dimension cannot
be removed.

Now that ``quality`` has been removed, remove the ``band`` dimension:

.. jupyter-execute::

    collection.drop_dimension('band')
    list(collection.metadata.dimensions)

.. note::

   The check for unused dimensions covers only the collection's variables.
   If a dimension is used by a :doc:`view <auto_examples/ex_view>`, remove
   the view variables that use it before removing the dimension from the
   collection. Existing view variables remain readable and updatable after
   the dimension is removed, but new view variables cannot use it.


.. _view-variables:

Managing variables in views
---------------------------

Views also provide ``add_variable`` and ``drop_variable`` to manage
their own variables.

View variables use the dimensions declared by their reference collection.
After adding a dimension to the collection, reopen the view with
:py:func:`~zcollection.open_view` before adding a variable that uses it.

Views cannot contain immutable variables: every variable of a view
must span the partitioned dimension.

A view also cannot remove variables belonging to its reference collection,
which it references in read-only mode.


.. _variable-management-failures:

Handling variable management failures
-------------------------------------

Adding or removing a variable may fail while processing individual
partitions. The recovery behavior depends on the operation. See
:doc:`failures` for details on the failure report.

If ``add_variable`` fails
~~~~~~~~~~~~~~~~~~~~~~~~~

If a partition fails during ``add_variable``, ZCollection attempts to
remove the arrays already created and revert the schema change before
raising :py:class:`~zcollection.PartitionErrors`.

If this cleanup also fails, the variable remains declared in the schema.
The exception includes a note identifying the partitions where its
array may still exist.

In this situation, call ``drop_variable`` before reading the collection
or view. Until cleanup is complete, some partitions may be missing an
array declared by the schema.

If ``drop_variable`` fails
~~~~~~~~~~~~~~~~~~~~~~~~~~

If a partition fails during ``drop_variable``, the method raises
:py:class:`~zcollection.PartitionErrors` and leaves the variable
declared in the schema.

Call ``drop_variable`` again to remove the remaining arrays and
complete the operation.


Distributed execution
---------------------

By default, ``add_variable`` and ``drop_variable`` process each partition
in a separate Dask task. See :ref:`execution` for details on Dask
execution and ``npartitions``.

Immutable variables are added and removed in the calling process.

To display a progress bar for these operations, see :doc:`progress`.
