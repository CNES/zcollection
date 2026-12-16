Removing partitions
===================

:py:meth:`~zcollection.collection.Collection.drop_partitions` removes
entire partitions and their data from a collection. The collection's
configuration and immutable variables are preserved.

Calling ``drop_partitions`` without ``filters``, ``selected_partitions``
or ``timedelta`` removes all partitions.

The following examples use nine daily samples divided into three segments
of three, two, and four samples.

.. jupyter-execute::

    import pathlib
    import tempfile

    import numpy

    import zcollection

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


Selecting partitions to remove
------------------------------

The following criteria can be combined:

- ``filters`` selects partitions based on their partition keys.
- ``selected_partitions`` selects partitions by their paths, relative to
  the collection. An empty iterable selects no partitions.
- ``timedelta`` selects partitions older than the specified duration,
  based on timestamps reported by the file system.

Partitions must match all supplied criteria. See
:ref:`selecting-partitions` for examples.

For example, to remove the partition for segment 2, use
:py:meth:`~zcollection.collection.Collection.partition_path` to build
its path from the partition key values:

.. jupyter-execute::

    path = collection.partition_path((2,))
    collection.drop_partitions(selected_partitions=[path], distributed=False)

The remaining partitions can be listed with:

.. jupyter-execute::

    list(collection.partitions(relative=True))

The method returns the paths of the removed partitions, relative to the
collection. Partitions listed in the :doc:`partition index <partition_index>`
but missing from storage are excluded from the returned paths.

To retry a failed ``drop_partitions`` operation, see
`Handling partition removal failures`_.


File system timestamps
~~~~~~~~~~~~~~~~~~~~~~

The ``timedelta`` parameter uses the creation time reported by the
file system for each selected partition directory.

- **S3:** Creation timestamps are not available, so using ``timedelta``
  raises ``NotImplementedError``.
- **Local file systems on Linux:** The reported timestamp reflects the
  last change to the partition directory rather than its actual
  creation time. Inserting data into a partition, for example, resets
  its age.
- **fsspec in-memory file system (``memory://``):** Partition directories
  have no timestamps, so using ``timedelta`` raises ``FileNotFoundError``.


.. _removal-failures:

Handling partition removal failures
-----------------------------------

If one or more partitions fail, ``drop_partitions`` raises
:py:class:`~zcollection.PartitionErrors`. See :doc:`failures` for details
on the failure report.

To retry ``drop_partitions``, pass only the paths from ``failed`` and
``not_attempted`` to ``selected_partitions``, without ``filters`` or
``timedelta``. This limits the retry to those partitions.

A retry with the same ``timedelta`` can select a different set of
partitions. Additional partitions may have become old enough. On a
local file system under Linux, partially removing a partition can also
reset the timestamp used to determine its age (see
`File system timestamps`_).


Distributed execution
---------------------

By default, ``drop_partitions`` removes each partition in a separate
Dask task. See :ref:`execution` for details on Dask execution and
``npartitions``.

To display a progress bar for this operation, see :doc:`progress`.
