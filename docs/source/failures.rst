Handling failures
=================

ZCollection processes partitions independently for operations such as
:py:meth:`~zcollection.collection.Collection.insert`,
:py:meth:`~zcollection.collection.Collection.update`,
:py:meth:`~zcollection.collection.Collection.update_from`,
:py:meth:`~zcollection.collection.Collection.add_variable`,
:py:meth:`~zcollection.collection.Collection.drop_variable`,
:py:meth:`~zcollection.collection.Collection.drop_partitions`,
:py:meth:`~zcollection.collection.Collection.validate_partitions`, and
:py:meth:`~zcollection.collection.Collection.copy`.

If one or more partitions fail, the operation raises
:py:class:`~zcollection.PartitionErrors`. This exception reports which
partitions completed, which failed and why, and which were not attempted.

The same behavior applies to the ``update``, ``update_from``,
``add_variable``, ``drop_variable``, ``sync``, ``is_synced``, and
``validate_partitions`` methods of views, as well as
:py:func:`~zcollection.create_view` when creating a view's partitions.

``add_variable`` and ``drop_variable`` handle immutable variables in the
calling process. In ``PartitionErrors``, these variables are identified
by ``.immutable``.

The following examples use nine daily samples divided into three segments
of three, two, and four samples. The function used in these examples
deliberately fails on segment 2.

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
    collection.add_variable(
        meta.VariableSchema('doubled', 'float64', dimensions=('sample',)),
        distributed=False,
    )


    def double(ds):
        if ds['segment'].values[0] == 2:
            raise ValueError('segment 2 cannot be doubled')
        return {'doubled': ds['signal'].values * 2}


Reading the failure report
--------------------------

By setting ``stop_on_error=False``, an operation attempts every partition,
even if some fail.

In the following example, segment 2 raises an error while segments 1
and 3 are updated successfully. The operation then raises
``PartitionErrors``.

.. jupyter-execute::

    try:
        collection.update(
            double,
            variables=('doubled',),
            delayed=False,
            distributed=False,
            stop_on_error=False,
        )
    except zcollection.PartitionErrors as err:
        report = err

    print('completed:', report.completed)
    print('failed:', list(report.failed))
    print('not attempted:', report.not_attempted)

The exception provides three attributes containing partition paths
relative to the collection:

- ``completed`` lists the partitions that completed successfully.
- ``failed`` maps each failed partition to its error traceback, as text.
- ``not_attempted`` lists the partitions that were not processed.

The last line of each traceback contains the error type and message:

.. jupyter-execute::

    report.failed['segment=2'].splitlines()[-1]

The ``PartitionErrors`` message includes the names of up to ten failed
partitions, the number of additional failures, and the traceback of the
first failed partition in collection order, regardless of the order in
which tasks finish.

The original exception objects are not returned to the caller.

Some operations give ``completed`` a specific meaning:

- After a failed ``View.is_synced``, it lists partitions found out of sync.
- After a failed ``validate_partitions`` check, it lists invalid
  partitions found during the check. None of these partitions is repaired.
- After a failed ``add_variable``, it lists the partitions that received
  the array before the cleanup attempt.

``update``, ``copy``, ``add_variable``, ``drop_variable``, and
``drop_partitions`` skip partitions missing from storage. Skipped
partitions are not included in the ``completed``, ``failed``, or
``not_attempted`` attributes of ``PartitionErrors``.

Missing paths specified in ``selected_partitions`` are reported in
warning log messages. For other missing partitions listed in the index,
``update`` and ``copy`` log warnings, while the remaining operations
skip them silently.


Stopping on the first failure
-----------------------------

By default, ``stop_on_error=True`` prevents new partitions from being
submitted after the first failure.

With ``distributed=False``, partitions are processed sequentially.
In this example, segment 2 fails, so segment 3 is never attempted:

.. jupyter-execute::

    try:
        collection.update(
            double, variables=('doubled',), delayed=False, distributed=False
        )
    except zcollection.PartitionErrors as err:
        report = err

    print('completed:', report.completed)
    print('failed:', list(report.failed))
    print('not attempted:', report.not_attempted)

With ``distributed=True``, up to ``npartitions`` tasks can be in
progress at once. Tasks already submitted when the first failure
occurs are allowed to finish.

Consequently, some partitions following the failed one may already
have been written, even with ``stop_on_error=True``.


.. _errors-before-processing:

Errors raised before processing partitions
------------------------------------------

Not every error is reported through ``PartitionErrors``.

Errors detected before partition processing begins are raised directly.
For example, ``ValueError`` is raised when:

- An input dataset does not match the collection.
- ``npartitions`` is less than 1.
- ``update_from`` cannot find a required partition.
- ``copy`` targets a non-empty location.

For example, an invalid ``npartitions`` value raises ``ValueError``
directly:

.. jupyter-execute::

    try:
        collection.update(
            double, variables=('doubled',), npartitions=0, distributed=False
        )
    except ValueError as err:
        print(err)


What happens after a failure
----------------------------

This section describes the state left in storage after a failure or an
interruption.

Locks
~~~~~

When a collection or view has a synchronizer, such as
:py:class:`~zcollection.sync.ProcessSync`, write operations hold its
lock while processing partitions.

The lock is released once the submitted work has finished, including
after a failure.

With ``distributed=True``, an interruption such as :kbd:`Ctrl-C`
waits for already submitted tasks to finish before releasing the lock.

A second interruption during that wait releases the lock immediately,
even if some tasks are still writing.

With ``distributed=False``, an interruption stops the partition
currently being processed.

See `Recovering a failed copy`_ for the synchronizer used by ``copy``.

Partition index
~~~~~~~~~~~~~~~

If ``insert``, ``drop_partitions``, ``copy``, ``View.sync``, or
``create_view`` stops because of an error or interruption, the
partitions listed afterwards are those present in storage.

This includes partitions that may have been left partially written
or partially removed.

For ``copy``, this refers to the partitions of the new collection.

To find these partitions, see :ref:`validating-partitions`.

Lost Dask workers
~~~~~~~~~~~~~~~~~

If a Dask worker is lost, Dask can retry its task on another worker,
up to the limit set by ``distributed.scheduler.allowed-failures``.

A partition may therefore be processed more than once. Its task is
reported as failed when worker losses exceed the configured limit.

If a worker is lost while writing, the partition may be left in an
unknown state.

Use ``validate_partitions`` to identify partitions that can no longer be
read. See :ref:`validating-partitions`.


.. _failures-retry:

Retrying failed operations
--------------------------

Once the cause of a failure has been resolved, operations that accept
``selected_partitions`` can be retried on the partitions listed in
``failed`` and ``not_attempted``.

Before retrying, check the recovery instructions for the operation:

- ``update`` and ``update_from``: :ref:`update-failures`.
- ``insert``: :ref:`insertion-failures`.
- ``drop_partitions``: :ref:`removal-failures`.
- ``add_variable`` and ``drop_variable``:
  :ref:`variable-management-failures`.

For example, after fixing the function that failed on segment 2:

.. jupyter-execute::

    def double(ds):
        return {'doubled': ds['signal'].values * 2}


    collection.update(
        double,
        variables=('doubled',),
        delayed=False,
        distributed=False,
        selected_partitions=[*report.failed, *report.not_attempted],
    )

Recovering a failed copy
~~~~~~~~~~~~~~~~~~~~~~~~

``copy`` cannot write to a non-empty location. To retry a failed copy,
remove the partial copy if one was created, or choose another empty
location.

The ``copy`` operation only acquires the lock provided through its
``synchronizer`` parameter. This synchronizer is also assigned to the
new collection.

Recovering views
~~~~~~~~~~~~~~~~

To retry ``View.sync``, call it again with the same ``filters``.
Partitions already synchronized are skipped.

After an interruption, first call ``validate_partitions(fix=True)``
to repair invalid partitions. Rebuilding a partition resets the view's
variables in that partition to their initial values, as after
``add_variable``. See :ref:`validating-partitions` for details.

The ``.checksum`` array records the axis values of the reference
partition from which a view partition was written. A partition without
this array is invalid.

``View.is_synced`` raises ``PartitionErrors`` when it cannot check
a partition.

If ``create_view`` fails, the new view remains with the partitions
that were successfully created.

To recover it:

1. Open the view using :py:func:`~zcollection.open_view`.
2. Call ``validate_partitions(fix=True)`` to repair partitions left
   partially written.
3. Call ``sync(filters=view.filters)`` to synchronize the remaining
   partitions.

Without ``filters``, ``sync()`` synchronizes every partition of the
reference collection.
