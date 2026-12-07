Displaying progress bars
========================

Use :py:func:`zcollection.progress` to display progress bars when working
with collections, views, and indexers, including during migration. Wrap
the calls in a ``with zcollection.progress():`` block to enable the display.
Each supported operation displays a separate bar. Progress bars work both
with Dask and with ``distributed=False``.

Installation
------------

Progress reporting requires the optional ``tqdm`` dependency. Install it
with pip::

    $ pip install 'zcollection[progress]'

Or, if you use conda::

    $ conda install -c conda-forge tqdm

Example
-------

Create a collection with five partitions, insert the dataset, and double
the values of the ``signal`` variable. Both the insertion and the update
will display a progress bar.

.. jupyter-execute::

    import pathlib
    import tempfile

    import numpy

    import zcollection

    data = zcollection.Dataset(
        [
            zcollection.Array(
                'segment', numpy.repeat(numpy.arange(1, 6), 4), ('sample',)
            ),
            zcollection.Array('signal', numpy.arange(20.0), ('sample',)),
        ],
        delayed=False,
    )
    collection = zcollection.create_collection(
        'segment',
        data,
        zcollection.partitioning.Sequence(('segment',)),
        str(pathlib.Path(tempfile.mkdtemp()) / 'collection'),
    )


    def double(zds, *args, **kwargs):
        return {'signal': zds['signal'].values * 2}


    with zcollection.progress():
        collection.insert(data, distributed=False)
        collection.update(double, distributed=False)

The bars appear as text in a terminal and as widgets in a notebook when
ipywidgets is available. The display is selected automatically by tqdm.

Supported operations
--------------------

Progress bars are available for the following operations:

- Collections: ``insert``, ``update``, ``update_from``, ``drop_partitions``,
  ``add_variable``, ``drop_variable``, ``copy``, and ``validate_partitions``.
- Views: ``create_view``, ``sync``, ``update``, ``update_from``,
  ``add_variable``, ``drop_variable``, ``is_synced``, and
  ``validate_partitions`` (including partition repair).
- Indexers: ``update``.
- Migration: ``migrate``, ``check``, ``prune``, ``migrate_view``,
  ``check_view``, and ``prune_view``.

Reading and mapping operations (``load``, ``read_partition``, ``map``, and
``map_overlap``) do not display a progress bar.

What the bar counts
-------------------

The total is the number of selected partitions. The bar advances for each
partition result, including skipped and failed partitions. A failure also
increments the failure count shown next to the bar, for example
``❌ 1 failed``.

- An operation with no selected partitions displays no bar.
- With ``stop_on_error=True``, the bar may stop before reaching its total.
  Partitions already submitted to Dask are counted as they finish.
- If the progress display fails, the operation continues without further
  progress updates.

For details on handling partition failures, see :doc:`failures`.
