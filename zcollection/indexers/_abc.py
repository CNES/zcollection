# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Build and query index files for collection rows."""
from __future__ import annotations

from typing import TYPE_CHECKING, Self, cast
import abc
import copy
import dataclasses
import functools
import inspect
import json
import pathlib
import posixpath
import types

import fsspec.implementations.local
import numpy
import pyarrow
import pyarrow.compute

from .. import dask_utils, execution, fs_utils, storage
from .._utils import string_tuple_or_none
from ._fragments import (
    Fragments,
    IndexSelection,
    _variable_names,
    partition_axis,
)
from ._parquet import (
    ArrowPartitionIndex,
    _FieldType,
    _fragment_batch,
    _resolve_field_types,
    write_index,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from ..collection import Collection
    from ..dataset import Dataset


@dataclasses.dataclass
class Indexer(abc.ABC):
    """Base class for indexing collection rows in a Parquet file.

    Subclasses implement ``extract()``. The input variables are read from
    each partition and passed to that method in a dataset. Additional
    settings must use ``dataclasses.field`` with
    ``metadata={'persist': True}`` to be saved with the indexer and restored
    by ``open()``.

    Persistent settings must be JSON-serializable, and dictionary keys must
    be strings. JSON arrays, including serialized tuples, are passed to the
    constructor as Python lists when reopening an indexer or creating one on
    a Dask worker. If a setting requires a tuple, convert it in
    ``__post_init__()`` before calling ``super().__post_init__()``.

    Equality compares persistent settings and indexed content, not file paths.
    Comparing content may read both index files in full.

    Args:
        variables: Names of the input variables. The sequence must be
            nonempty and contain no duplicates.
        path: Path of the index file.
        filesystem: File system storing the index file. Defaults to the
            local file system.

    Raises:
        TypeError: If ``variables`` is a string or a constructor setting
            has not been marked for persistence.
        ValueError: If ``variables`` is empty or contains duplicate names.
    """

    variables: Sequence[str] = dataclasses.field(metadata={'persist': True})
    path: str | pathlib.Path = dataclasses.field(kw_only=True, compare=False)
    filesystem: fsspec.AbstractFileSystem | str | None = dataclasses.field(
        default=None, kw_only=True, compare=False, repr=False)
    _config: dict = dataclasses.field(init=False, repr=False, compare=False)
    _index: ArrowPartitionIndex | None = dataclasses.field(default=None,
                                                           init=False,
                                                           repr=False)

    def __post_init__(self) -> None:
        """Resolve storage, validate variables and record settings."""
        self.filesystem = fs_utils.get_fs(self.filesystem)
        self.path = fs_utils.normalize_path(self.filesystem, str(self.path))
        self.variables = _variable_names(self.variables)
        self._config = self._configuration()

    @classmethod
    def open(
            cls,
            path: str | pathlib.Path,
            *,
            filesystem: fsspec.AbstractFileSystem | str | None = None) -> Self:
        """Open an existing indexer with the class that created it.

        Queries and partition lookups do not require access to the collection.

        Args:
            path: Path of the index file.
            filesystem: File system storing the index file. Defaults to the
                local file system.

        Returns:
            Indexer with its stored settings, ready for queries.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file lacks the required indexer metadata or was
                created by another indexer class.
        """
        fs = fs_utils.get_fs(filesystem)
        reader = ArrowPartitionIndex.open(
            fs_utils.normalize_path(fs, str(path)), cls.__qualname__, fs)
        kwargs = reader.config.copy()
        if filesystem is not None:
            kwargs['filesystem'] = fs
        result = cls(path=path, **kwargs)
        result._index = reader
        return result

    @property
    def dimension(self) -> str | None:
        """Return the row dimension, or ``None`` until built or opened."""
        return self._index.dimension if self._index is not None else None

    @property
    def fields(self) -> Mapping[str, pyarrow.DataType]:
        """Return field names mapped to Arrow types, in declaration order.

        The read-only mapping is empty until the indexer is built or opened.
        """
        if self._index is None:
            return types.MappingProxyType({})
        return types.MappingProxyType({
            name: key.arrow_type
            for name, key in self._index.schema.items()
        })

    def update(self,
               collection: Collection,
               *,
               distributed: bool = True,
               selected_partitions: Iterable[str] | None = None) -> None:
        """Build or update the indexer from a collection.

        Without a selection, rebuild the indexer from all current partitions.
        With ``selected_partitions``, index those partitions again and keep the
        others. Selected partitions that no longer exist are removed from the
        indexer.

        Run updates to the same index file in sequence. If a partition fails,
        the index file remains unchanged.

        Args:
            collection: Collection supplying the rows to index.
            distributed: Whether to read and index partitions on Dask workers.
                If ``False``, process partitions in the calling process.
                Defaults to ``True``.
            selected_partitions: Relative partition paths to update, or
                ``None`` to rebuild the indexer. Defaults to ``None``.

        Raises:
            FileExistsError: If a new indexer targets an existing file.
            ValueError: If an input variable is missing from the collection or
                has incompatible dimensions, ``field_types()`` returns no
                fields, or the collection is incompatible with the indexer.
            TypeError: If a field has an unsupported data type.
            PartitionErrors: If reading or indexing a partition fails.
        """
        self._check_input_variables(collection)
        previous = self._open_for_update()
        # Fragment bounds refer to the collection's row dimension.
        for name in self.variables:
            partition_axis(name,
                           collection.metadata.variables[name].dimensions,
                           collection.dimension)
        schema = _resolve_field_types(self.field_types(collection))
        layout = collection.partitioning
        if previous is not None:
            previous.check_compatibility(schema, collection.dimension, layout)
        updated = self._index_partitions(collection, selected_partitions,
                                         schema, distributed)
        merge_from = previous if selected_partitions is not None else None
        if merge_from is not None and not updated:
            return
        state = {
            'class': type(self).__qualname__,
            'config': self._config,
            'dimension': collection.dimension,
        }
        self._index = write_index(
            str(self.path), cast('fsspec.AbstractFileSystem', self.filesystem),
            state, layout, schema, updated, merge_from)

    def query(
        self,
        where: pyarrow.compute.Expression | None = None,
        *,
        selected_partitions: Iterable[str] | None = None,
    ) -> IndexSelection:
        """Select rows by field values and partition.

        Args:
            where: PyArrow expression on the fields. ``None`` selects all
                indexed rows. Defaults to ``None``.
            selected_partitions: Relative paths of the partitions to search, or
                ``None`` for all partitions. Defaults to ``None``.

        Returns:
            :class:`~zcollection.indexers.IndexSelection` identifying the
            matching rows, grouped by relative partition path. Pass it to
            ``collection.load(selected_rows=selection)`` or
            ``view.load(selected_rows=selection)`` to read them.

        Raises:
            ValueError: If the indexer has not been built or opened.
            pyarrow.ArrowInvalid: If the expression refers to an unknown field.
        """
        if where is None:
            where = pyarrow.compute.scalar(True)
        return self._current_reader().query(
            where, selected_partitions=selected_partitions)

    def for_partition(self, path: str) -> Fragments:
        """Return the fragments for a relative partition path.

        Args:
            path: Partition path relative to the collection.

        Returns:
            The :class:`~zcollection.indexers.Fragments` for that partition,
            in row order. The result is empty if the partition has no fragments.

        Raises:
            ValueError: If the indexer has not been built or opened, the path
                is malformed, or a partition key is out of range.
        """
        return self._current_reader().for_partition(path)

    def check_compatible(self, collection: Collection) -> None:
        """Check whether a collection is compatible with the indexer.

        Compare the row dimension, partitioning scheme, field names, order,
        and data types.

        Args:
            collection: Collection to check.

        Raises:
            ValueError: If the indexer has not been built or opened, the
                collection lacks an input variable, or the collection differs
                in any of the checked properties.
        """
        reader = self._current_reader()
        self._check_input_variables(collection)
        schema = _resolve_field_types(self.field_types(collection))
        reader.check_compatibility(schema, collection.dimension,
                                   collection.partitioning)

    def field_types(
            self, collection: Collection
    ) -> dict[str, numpy.dtype | pyarrow.DataType]:
        """Return the field names and types for a collection.

        By default, the fields are the input variables, in ``variables``
        order, with their NumPy data types. Override this method when
        ``extract()`` returns different fields or types. Supported types
        are integers, booleans, dates, timestamps, durations, text,
        and binary values. Use ``pyarrow.binary(width)`` for fixed-width
        binary values.

        Args:
            collection: Collection containing the input variables.

        Returns:
            Mapping of field names to their types, in declaration order.
        """
        return {
            name: collection.metadata.variables[name].dtype
            for name in self.variables
        }

    @abc.abstractmethod
    def extract(self, ds: Dataset, *, dimension: str) -> Fragments:
        """Extract the fragments of one partition.

        Implement this method in a custom indexer. Each fragment has a
        zero-based start (inclusive), a stop (exclusive), and one value for
        each field declared by ``field_types()``. A masked value or NaT in a
        field makes the update fail for the partition. Fragments with different
        field values may overlap.

        Keep the returned arrays unchanged until ``update()`` finishes. If an
        array is reused while processing another partition, return a copy.

        Args:
            ds: Partition dataset containing the input variables.
            dimension: Row dimension used for the fragment bounds.

        Returns:
            :class:`~zcollection.indexers.Fragments` object. Return empty
            arrays when the partition has no fragments.
        """

    def for_execution(self, *, distributed: bool) -> Self:
        """Prepare an indexer instance for partition extraction.

        Args:
            distributed: Whether extraction runs on Dask workers.

        Returns:
            The current instance for sequential execution, or a new instance
            with persisted settings and no open reader for Dask execution.
        """
        if distributed:
            return type(self)(path=self.path, **copy.deepcopy(self._config))
        return self

    def _configuration(self) -> dict:
        """Validate and collect settings for reopening and worker setup."""
        config = {
            item.name: getattr(self, item.name)
            for item in dataclasses.fields(self)
            if item.metadata.get('persist')
        }
        constructor = inspect.signature(type(self))
        for param in constructor.parameters.values():
            if (param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                               inspect.Parameter.KEYWORD_ONLY)
                    and param.name not in ('path', 'filesystem')
                    and param.name not in config):
                raise TypeError(
                    f"Constructor parameter {param.name!r} must be persistent. "
                    "Set metadata={'persist': True} on the dataclass field.")
        constructor.bind(path=self.path, **config)
        for name, value in config.items():
            try:
                encoded = json.dumps(value)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    f"Invalid JSON value for indexer setting {name!r}: {error}"
                ) from error
            # JSON converts integer dictionary keys to strings, which would
            # change lookups after open().
            _check_json_keys(value, name)
            config[name] = json.loads(encoded)
        return config

    def _check_input_variables(self, collection: Collection) -> None:
        """Require every input variable to exist in the collection."""
        missing = [
            name for name in self.variables
            if name not in collection.metadata.variables
        ]
        if missing:
            raise ValueError(f"Unknown input variables: {missing!r}")

    def _current_reader(self) -> ArrowPartitionIndex:
        """Return the current reader, refreshing it if the file changed."""
        if self._index is None:
            raise ValueError('Call update() to build the indexer or '
                             'open() to load an existing one')
        self._index = self._index.current()
        return self._index

    def _open_for_update(self) -> ArrowPartitionIndex | None:
        """Return the existing reader or prepare the destination for a new file.

        For a new indexer, raise ``FileExistsError`` if the file exists;
        otherwise create the parent directory and return ``None``.
        """
        path = str(self.path)
        fs = cast('fsspec.AbstractFileSystem', self.filesystem)
        if self._index is not None:
            return self._current_reader()
        if fs.exists(path):
            raise FileExistsError(
                f"Index file {path!r} already exists. "
                f"Use {type(self).__name__}.open(path) to update it.")
        if isinstance(fs, fsspec.implementations.local.LocalFileSystem):
            parent = str(pathlib.Path(path).parent)
        else:
            parent = posixpath.dirname(path)
        fs.makedirs(parent, exist_ok=True)
        return None

    def _index_partitions(
            self, collection: Collection,
            selected_partitions: Iterable[str] | None,
            schema: dict[str, _FieldType],
            distributed: bool) -> dict[str, pyarrow.RecordBatch | None]:
        """Build replacement batches keyed by relative partition path.

        With ``selected_partitions``, missing selected paths map to ``None`` so
        their previous fragments can be removed. Without a selection, process
        all current partitions.
        """
        updated: dict[str, pyarrow.RecordBatch | None] = {}
        paths_to_update = string_tuple_or_none(selected_partitions)
        if paths_to_update is not None:
            # Keep missing selected paths so their old fragments are removed.
            updated = dict.fromkeys(paths_to_update)
        paths = tuple(
            collection.partitions(relative=True,
                                  selected_partitions=paths_to_update))
        if not paths:
            return updated
        client = dask_utils.get_client() if distributed else None
        indexer = self.for_execution(distributed=distributed)
        updated.update(
            execution.collect(_extract_partition,
                              paths,
                              paths,
                              client=client,
                              npartitions=None,
                              stop_on_error=True,
                              kwargs={
                                  'indexer': indexer,
                                  'collection': collection
                              },
                              process_result=functools.partial(_fragment_batch,
                                                               schema=schema)))
        return updated

    # Prevent iteration from falling back to integer calls to __getitem__.
    # Iteration belongs to the query result.
    __iter__ = None

    def __getitem__(self, name: str) -> pyarrow.compute.Expression:
        """Return a PyArrow field expression.

        The field name is resolved when the expression is used in ``query()``.

        Args:
            name: Field name.

        Returns:
            Expression to use in a query.

        Raises:
            TypeError: If ``name`` is not a string.
        """
        if not isinstance(name, str):
            raise TypeError('A field name must be a string')
        return pyarrow.compute.field(name)

    def _ipython_key_completions_(self) -> list[str]:
        """Suggest indexed field names after update() or open()."""
        return list(self.fields)


def _extract_partition(
    path: str,
    *,
    indexer: Indexer,
    collection: Collection,
) -> Fragments | execution.Skipped:
    """Extract fragments from one partition and validate their row bounds.

    Return ``execution.SKIPPED`` if the partition is absent from storage.
    Bounds must be NumPy arrays; other types raise ``TypeError``. Masked or
    invalid bounds raise ``ValueError``.
    """
    try:
        ds = collection.read_partition(path,
                                       selected_variables=indexer.variables)
    except storage.AbsentPartition as err:
        storage.warn_absent_partition(str(err))
        return execution.SKIPPED
    dimension = collection.dimension
    fragments = indexer.extract(ds, dimension=dimension)
    starts, stops = fragments.starts, fragments.stops
    for name, column in (('starts', starts), ('stops', stops)):
        if not isinstance(column, numpy.ndarray):
            raise TypeError(f"Fragments.{name} must be a NumPy array, "
                            f"got {type(column).__name__}")
        if numpy.ma.is_masked(column):
            raise ValueError(f"Masked value in Fragments.{name} "
                             f"for partition {path!r}")
    if (starts.ndim != 1 or starts.shape != stops.shape
            or starts.dtype.kind not in 'iu' or stops.dtype.kind not in 'iu'
            or numpy.any(starts < 0) or numpy.any(starts >= stops)
            or numpy.any(stops > ds.dimensions[dimension])):
        raise ValueError(
            f"Invalid fragment bounds for partition {path!r}: expected 1D "
            'integer arrays of the same shape with '
            '0 <= start < stop <= partition size')
    return fragments


def _check_json_keys(value, name: str) -> None:
    """Require string dictionary keys throughout a persistent setting."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"Indexer setting {name!r} requires string dictionary "
                    f"keys, got {key!r}")
            _check_json_keys(item, name)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_json_keys(item, name)
