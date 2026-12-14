# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Store and query row fragments in Parquet index files."""
from __future__ import annotations

from typing import TYPE_CHECKING, Self
import collections
import dataclasses
import heapq
import itertools
import json
import operator
import pathlib
import sys
import tempfile

import fsspec.implementations.local
import numpy
import pyarrow
import pyarrow.compute
import pyarrow.dataset
import pyarrow.parquet

from .._utils import string_tuple_or_none
from ..partitioning import Partitioning, get_codecs
from ._fragments import Fragments, IndexSelection, _key_boundary_mask

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

_METADATA = b'zcollection.indexer.v1'
# Each Parquet row represents one fragment. Larger groups reduce footer
# overhead. Smaller groups let partition filters skip data more precisely.
_FRAGMENTS_PER_ROW_GROUP = 130_000
# Read a full row group in four batches.
_FRAGMENTS_PER_READ_BATCH = 32_500
_ARROW_SCANNER_FIELDS = frozenset({
    '__filename',
    '__fragment_index',
    '__batch_index',
    '__last_in_fragment',
})


@dataclasses.dataclass(frozen=True)
class _FieldType:
    dtype: numpy.dtype
    arrow_type: pyarrow.DataType


class ArrowPartitionIndex:
    """Read keys and row intervals from a Parquet index file."""

    def __init__(self, fragment: pyarrow.dataset.ParquetFileFragment,
                 state: dict, version: str | None, path: str,
                 fs: fsspec.AbstractFileSystem):
        """Initialize the reader from the Parquet schema and index metadata.

        Args:
            fragment: Parquet fragment to scan.
            state: Decoded index metadata.
            version: File system key used to reuse the reader, or ``None`` if
                the file changed during opening.
            path: Path of the index file.
            fs: The file system storing the index file.
        """
        self.path = path
        self.filesystem = fs
        self.indexer_class = state['class']
        self.version = version
        self.config = state['config']
        self.dimension = state['dimension']
        metadata = state['index']
        self.partitioning = get_codecs(dict(metadata['partitioning']))
        schema = {
            name: numpy.dtype(dtype)
            for name, dtype in metadata['schema']
        }
        # Windows cannot replace a local file while its memory map is open.
        # Keep only the metadata between scans on that platform.
        self.fragment: pyarrow.dataset.ParquetFileFragment | None = fragment
        if sys.platform == 'win32' and isinstance(
                fs, fsspec.implementations.local.LocalFileSystem):
            self.fragment = None
        physical = fragment.physical_schema
        self.partition_column = _storage_name('partition', schema)
        self.fragment_columns = [
            name for name in physical.names if name != self.partition_column
        ]
        # Interpret temporal fields in their declared units.
        scan_fields = {field.name: field for field in physical}
        for name, dtype in schema.items():
            arrow_type = _arrow_key_type(name, dtype)
            if dtype.kind in 'Mm':
                scan_fields[name] = pyarrow.field(name, arrow_type)
        self.scan_schema = pyarrow.schema(list(scan_fields.values()))
        self.key_schema = pyarrow.schema(
            [scan_fields[name] for name in schema])
        self.schema = {
            name: _FieldType(dtype, scan_fields[name].type)
            for name, dtype in schema.items()
        }

    @classmethod
    def open(cls,
             path: str,
             indexer_class: str,
             fs: fsspec.AbstractFileSystem,
             *,
             current: Self | None = None) -> Self:
        """Open the index file or reuse a reader for its current version.

        Args:
            path: Path of the index file.
            indexer_class: Expected qualified class name.
            fs: The file system storing the index file.
            current: Reader to reuse if its version matches the file.

        Returns:
            The reader for the index file.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the index metadata or layout is missing, or the file
                was created by another indexer class.
        """
        version: str | None = _publication_key(fs, path)
        if current is not None and current.version == version:
            return current
        fragment = _parquet_fragment(fs, path)
        metadata = fragment.metadata.metadata or {}
        # Do not reuse the reader if the file changed while being opened.
        if _publication_key(fs, path) != version:
            version = None
        if _METADATA not in metadata:
            raise ValueError(
                f'Missing indexer metadata in Parquet file {path!r}')
        state = json.loads(metadata[_METADATA])
        if state['class'] != indexer_class:
            raise ValueError(
                f"Index file {path!r} was created by {state['class']}, "
                f"not {indexer_class}")
        if 'index' not in state:
            raise ValueError(
                f'Missing index layout in Parquet metadata for {path!r}')
        return cls(fragment, state, version, path, fs)

    def current(self) -> Self:
        """Return the reader for the version currently stored at this path."""
        return self.open(self.path,
                         self.indexer_class,
                         self.filesystem,
                         current=self)

    def check_compatibility(self, schema: dict[str,
                                               _FieldType], dimension: str,
                            partitioning: Partitioning) -> None:
        """Check the requested key schema, row dimension and partitioning."""
        # Positional filters such as pyarrow.compute.field(0) depend on
        # field order.
        published_names = tuple(self.schema)
        requested_names = tuple(schema)
        if published_names != requested_names:
            raise ValueError(
                'Field names or order do not match: '
                f"index file has {published_names!r}, "
                f"expected {requested_names!r} for this collection")
        for name, published in self.schema.items():
            requested = schema[name]
            if published.dtype != requested.dtype:
                raise ValueError(
                    f"NumPy dtype mismatch for field {name!r}: "
                    f"index file has {published.dtype}, "
                    f"expected {requested.dtype} for this collection")
            if published.arrow_type != requested.arrow_type:
                raise ValueError(
                    f"Arrow type mismatch for field {name!r}: "
                    f"index file has {published.arrow_type}, "
                    f"expected {requested.arrow_type} for this collection")
        if self.dimension != dimension:
            raise ValueError(
                f"Row dimension mismatch: index file has {self.dimension!r}, "
                f"expected {dimension!r} for this collection")
        published_layout = self.partitioning.get_config()
        requested_layout = partitioning.get_config()
        if published_layout != requested_layout:
            raise ValueError(
                f"Partitioning mismatch: index file has {published_layout!r}, "
                f"expected {requested_layout!r} for this collection")

    def query(
            self,
            expression: pyarrow.compute.Expression,
            *,
            selected_partitions: Iterable[str] | None = None
    ) -> IndexSelection:
        """Return a selection matching the key and partition filters."""
        # Validate the filter against indexed fields only.
        pyarrow.dataset.dataset(
            self.key_schema.empty_table()).scanner(filter=expression)
        paths = string_tuple_or_none(selected_partitions)
        if paths is not None:
            expression = expression & self._partition_filter(paths)
        matches = {}
        pieces = self._iter_partition_pieces(expression,
                                             columns=self.fragment_columns)
        for key, group in itertools.groupby(pieces,
                                            key=operator.itemgetter(0)):
            batches = (batch for _, batch in group)
            path = self.partitioning.join(key, '/')
            matches[path] = _fragments(pyarrow.Table.from_batches(batches),
                                       self.schema)
        return IndexSelection(matches, self.partitioning)

    def for_partition(self, path: str) -> Fragments:
        """Read the fragments for a relative partition path."""
        key = self.partitioning.parse_relative(path)
        try:
            expression = self._match_partition_components(
                key, pyarrow.compute.scalar(True))
        except OverflowError as exc:
            raise ValueError(
                f'Partition key out of range in {path!r}') from exc
        table = self._scan(expression, self.fragment_columns).read_all()
        return _fragments(table, self.schema)

    def __eq__(self, other: object) -> bool:
        """Compare the layouts and ordered rows of the current index files.

        Comparing rows may require reading both files in full.
        """
        if not isinstance(other, ArrowPartitionIndex):
            return NotImplemented
        if self is other:
            return True
        left, right = self.current(), other.current()
        if (left.dimension != right.dimension
                or tuple(left.schema.items()) != tuple(right.schema.items())
                or left.partitioning.get_config()
                != right.partitioning.get_config()):
            return False
        return _equal_readers(left._scan(), right._scan())

    def _scan(
        self,
        expression: pyarrow.compute.Expression | None = None,
        columns: list[str] | None = None,
    ) -> pyarrow.RecordBatchReader:
        """Read selected rows and columns in file order, in record batches."""
        fragment = self.fragment
        if fragment is None:
            # On Windows, bind this scan and its row-group statistics to the
            # same open file, even if the index has changed since the last scan.
            fragment = _parquet_fragment(self.filesystem, self.path)
        # Bound memory use during scans across multiple row groups.
        scanner = fragment.scanner(
            schema=self.scan_schema,
            columns=columns,
            filter=expression,
            use_threads=False,
            batch_size=_FRAGMENTS_PER_READ_BATCH,
            batch_readahead=0,
            fragment_readahead=0,
            fragment_scan_options=pyarrow.dataset.ParquetFragmentScanOptions(
                pre_buffer=False),
        )
        return scanner.to_reader()

    def _iter_partition_pieces(
        self,
        expression: pyarrow.compute.Expression | None = None,
        *,
        columns: list[str] | None = None,
    ):
        """Split scanned batches at partition boundaries.

        Args:
            expression: Optional PyArrow expression selecting rows.
            columns: Column names to include in each output batch, or ``None``
                for all columns.

        Yields:
            Partition key and record batch in file order. A partition can span
            several batches.
        """
        for batch in self._scan(expression):
            partition = batch.column(self.partition_column)
            # Keep only the result columns; the partition key is yielded
            # separately.
            output = batch if columns is None else batch.select(columns)
            partition_offsets = numpy.flatnonzero(
                _key_boundary_mask(column.to_numpy()
                                   for column in partition.flatten()))
            for first, last in itertools.pairwise(partition_offsets):
                key = tuple(partition[int(first)].as_py().items())
                yield key, output.slice(first, last - first)

    def _partition_filter(self,
                          paths: Iterable[str]) -> pyarrow.compute.Expression:
        """Build a filter matching the given relative partition paths.

        An empty selection matches no rows.
        """
        # Group paths by their common prefix to filter the last component
        # with isin().
        groups = collections.defaultdict(set)
        for path in paths:
            key = self.partitioning.parse_relative(path)
            groups[key[:-1]].add(key[-1][1])

        partition = self.partition_column
        partition_type = self.scan_schema.field(partition).type
        last = partition_type.field(partition_type.num_fields - 1)
        clauses = []
        for prefix, values in groups.items():
            clause = pyarrow.compute.field(partition, last.name).isin(
                pyarrow.array(sorted(values), type=last.type))
            clauses.append(self._match_partition_components(prefix, clause))

        return _or_filter(clauses)

    def _match_partition_components(
            self, key: tuple[tuple[str, int],
                             ...], expression: pyarrow.compute.Expression
    ) -> pyarrow.compute.Expression:
        """Add equality tests for the supplied partition key components."""
        partition = self.partition_column
        partition_type = self.scan_schema.field(partition).type
        for name, value in key:
            # Use the stored integer type to support the full uint64 range.
            scalar = pyarrow.scalar(value,
                                    type=partition_type.field(name).type)
            expression = expression & (pyarrow.compute.field(partition, name)
                                       == scalar)
        return expression


def _or_filter(
        clauses: list[pyarrow.compute.Expression]
) -> pyarrow.compute.Expression:
    """Combine clauses with OR. An empty list selects no rows."""
    # Combine adjacent clauses in pairs to build a balanced OR expression:
    # [A, B, C, D] -> [A | B, C | D] -> [(A | B) | (C | D)].
    while len(clauses) > 1:
        pairs = iter(clauses)
        clauses = [
            left if right is None else left | right
            for left, right in itertools.zip_longest(pairs, pairs)
        ]
    return clauses[0] if clauses else pyarrow.compute.scalar(False)


def _publication_key(fs: fsspec.AbstractFileSystem, path: str) -> str:
    """Return the file system key used to detect index file changes."""
    # Directory listings can cache stale object metadata.
    fs.invalidate_cache(path)
    return fs.ukey(path)


def _parquet_fragment(fs: fsspec.AbstractFileSystem,
                      path: str) -> pyarrow.dataset.ParquetFileFragment:
    """Open the index file as a PyArrow dataset fragment."""
    if isinstance(fs, fsspec.implementations.local.LocalFileSystem):
        source = pyarrow.memory_map(path, 'r')
    else:
        source = fs.open(path, 'rb')
    return pyarrow.dataset.ParquetFileFormat().make_fragment(source)


def _fragments(table: pyarrow.Table, schema: dict[str,
                                                  _FieldType]) -> Fragments:
    """Decode the Arrow rows of one partition into NumPy-backed fragments."""

    def column(name: str) -> pyarrow.Array:
        """Return a single Arrow array, combining chunks only when needed."""
        chunks = table.column(name)
        return chunks.chunk(
            0) if chunks.num_chunks == 1 else chunks.combine_chunks()

    fields = {
        name: _field_values(column(name), key.dtype)
        for name, key in schema.items()
    }
    starts = column(_storage_name('start', schema)).to_numpy()
    stops = column(_storage_name('stop', schema)).to_numpy()
    return Fragments(starts, stops, fields)


def _equal_readers(left: pyarrow.RecordBatchReader,
                   right: pyarrow.RecordBatchReader) -> bool:
    """Compare schemas and ordered rows regardless of batch boundaries."""
    if left.schema != right.schema:
        return False
    left_batches = (batch for batch in left if batch.num_rows)
    right_batches = (batch for batch in right if batch.num_rows)
    first, second = next(left_batches, None), next(right_batches, None)
    while first is not None and second is not None:
        # Compare the common prefix and retain any remaining rows for the
        # next comparison.
        size = min(first.num_rows, second.num_rows)
        if not first.slice(0, size).equals(second.slice(0, size)):
            return False
        first = next(left_batches,
                     None) if size == first.num_rows else first.slice(size)
        second = next(right_batches,
                      None) if size == second.num_rows else second.slice(size)
    return first is None and second is None


def write_index(path: str, fs: fsspec.AbstractFileSystem, state: dict,
                layout: Partitioning, schema: dict[str, _FieldType],
                updated: Mapping[str, pyarrow.RecordBatch | None],
                previous: ArrowPartitionIndex | None) -> ArrowPartitionIndex:
    """Write the Parquet index file and open it for queries.

    Args:
        path: Destination index file path.
        fs: The file system on which to create the index file.
        state: Indexer class, constructor settings and row dimension.
        layout: Source collection partitioning.
        schema: Indexed field names in key order and their storage types.
        updated: Replacement batches by relative partition path. An empty batch
            or ``None`` removes all indexed fragments for that partition.
        previous: Reader supplying untouched partitions, or ``None`` for a full
            rebuild.

    Returns:
        Reader for the newly written file.
    """
    local = pathlib.Path(path) if isinstance(
        fs, fsspec.implementations.local.LocalFileSystem) else None
    # Keep the temporary file on the same file system as the destination
    # so local replacement is atomic.
    with tempfile.TemporaryDirectory(
            dir=local.parent if local is not None else None) as directory:
        temporary = _write_parquet(pathlib.Path(directory), state, layout,
                                   schema, updated, previous)
        if local is None:
            fs.put_file(str(temporary), path)
        else:
            temporary.replace(local)
    return ArrowPartitionIndex.open(path, state['class'], fs)


def _write_parquet(
        directory: pathlib.Path,
        state: dict,
        layout: Partitioning,
        key_schema: dict[str, _FieldType],
        updated: Mapping[str, pyarrow.RecordBatch | None],
        previous: ArrowPartitionIndex | None = None) -> pathlib.Path:
    """Write a single Parquet index file in partition-key order.

    Args:
        directory: Local output directory.
        state: Indexer class, constructor settings and row dimension.
        layout: Source collection partitioning.
        key_schema: Indexed field names and their NumPy and Arrow types.
        updated: Replacement batches by relative partition path.
        previous: Reader supplying untouched partitions, or ``None`` for a full
            rebuild.

    Returns:
        Path to the completed Parquet file.
    """
    index_layout = {
        'partitioning':
        layout.get_config(),
        # Record each field's NumPy dtype so it can be restored on reading.
        'schema':
        [(name, _dtype_code(key.dtype)) for name, key in key_schema.items()],
    }
    columns = {name: key.arrow_type for name, key in key_schema.items()}
    partition_name = _storage_name('partition', key_schema)
    columns[partition_name] = pyarrow.struct([
        (name, pyarrow.from_numpy_dtype(numpy.dtype(dtype)))
        for name, dtype in layout.dtype()
    ])
    for bound in ('start', 'stop'):
        columns[_storage_name(bound, key_schema)] = pyarrow.int64()
    metadata = {**state, 'index': index_layout}
    file_schema = pyarrow.schema(columns,
                                 metadata={_METADATA: json.dumps(metadata)})
    batches = _merged_batches(layout, updated, previous, file_schema,
                              partition_name)
    parquet = pyarrow.dataset.ParquetFileFormat()
    written_files: list[pyarrow.dataset.WrittenFile] = []
    pyarrow.dataset.write_dataset(
        batches,
        directory,
        schema=file_schema,
        format=parquet,
        file_options=parquet.make_write_options(compression='zstd'),
        use_threads=False,
        preserve_order=True,
        file_visitor=written_files.append,
        min_rows_per_group=_FRAGMENTS_PER_ROW_GROUP,
        max_rows_per_group=_FRAGMENTS_PER_ROW_GROUP,
    )
    if not written_files:
        # An empty stream still needs a file with the index schema and metadata.
        path = directory / 'index.parquet'
        pyarrow.parquet.write_metadata(file_schema, path)
        return path
    if len(written_files) != 1:
        raise ValueError(
            f"Expected one Parquet file, got {len(written_files)}")
    return pathlib.Path(written_files[0].path)


def _merged_batches(layout: Partitioning,
                    updated: Mapping[str, pyarrow.RecordBatch | None],
                    previous: ArrowPartitionIndex | None,
                    file_schema: pyarrow.Schema,
                    partition_name: str) -> Iterator[pyarrow.RecordBatch]:
    """Merge replacement batches with unchanged batches from the previous file.

    Args:
        layout: Partitioning used to decode relative paths.
        updated: Relative paths and their replacement batches. Empty batches
            and ``None`` remove existing rows.
        previous: Reader supplying the partitions to keep, if any.
        file_schema: Schema of the output Parquet file.
        partition_name: Name of the struct column storing the partition key.

    Yields:
        Record batches in partition-key order, including the partition column.
    """
    # Both None and an empty batch remove the partition's previous rows.
    replacements = {
        layout.parse(path): batch
        for path, batch in updated.items()
    }
    position = file_schema.get_field_index(partition_name)
    partition_field = file_schema.field(position)

    def replacement_batches():
        """Yield nonempty replacement batches in partition-key order.

        Each result contains the partition key and the batch with its partition
        column.
        """
        for key, batch in sorted(replacements.items()):
            if batch is not None and batch.num_rows:
                value = pyarrow.scalar(dict(key), type=partition_field.type)
                column = pyarrow.repeat(value, batch.num_rows)
                # Yield the key for merging and store it in every Parquet row.
                yield key, batch.add_column(position, partition_field, column)

    pieces = previous._iter_partition_pieces() if previous is not None else ()
    kept = ((key, batch) for key, batch in pieces if key not in replacements)
    # Both streams are ordered by partition key, so retained batches can be
    # copied as they are read.
    for _, batch in heapq.merge(kept,
                                replacement_batches(),
                                key=operator.itemgetter(0)):
        yield batch


def _fragment_batch(path: str, fragments: Fragments,
                    schema: dict[str, _FieldType]) -> pyarrow.RecordBatch:
    """Validate fragment keys and build a batch for one partition.

    Args:
        path: Relative partition path used in error messages.
        fragments: Extracted keys and validated row bounds.
        schema: Expected field names and types.

    Returns:
        Arrow batch ordered by start row, with key fields and 64-bit row bounds.
    """
    if fragments.fields.keys() != schema.keys():
        raise ValueError(
            f"Fields returned by extract() for partition {path!r} do not "
            f"match field_types(): expected {tuple(schema)!r}, "
            f"got {tuple(fragments.fields)!r}")
    # Store bounds as int64. Arrow can reuse aligned NumPy buffers.
    starts = numpy.require(fragments.starts,
                           dtype=numpy.int64,
                           requirements=['A'])
    stops = numpy.require(fragments.stops,
                          dtype=numpy.int64,
                          requirements=['A'])
    columns = {}
    nat_error = 'NaT in field {!r} for partition {!r}'
    for name, key in schema.items():
        values = fragments.fields[name]
        if numpy.ma.is_masked(values):
            raise ValueError(f"Masked value in field {name!r} "
                             f"for partition {path!r}")
        if _native_dtype(values.dtype) != _native_dtype(
                key.dtype) or values.shape != starts.shape:
            raise ValueError(
                f"Field {name!r} for partition {path!r} has dtype "
                f"{values.dtype} and shape {values.shape}; expected dtype "
                f"{key.dtype} (ignoring byte order) and shape {starts.shape}")
        # NumPy S dtypes treat trailing NULs as padding. Check the length
        # without padding.
        if pyarrow.types.is_fixed_size_binary(key.arrow_type) and numpy.any(
                numpy.strings.str_len(values) != key.arrow_type.byte_width):
            raise ValueError(
                f"Field {name!r} for partition {path!r} needs values "
                f"of exactly {key.arrow_type.byte_width} bytes")
        try:
            column = _field_array(numpy.require(values, requirements=['A']),
                                  key)
        except pyarrow.ArrowInvalid:
            # The date32 range check sees NaT as the minimum signed int64.
            if (pyarrow.types.is_date32(key.arrow_type)
                    and numpy.isnat(values).any()):
                raise ValueError(nat_error.format(name, path)) from None
            raise
        # Arrow converts NaT in timestamps and durations to null.
        if column.null_count:
            raise ValueError(nat_error.format(name, path))
        columns[name] = column
    start_column = _storage_name('start', schema)
    columns[start_column] = pyarrow.array(starts, type=pyarrow.int64())
    columns[_storage_name('stop',
                          schema)] = pyarrow.array(stops, type=pyarrow.int64())
    batch = pyarrow.record_batch(columns)
    if numpy.any(starts[1:] < starts[:-1]):
        batch = batch.sort_by(start_column)
    return batch


def _resolve_field_types(
    declarations: Mapping[str, numpy.dtype | pyarrow.DataType]
) -> dict[str, _FieldType]:
    """Validate field declarations and resolve their NumPy and Arrow types."""
    if not declarations:
        raise ValueError('field_types() must return at least one field')
    schema = {}
    for name, declaration in declarations.items():
        if name in _ARROW_SCANNER_FIELDS:
            raise ValueError(
                f"Field name {name!r} is reserved by the PyArrow scanner")
        if isinstance(declaration, pyarrow.DataType):
            if not pyarrow.types.is_fixed_size_binary(declaration):
                raise TypeError(
                    f"Field {name!r} must be declared with a NumPy dtype "
                    'or pyarrow.binary(width)')
            schema[name] = _FieldType(
                numpy.dtype(f"S{declaration.byte_width}"), declaration)
            continue
        arrow_type = _arrow_key_type(name, declaration)
        if numpy.dtype(_dtype_code(declaration)) != declaration:
            raise TypeError(f"NumPy dtype {declaration!r} for field {name!r} "
                            'cannot be restored when reopening the indexer')
        schema[name] = _FieldType(declaration, arrow_type)
    return schema


def _arrow_key_type(name: str, dtype: numpy.dtype) -> pyarrow.DataType:
    """Return the Arrow type corresponding to a field's NumPy dtype."""
    if dtype.kind not in 'biuMmSUT':
        raise TypeError(f"Field {name!r} has unsupported dtype {dtype}. "
                        'Use an integer, boolean, date, timestamp, duration, '
                        'text or binary type.')
    if dtype.kind in 'Mm' and numpy.datetime_data(dtype)[1] != 1:
        raise TypeError(f"Field {name!r} has dtype {dtype}; "
                        'the temporal unit multiplier must be 1')
    if dtype.kind in 'UT':
        return pyarrow.string()
    try:
        return pyarrow.from_numpy_dtype(dtype)
    except pyarrow.ArrowNotImplementedError as exc:
        raise TypeError(f"Unsupported NumPy dtype {dtype} "
                        f"for field {name!r}") from exc


def _dtype_code(dtype: numpy.dtype) -> str:
    """Return the NumPy dtype code stored in the index file metadata."""
    return 'T' if dtype.kind == 'T' else dtype.str


def _storage_name(name: str, keys: Mapping) -> str:
    """Choose a storage column name that avoids indexed field names."""
    while name in keys:
        name = '_' + name
    return name


def _field_array(values: numpy.ndarray, key: _FieldType) -> pyarrow.Array:
    """Convert a field's NumPy values to its declared Arrow type."""
    arrow_type = key.arrow_type
    if pyarrow.types.is_string(arrow_type) or pyarrow.types.is_binary(
            arrow_type):
        # Python strings and bytes preserve embedded NULs during conversion.
        return pyarrow.array(values.tolist(), type=arrow_type)
    if not values.dtype.isnative:
        # Arrow reads numeric buffers in native byte order.
        values = values.astype(_native_dtype(values.dtype))
    if pyarrow.types.is_date32(arrow_type):
        # NumPy dates use 64-bit day counts. The cast checks the 32-bit range.
        days = pyarrow.array(values.view(numpy.int64))
        return days.cast(pyarrow.int32()).view(arrow_type)
    return pyarrow.array(values, type=arrow_type)


def _field_values(column: pyarrow.Array, dtype: numpy.dtype) -> numpy.ndarray:
    """Restore a field's NumPy values using its dtype from the index file."""
    if dtype.kind == 'S' and pyarrow.types.is_fixed_size_binary(column.type):
        # Arrow binary(n) and NumPy Sn store each value in n consecutive bytes,
        # so NumPy can read the Arrow values buffer directly.
        _, values_buffer = column.buffers()
        # Arrow slice offsets count values. NumPy buffer offsets count bytes.
        byte_offset = column.offset * dtype.itemsize
        return numpy.ndarray(len(column),
                             dtype=dtype,
                             buffer=memoryview(values_buffer).toreadonly(),
                             offset=byte_offset)

    return numpy.asarray(column.to_numpy(zero_copy_only=False), dtype=dtype)


def _native_dtype(dtype: numpy.dtype) -> numpy.dtype:
    """Return the equivalent NumPy dtype in native byte order."""
    return dtype if dtype.isnative else dtype.newbyteorder('=')
