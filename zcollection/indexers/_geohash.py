# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Index collection rows by GeoHash cell."""
from __future__ import annotations

from typing import TYPE_CHECKING
import dataclasses
import operator
import re

import numpy
import pyarrow
import pyarrow.compute

from ._abc import Indexer
from ._fragments import (
    Fragments,
    _key_boundary_mask,
    _row_interval_indices,
    _variable_axes,
)
from ._parquet import _or_filter

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ..collection import Collection
    from ..dataset import Dataset
    from ..meta import VariableSchema
    from ..variable import Variable
    from ._fragments import IndexSelection

_MAX_PRECISION = 12
_GEOHASH_CHAR = rb'[0123456789bcdefghjkmnpqrstuvwxyz]'
_CODE = re.compile(_GEOHASH_CHAR + rb'{1,12}')
_CODE_BUFFER = re.compile(_GEOHASH_CHAR + rb'+')


@dataclasses.dataclass(kw_only=True)
class GeoHashIndexer(Indexer):
    """Index collection rows by the GeoHash cells of their coordinates.

    The indexer has one field, ``geohash``, containing a cell code. A row
    belongs to every cell containing one of its longitude and latitude
    pairs. Pairs with a fill value, NaN, or an infinite value in either
    coordinate are ignored.

    Longitude and latitude must have the same dimensions, in any order: the
    row dimension and, optionally, one other dimension. Longitudes can use
    either the -180 to 180 or the 0 to 360 degree convention.

    Args:
        longitude: Name of the longitude variable, in degrees.
        latitude: Name of the latitude variable, in degrees (-90 to 90).
        precision: Number of characters in a cell code, from 1 to 12.
            Higher precision gives smaller cells. Defaults to 3.
        path: Path of the index file.
        filesystem: File system storing the index file. Defaults to the
            local file system.

    Raises:
        TypeError: If ``precision`` is not an integer.
        ValueError: If ``precision`` is outside 1 to 12.
    """

    variables: tuple[str, str] = dataclasses.field(init=False)
    longitude: str = dataclasses.field(metadata={'persist': True})
    latitude: str = dataclasses.field(metadata={'persist': True})
    precision: int = dataclasses.field(default=3, metadata={'persist': True})

    def __post_init__(self) -> None:
        """Record the coordinate variables and cell precision."""
        self.variables = (self.longitude, self.latitude)
        self.precision = _precision(self.precision)
        super().__post_init__()

    def field_types(self,
                    collection: Collection) -> dict[str, pyarrow.DataType]:
        """Return the field names and types for a collection.

        Args:
            collection: Collection containing the coordinate variables.

        Returns:
            Mapping of ``geohash`` to ``pyarrow.binary(self.precision)``.

        Raises:
            ValueError: If longitude and latitude have incompatible dimensions.
        """
        variables = collection.metadata.variables
        _coordinate_axes(variables[self.longitude], variables[self.latitude],
                         collection.dimension)
        return {'geohash': pyarrow.binary(self.precision)}

    def extract(self, ds: Dataset, *, dimension: str) -> Fragments:
        """Group consecutive rows by their GeoHash cells.

        Args:
            ds: Partition dataset containing the longitude and latitude.
            dimension: Row dimension of the collection.

        Returns:
            :class:`~zcollection.indexers.Fragments` with the ``geohash`` code
            of each group.
        """
        return extract_geohash(ds,
                               self.variables,
                               precision=self.precision,
                               dimension=dimension)

    def query(
        self,
        where: pyarrow.compute.Expression | None = None,
        *,
        selected_partitions: Iterable[str] | None = None,
        geohash: str | bytes | Iterable[str | bytes] | None = None
    ) -> IndexSelection:
        """Select rows in any of the requested GeoHash cells.

        Args:
            where: Additional PyArrow expression on the fields. Rows must match
                both this expression and ``geohash``. Defaults to ``None``.
            selected_partitions: Relative paths of the partitions to search, or
                ``None`` for all partitions. Defaults to ``None``.
            geohash: Cell code, or a list or array of codes, as text or bytes.
                A code shorter than ``precision`` selects every cell with that
                prefix. A longer code selects the cell that contains it.
                ``None`` selects all cells, and an empty list or array selects
                none. Defaults to ``None``.

        Returns:
            :class:`~zcollection.indexers.IndexSelection` identifying the
            matching rows, grouped by relative partition path. Pass it to
            ``collection.load(selected_rows=selection)`` or
            ``view.load(selected_rows=selection)`` to read them.

        Raises:
            ValueError: If a code is not a valid GeoHash code, or the indexer
                has not been built or opened.
            TypeError: If a code is neither text nor bytes.
            pyarrow.ArrowInvalid: If the expression refers to an unknown field.
        """
        if geohash is not None:
            cells = geohash_filter('geohash',
                                   geohash,
                                   precision=self.precision)
            where = cells if where is None else cells & where
        return super().query(where, selected_partitions=selected_partitions)


def _coordinate_axes(longitude: Variable | VariableSchema,
                     latitude: Variable | VariableSchema,
                     dimension: str) -> tuple[int | None, int | None]:
    """Locate both row axes and check that coordinates share their dimensions."""
    axes = _variable_axes((longitude, latitude), dimension)
    if len(longitude.dimensions) != len(latitude.dimensions):
        raise ValueError(
            'Longitude and latitude must have the same dimensions, '
            f'got {longitude.dimensions!r} and '
            f'{latitude.dimensions!r}')
    return axes[longitude.name], axes[latitude.name]


def extract_geohash(ds: Dataset, variables: Sequence[str], *, precision: int,
                    dimension: str) -> Fragments:
    """Group consecutive rows by their GeoHash cells.

    Coordinate requirements are described in
    :class:`~zcollection.indexers.GeoHashIndexer`.

    Args:
        ds: Partition dataset containing the longitude and latitude.
        variables: Names of the longitude and latitude variables, in
            that order.
        precision: Number of characters in a cell code, from 1 to 12.
        dimension: Row dimension of the collection.

    Returns:
        :class:`~zcollection.indexers.Fragments` with the cell code of
        each group, in a field named ``geohash``.

    Raises:
        ValueError: If longitude and latitude have incompatible
            dimensions, a latitude is out of range, or ``precision``
            is outside 1 to 12.
        TypeError: If ``precision`` is not an integer.
    """
    if dimension is None:
        raise TypeError('The row dimension name is required')
    precision = _precision(precision)

    import pyinterp.geohash

    lon_name, lat_name = variables
    longitude, latitude = ds[lon_name], ds[lat_name]
    lon_axis, lat_axis = _coordinate_axes(longitude, latitude, dimension)
    x = numpy.ma.asarray(longitude.values,
                         dtype=numpy.float64).filled(numpy.nan)
    y = numpy.ma.asarray(latitude.values,
                         dtype=numpy.float64).filled(numpy.nan)
    if lon_axis == 1:
        x = x.T
    if lat_axis == 1:
        y = y.T

    valid = numpy.isfinite(x) & numpy.isfinite(y)
    if valid.all():
        # Flatten in row order and keep the source row of each coordinate.
        x, y = x.ravel(), y.ravel()
        rows = numpy.arange(valid.shape[0])
        if valid.ndim > 1:
            rows = numpy.repeat(rows, valid.shape[1])
    else:
        positions = numpy.nonzero(valid)
        x, y = x[positions], y[positions]
        rows = positions[0]
    codes = pyinterp.geohash.encode(x, y, precision=precision)
    if valid.ndim == 1:
        # Codes are in source row order. A skipped row also ends a fragment.
        boundaries = _key_boundary_mask((codes, ))
        boundaries[1:-1] |= rows[1:] != rows[:-1] + 1
        edges = numpy.flatnonzero(boundaries)
        first, last = edges[:-1], edges[1:] - 1
        starts, stops = rows[first], rows[last] + 1
    else:
        starts, stops, first = _row_interval_indices(rows, (codes, ), None)
    return Fragments(starts, stops, {'geohash': codes[first]})


def geohash_filter(field: str, codes: str | bytes | Iterable[str | bytes], *,
                   precision: int) -> pyarrow.compute.Expression:
    """Build a query expression that selects GeoHash cells.

    Args:
        field: Name of the field containing the cell codes.
        codes: Cell code, or a list or array of codes, as text or bytes. A
            code shorter than ``precision`` selects every cell with that
            prefix. A longer code selects the cell that contains it. An
            empty list or array selects no cells.
        precision: Number of characters in the stored cell codes.

    Returns:
        PyArrow expression matching any of the requested cells.

    Raises:
        ValueError: If a code is not a valid GeoHash code, or ``precision``
            is outside 1 to 12.
        TypeError: If a code is neither text nor bytes, or ``precision`` is
            not an integer.
    """
    precision = _precision(precision)
    column = pyarrow.compute.field(field)
    binary = pyarrow.binary(precision)
    # Check full-length codes in one pass. NumPy pads shorter codes with NUL
    # bytes, so they go through the loop below.
    if (type(codes) is numpy.ndarray and codes.ndim == 1
            and codes.dtype == numpy.dtype(f'S{precision}')
            and codes.flags.c_contiguous
            and _CODE_BUFFER.fullmatch(memoryview(codes))):
        values = pyarrow.array(codes, type=binary)
        return column.isin(pyarrow.compute.unique(values))

    if isinstance(codes, (str, bytes)):
        codes = (codes, )
    exact = set()
    prefixes_by_length: dict[int, set[bytes]] = {}
    for value in codes:
        code = value.encode('ascii') if isinstance(value, str) else value
        if not isinstance(code, bytes):
            raise TypeError('A GeoHash code must be text or bytes, '
                            f'got {type(value).__name__}')
        if not _CODE.fullmatch(code):
            text = code.decode('ascii', 'replace')
            raise ValueError(
                f'Invalid GeoHash code {text!r}: expected 1 to 12 '
                'characters from 0123456789bcdefghjkmnpqrstuvwxyz')
        if len(code) < precision:
            prefixes_by_length.setdefault(len(code), set()).add(code)
        else:
            exact.add(code[:precision])

    clauses = []
    if exact:
        clauses.append(column.isin(pyarrow.array(sorted(exact), type=binary)))
    for length, prefixes in sorted(prefixes_by_length.items()):
        if len(prefixes) == 1:
            # A range lets Parquet skip row groups outside this prefix.
            prefix, = prefixes
            first = pyarrow.scalar(prefix.ljust(precision, b'0'), type=binary)
            last = pyarrow.scalar(prefix.ljust(precision, b'z'), type=binary)
            clauses.append((column >= first) & (column <= last))
        else:
            leading = pyarrow.compute.binary_slice(column,
                                                   start=0,
                                                   stop=length)
            values = pyarrow.array(sorted(prefixes),
                                   type=pyarrow.binary(length))
            clauses.append(leading.isin(values))
    return _or_filter(clauses)


def _precision(value: int) -> int:
    """Return the integer GeoHash precision in the range 1 to 12."""
    precision = operator.index(value)
    if not 1 <= precision <= _MAX_PRECISION:
        raise ValueError('GeoHash precision must be between 1 and 12, '
                         f'got {precision}')
    return precision
