# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Define fragments and selections, and extract fragments from variables."""
from __future__ import annotations

from typing import TYPE_CHECKING
import collections
import dataclasses

import numpy

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    import zcollection.partitioning

    from ..dataset import Dataset
    from ..variable import Variable


@dataclasses.dataclass(slots=True)
class Fragments:
    """Represent groups of consecutive rows with the same field values.

    The groups belong to one partition. Fragment ``i`` covers
    ``slice(starts[i], stops[i])``. Iteration yields ``(values, slice)``
    pairs in fragment order, where ``values`` is a tuple of field values.

    Args:
        starts: Integer array of inclusive start positions.
        stops: Integer array of exclusive stop positions.
        fields: Field names mapped to arrays of unmasked values, one value
            per fragment, in field order.
    """

    starts: numpy.ndarray
    stops: numpy.ndarray
    fields: dict[str, numpy.ndarray]

    def __iter__(self) -> Iterator[tuple[tuple, slice]]:
        """Iterate over fragments in their stored order.

        Yields:
            A tuple of field values and the corresponding row slice within
            the partition.
        """
        keys = zip(*self.fields.values(), strict=True)
        for key, start, stop in zip(keys, self.starts, self.stops,
                                    strict=True):
            yield key, slice(int(start), int(stop))

    def by_value(self) -> Iterator[tuple[tuple, list[slice]]]:
        """Group fragments by field values.

        Yields:
            A tuple of field values and its slices, in fragment order. Each
            tuple appears once, in order of first occurrence.
        """
        groups: collections.defaultdict[
            tuple, list[slice]] = collections.defaultdict(list)
        for key, section in self:
            groups[key].append(section)
        yield from groups.items()

    def read_slices(self) -> Iterator[slice]:
        """Merge overlapping or adjacent row intervals.

        Yields:
            Disjoint slices in ascending row order, covering each selected row
            once.
        """
        starts, stops = self.starts, self.stops
        if numpy.any(starts[1:] < starts[:-1]):
            order = numpy.argsort(starts)
            starts, stops = starts[order], stops[order]
        if numpy.any(starts[1:] <= stops[:-1]):
            # The right edge of the union is the greatest stop reached so far.
            ends = numpy.maximum.accumulate(stops)
            gaps = numpy.flatnonzero(starts[1:] > ends[:-1])
            starts = starts[numpy.concatenate(([0], gaps + 1))]
            stops = ends[numpy.concatenate((gaps, [len(ends) - 1]))]
        for start, stop in zip(starts, stops, strict=True):
            yield slice(int(start), int(stop))

    def __eq__(self, other: object) -> bool:
        """Compare fragment bounds and fields.

        Args:
            other: Object to compare with these fragments.

        Returns:
            Whether the bounds, field names and order, data types, and field
            values match.
        """
        if type(self) is not type(other):
            return NotImplemented
        if self is other:
            return True
        if (tuple(self.fields) != tuple(other.fields)
                or not numpy.array_equal(self.starts, other.starts)
                or not numpy.array_equal(self.stops, other.stops)):
            return False
        for name, left in self.fields.items():
            right = other.fields[name]
            if left.dtype != right.dtype:
                return False
            # Treat NaN and NaT at matching positions as equal.
            if not numpy.array_equal(
                    left, right, equal_nan=left.dtype.kind in 'fmM'):
                return False
        return True


@dataclasses.dataclass(slots=True)
class IndexSelection:
    """Represent an indexer query result grouped by partition.

    The selection contains fragments for each relative partition path.
    Iteration merges overlapping or adjacent intervals, so each selected
    row is read only once. Collections and views can reuse a selection
    across loads.

    Args:
        partitions: Mapping of relative partition paths to their selected
            :class:`~zcollection.indexers.Fragments`.
        partitioning: Partitioning scheme used to convert paths into
            partition keys.
    """
    partitions: dict[str, Fragments]
    partitioning: zcollection.partitioning.Partitioning

    def __iter__(self) -> Iterator[tuple[tuple[tuple[str, int], ...], slice]]:
        """Iterate over the rows to read from each partition.

        Yields:
            A partition key and a local slice. The slices cover each selected
            row once.
        """
        for path, fragments in self.partitions.items():
            key = self.partitioning.parse(path)
            for span in fragments.read_slices():
                yield key, span

    def __eq__(self, other: object) -> bool:
        """Compare two partition selections.

        Args:
            other: Object to compare with this selection.

        Returns:
            Whether the partitioning configuration and the fragments at each
            path match.
        """
        if type(self) is not type(other):
            return NotImplemented
        return (self.partitioning.get_config()
                == other.partitioning.get_config()
                and self.partitions == other.partitions)


def variable_fragments(ds: Dataset, variables: Sequence[str],
                       dimension: str) -> Fragments:
    """Group consecutive rows by the values of variables in a partition.

    Each variable gives a field of the same name. A one-dimensional variable
    has one value per row. A two-dimensional variable has one value at each
    position along its other dimension, so a row can have several values.
    Two-dimensional variables must share this dimension, and their values at
    the same position are indexed together.

    A masked value, NaN, or NaT excludes the entire row for a one-dimensional
    variable, or the corresponding position for a two-dimensional variable.

    Args:
        ds: Dataset containing one partition.
        variables: Names of the variables, in field order.
        dimension: Row dimension used for the fragment bounds.

    Returns:
        :class:`~zcollection.indexers.Fragments` with the field values of
        each group.

    Raises:
        TypeError: If ``dimension`` is ``None`` or ``variables`` is a string.
        ValueError: If ``variables`` is empty or contains duplicate names, or
            if the variables have incompatible dimensions.
    """
    if dimension is None:
        raise TypeError('The row dimension name is required')
    variables = _variable_names(variables)
    selected = [ds[name] for name in variables]
    axes = _variable_axes(selected, dimension)
    if all(axis is None for axis in axes.values()):
        return _row_fragments(selected)
    row_values = {}
    observations = {}
    missing: numpy.bool_ | numpy.ndarray = numpy.ma.nomask
    for variable in selected:
        values = variable.values
        axis = axes[variable.name]
        if axis is None:
            row_values[variable.name] = numpy.asarray(values)
            # A missing 1D component invalidates every position in its row.
            values = values[:, None]
        else:
            # Align all 2D inputs in the same (row, position) order.
            values = numpy.moveaxis(values, axis, 0)
            observations[variable.name] = numpy.asarray(values)
        missing = numpy.ma.mask_or(missing,
                                   _missing_components(values),
                                   shrink=False)

    rows, width = next(iter(observations.values())).shape
    if missing is numpy.ma.nomask:
        # Every position contributes a key. Flatten in row order to keep
        # key components aligned with source row numbers.
        lines = numpy.repeat(numpy.arange(rows), width)
        columns = {
            name: values.ravel()
            for name, values in observations.items()
        }
    else:
        # Use the same valid positions for every component of the key.
        lines, positions = numpy.nonzero(
            ~numpy.broadcast_to(missing, (rows, width)))
        columns = {
            name: values[lines, positions]
            for name, values in observations.items()
        }
    # A change in a 1D key component starts a new interval.
    breaks = _key_boundary_mask(row_values.values()) if row_values else None
    starts, stops, first_observations = _row_interval_indices(
        lines, tuple(columns.values()), breaks)
    # Read each fragment's 2D components from its first observation
    # and its 1D components from its first row.
    fields = {
        name:
        columns[name][first_observations]
        if name in columns else row_values[name][starts]
        for name in variables
    }
    return Fragments(starts, stops, fields)


def _variable_names(variables: Sequence[str]) -> tuple[str, ...]:
    """Validate variable names and return them as a tuple."""
    if isinstance(variables, (str, bytes)):
        raise TypeError(
            'Provide a sequence of variable names, not a string or bytes')
    names = tuple(variables)
    if not names or len(set(names)) != len(names):
        raise ValueError('Supply one or more distinct variable names')
    return names


def _variable_axes(selected, dimension: str) -> dict[str, int | None]:
    """Locate the row axis and validate input dimensions.

    Args:
        selected: Input variables or their metadata.
        dimension: Collection row dimension.

    Returns:
        Variable names mapped to their row axis for 2D inputs and to ``None``
        for 1D inputs.

    Raises:
        ValueError: If a variable does not contain the row dimension exactly
            once, has a rank other than 1 or 2, or the 2D variables do not
            share the same additional dimension.
    """
    axes: dict[str, int | None] = {}
    extra_dimensions = {}
    for variable in selected:
        dims = variable.dimensions
        axis = partition_axis(variable.name, dims, dimension)
        if len(dims) not in (1, 2):
            raise ValueError(
                f"Input variable {variable.name!r} has dimensions {dims!r}; "
                'expected one or two dimensions')
        if len(dims) == 1:
            axes[variable.name] = None
        else:
            axes[variable.name] = axis
            extra_dimensions[variable.name] = dims[1 - axis]
    if len(set(extra_dimensions.values())) > 1:
        raise ValueError(
            'Two-dimensional input variables must share the same additional '
            f"dimension: {extra_dimensions}")
    return axes


def partition_axis(name: str, dimensions: tuple[str, ...],
                   dimension: str) -> int:
    """Return the zero-based row axis; the row dimension must occur once."""
    if dimensions.count(dimension) != 1:
        raise ValueError(
            f"Variable {name!r} has dimensions {dimensions!r}; "
            f"the row dimension {dimension!r} must occur exactly once")
    return dimensions.index(dimension)


def _row_fragments(selected: Sequence[Variable]) -> Fragments:
    """Group consecutive rows with the same complete 1D key."""
    fields = {}
    missing: numpy.bool_ | numpy.ndarray = numpy.ma.nomask
    for variable in selected:
        values = variable.values
        fields[variable.name] = numpy.asarray(values)
        missing = numpy.ma.mask_or(missing,
                                   _missing_components(values),
                                   shrink=False)

    columns = list(fields.values())
    if isinstance(missing, numpy.ndarray):
        # Treat changes in validity as key boundaries without changing
        # the original row offsets.
        columns.append(missing)
    edges = numpy.flatnonzero(_key_boundary_mask(columns))
    starts, stops = edges[:-1], edges[1:]
    if isinstance(missing, numpy.ndarray):
        keep = ~missing[starts]
        starts, stops = starts[keep], stops[keep]
    return Fragments(starts, stops, {
        name: values[starts]
        for name, values in fields.items()
    })


def _row_interval_indices(lines, columns, break_before):
    """Find contiguous intervals of source rows for each key.

    Args:
        lines: Source row of each observation, in nondecreasing order.
        columns: One array per 2D key component, in the same order as ``lines``.
        break_before: Mask marking changes in 1D key components. Entry ``r``
            marks a change between rows ``r - 1`` and ``r`` for ``r >= 1``.
            ``None`` when all components are 2D.

    Returns:
        Three arrays ordered by start row: inclusive starts, exclusive stops
        and the index of each interval's first observation in the input columns.
    """
    # lexsort takes the primary key last and preserves source row order
    # among observations with equal 2D components.
    by_key = numpy.lexsort(columns[::-1])
    rows = lines[by_key]

    # A 2D key change or a gap in source rows starts a new interval.
    boundaries = _key_boundary_mask(column[by_key] for column in columns)
    boundaries[1:-1] |= rows[1:] > rows[:-1] + 1
    if break_before is not None:
        # Apply a 1D key change only on entry to the row. Several
        # observations on that row can share the same complete key.
        boundaries[1:-1] |= (rows[1:] != rows[:-1]) & break_before[rows[1:]]

    edges = numpy.flatnonzero(boundaries)
    first, last = edges[:-1], edges[1:] - 1
    # Restore start-row order and map each first observation back to its
    # position in the input columns.
    by_start = numpy.argsort(rows[first], kind='stable')
    return rows[first[by_start]], rows[last[by_start]] + 1, by_key[
        first[by_start]]


def _missing_components(values: numpy.ndarray):
    """Combine the input mask with the positions of NaN and NaT values.

    Return ``numpy.ma.nomask`` if no mask is present and neither value
    occurs.
    """
    mask = numpy.ma.getmask(values)
    if values.dtype.kind in 'fmM':
        # numpy.isnan also detects NaT in datetime64 and timedelta64 arrays.
        missing = numpy.isnan(numpy.asarray(values))
        if missing.any():
            return numpy.ma.mask_or(mask, missing, shrink=False)
    return mask


def _key_boundary_mask(columns: Iterable[numpy.ndarray]) -> numpy.ndarray:
    """Return a boundary mask marking both ends and all key changes."""
    keys = iter(columns)
    first = next(keys)
    # Compare columns separately to avoid dtype promotion, especially
    # when signed and unsigned integers are mixed.
    edge = numpy.empty(first.size + 1, dtype=bool)
    edge[0] = edge[-1] = True
    changes = edge[1:-1]
    numpy.not_equal(first[1:], first[:-1], out=changes)
    for key in keys:
        changes |= key[1:] != key[:-1]
    return edge
