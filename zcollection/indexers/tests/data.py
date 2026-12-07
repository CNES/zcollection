# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Source rows and expected selections for cycle and pass tests."""

import dataclasses

import numpy
import xarray

PAIR = ('cycle_number', 'pass_number')
D1, D2, D3 = (f"year=2020/month=01/day={day:02d}" for day in (1, 2, 3))
C1, C2 = 'cycle_number=1', 'cycle_number=2'
G1, G2 = f"{C1}/pass_number=3", f"{C2}/pass_number=3"
P1, P2 = f"{C1}/pass_number=4", f"{C2}/pass_number=4"


def dataset(rows):
    ids, days, cycles, passes = zip(*rows, strict=True)
    times = numpy.datetime64('2020-01-01') + (numpy.array(days) -
                                              1).astype('timedelta64[D]')
    return xarray.Dataset({
        'source_id': ('line', numpy.array(ids, dtype='int64')),
        'time':
        ('line', times + numpy.arange(len(ids)).astype('timedelta64[m]')),
        'cycle_number': ('line', numpy.array(cycles, dtype='int32')),
        'pass_number': ('line', numpy.array(passes, dtype='int32')),
    })


def orbits():
    return dataset([
        (100, 1, 1, 3),
        (101, 1, 1, 4),
        (102, 2, 1, 4),
        (103, 2, 1, 5),
        (104, 2, 2, 3),
        (105, 2, 2, 4),
        (106, 2, 2, 4),
        (107, 3, 2, 5),
    ])


@dataclasses.dataclass(frozen=True)
class Expected:
    """Expected fragment records, partition paths and loaded source IDs."""
    records: tuple
    partitions: tuple
    ids: tuple


PASS4_IDS = (101, 102, 105, 106)
PASS4 = {
    'date':
    Expected(((D1, 1, 2, 1, 4), (D2, 0, 1, 1, 4), (D2, 3, 5, 2, 4)), (D1, D2),
             PASS4_IDS),
    'cycle':
    Expected(((C1, 1, 3, 1, 4), (C2, 1, 3, 2, 4)), (C1, C2), PASS4_IDS),
    'pair':
    Expected(((P1, 0, 2, 1, 4), (P2, 0, 2, 2, 4)), (P1, P2), PASS4_IDS),
    'group':
    Expected(((G1, 1, 3, 1, 4), (G2, 1, 3, 2, 4)), (G1, G2), PASS4_IDS),
}
EMPTY = Expected((), (), ())


def assert_selection(expected, records, partitions, ids):
    # Sort fragments and partition paths to ignore their order, but check
    # loaded rows in order.
    assert sorted(records) == sorted(expected.records)
    assert sorted(partitions) == sorted(expected.partitions)
    assert tuple(ids) == expected.ids
