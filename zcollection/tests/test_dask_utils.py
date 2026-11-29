# Copyright (c) 2023 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""
Testing utilities
=================
"""
import dask.distributed
import pytest

from .. import dask_utils
from .cluster import dask_client, dask_cluster  # noqa: F401


@pytest.mark.filterwarnings('ignore:Port \\d+ is already in use.*')
def test_get_client_with_no_cluster():
    """Test the get_client function with no cluster."""
    with dask_utils.get_client() as client:
        assert isinstance(client, dask.distributed.Client)


def test_get_client_with_cluster(
        dask_client,  # noqa: F811
):
    """Test the get_client function with a cluster.

    The existing client is reused, and its owner remains responsible for
    closing it.
    """
    assert dask_utils.get_client() is dask_client


def test_dask_workers(
        dask_client,  # noqa: F811
):
    """Test the dask_workers function."""
    assert dask_utils.dask_workers(dask_client, cores_only=True) == len(
        dask_client.ncores())
    assert dask_utils.dask_workers(dask_client, cores_only=False) == sum(
        item for item in dask_client.nthreads().values())
