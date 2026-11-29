# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Tests of partition execution with and without shared input tasks."""
from __future__ import annotations

from typing import TYPE_CHECKING
import functools
import json
import os
import pickle
import time
from unittest import mock
import uuid

import dask.config
import dask.distributed
import pytest

from .. import execution, progress
from .cluster import dask_client, dask_cluster  # noqa: F401

if TYPE_CHECKING:
    import pathlib

NAMES = tuple(f'p{index}' for index in range(10))


@pytest.fixture(params=['sequential', 'distributed'])
def client(request):
    """Run without Dask, or with the client of the test cluster."""
    if request.param == 'sequential':
        return None
    return request.getfixturevalue('dask_client')


def record(item: int,
           *,
           track: str,
           fail: tuple[int, ...] = (),
           delay: float = 0.0) -> None:
    """Fail for items in `fail`; otherwise sleep and record the call."""
    start = time.time()
    if item in fail:
        raise ValueError(f'item {item} failed')
    time.sleep(delay)
    with open(os.path.join(track, uuid.uuid4().hex), 'w') as stream:
        json.dump([item, start, time.time()], stream)


def recorded(track: pathlib.Path) -> list[tuple[int, float, float]]:
    """Return the item, start and stop of each recorded call."""
    return [
        tuple(json.loads(path.read_text()))  # type: ignore[misc]
        for path in track.iterdir()
    ]


def items(track: pathlib.Path) -> list[int]:
    """Return the items of the recorded calls."""
    return sorted(item for item, _, _ in recorded(track))


def peak(calls: list[tuple[int, float, float]]) -> int:
    """Return the maximum number of concurrent calls."""
    events = sorted([(start, 1)
                     for _, start, _ in calls] + [(stop, -1)
                                                  for _, _, stop in calls])
    current = largest = 0
    for _, change in events:
        current += change
        largest = max(largest, current)
    return largest


def test_window_bounds_the_partitions_in_flight(client, tmp_path) -> None:
    """At most `npartitions` partitions run concurrently (one without Dask)."""
    written = execution.run(functools.partial(record,
                                              track=str(tmp_path),
                                              delay=0.05),
                            range(10),
                            NAMES,
                            client=client,
                            npartitions=3,
                            stop_on_error=True)

    assert written == NAMES
    assert peak(recorded(tmp_path)) <= (3 if client else 1)


def test_npartitions_below_one_is_refused() -> None:
    """``npartitions`` below one is refused."""
    with pytest.raises(ValueError, match='npartitions'):
        execution.run(print,
                      range(10),
                      NAMES,
                      client=None,
                      npartitions=0,
                      stop_on_error=True)


def test_collect_returns_values_in_input_order(client) -> None:
    """Results follow the order of ``items``, excluding skipped partitions."""
    values = {'full': (3, 5), 'empty': (), 'skip': execution.SKIPPED}
    results = execution.collect(values.get,
                                ('full', 'skip', 'empty', 'missing'),
                                ('p3', 'p1', 'p2', 'p0'),
                                client=client,
                                npartitions=2,
                                stop_on_error=True)
    assert results == (('p3', (3, 5)), ('p2', ()), ('p0', None))


def test_collect_reports_empty_result_as_completed(client) -> None:
    """A partition whose task returns an empty result counts as completed."""
    values = {'empty': (), 'skip': execution.SKIPPED}
    with pytest.raises(execution.PartitionErrors) as info:
        execution.collect(values.__getitem__,
                          ('empty', 'skip', 'missing', 'later'),
                          NAMES[:4],
                          client=client,
                          npartitions=1,
                          stop_on_error=True)
    assert info.value.completed == ('p0', )
    assert tuple(info.value.failed) == ('p2', )
    assert info.value.not_attempted == ('p3', )


def test_progress_counts_skips_and_failures(client) -> None:
    """Count skips and failures; leave the bar incomplete on early stop."""
    values = {'skip': execution.SKIPPED}
    with mock.patch('tqdm.auto.tqdm') as factory:
        with pytest.raises(execution.PartitionErrors), progress():
            execution.run(values.__getitem__, ('skip', 'fail', 'later'),
                          NAMES[:3],
                          client=client,
                          npartitions=1,
                          stop_on_error=True)
        factory.assert_called_once()
        assert factory.call_args.kwargs['total'] == 3
        bar = factory.return_value
        assert bar.update.call_count == 2
        bar.set_postfix_str.assert_called_once_with('❌ 1 failed',
                                                    refresh=False)
        bar.close.assert_called_once_with()
        execution.run(str, (0, ),
                      NAMES[:1],
                      client=client,
                      npartitions=1,
                      stop_on_error=True)
        factory.assert_called_once()


def test_progress_shows_task_and_result_failures(client) -> None:
    """Advance for every outcome and count task and result-processing errors."""
    values = {'ok': '1', 'skip': execution.SKIPPED, 'invalid': 'bad'}
    with mock.patch('tqdm.auto.tqdm') as factory, progress():
        with pytest.raises(execution.PartitionErrors) as info:
            execution.collect(values.__getitem__,
                              ('ok', 'skip', 'missing', 'invalid'),
                              NAMES[:4],
                              client=client,
                              npartitions=1,
                              stop_on_error=False,
                              process_result=lambda _, result: int(result))
    assert tuple(info.value.failed) == NAMES[2:4]
    bar = factory.return_value
    assert bar.update.call_count == 4
    assert bar.set_postfix_str.call_args_list == [
        mock.call('❌ 1 failed', refresh=False),
        mock.call('❌ 2 failed', refresh=False),
    ]


def test_progress_counts_only_terminal_tasks(client) -> None:
    """Advance the bar only for terminal tasks."""

    def build_inputs(submit):
        shared = submit(dict)
        yield (shared, )
        yield (shared, )

    with mock.patch('tqdm.auto.tqdm') as factory, progress():
        execution.run_with_dependencies(dict,
                                        build_inputs,
                                        NAMES[:2],
                                        client=client,
                                        npartitions=2,
                                        stop_on_error=True)
    factory.assert_called_once()
    assert factory.call_args.kwargs['total'] == 2
    assert factory.return_value.update.call_count == 2
    factory.return_value.set_postfix_str.assert_not_called()


def test_progress_drains_in_flight_tasks(dask_client) -> None:  # noqa: F811
    """Count both in-flight tasks even when the first result is a failure."""
    with mock.patch('tqdm.auto.tqdm') as factory, progress():
        with pytest.raises(execution.PartitionErrors) as info:
            execution.run(int,
                          NAMES[:3],
                          NAMES[:3],
                          client=dask_client,
                          npartitions=2,
                          stop_on_error=True)
    assert info.value.not_attempted == NAMES[2:3]
    factory.assert_called_once()
    assert factory.call_args.kwargs['total'] == 3
    assert factory.return_value.update.call_count == 2


@pytest.mark.parametrize('fail_on_create', [True, False],
                         ids=['open', 'update'])
def test_display_failure_allows_writes(client, tmp_path,
                                       fail_on_create) -> None:
    """All partitions are written when the progress display fails."""
    with mock.patch('tqdm.auto.tqdm') as factory, progress():
        bar = factory.return_value
        failing_call = factory if fail_on_create else bar.update
        failing_call.side_effect = BrokenPipeError()
        written = execution.run(record,
                                range(3),
                                NAMES[:3],
                                client=client,
                                npartitions=1,
                                stop_on_error=True,
                                kwargs={'track': str(tmp_path)})
    assert written == NAMES[:3]
    assert items(tmp_path) == [0, 1, 2]
    failing_call.assert_called_once()
    if not fail_on_create:
        bar.close.assert_called_once_with()


def test_close_failure_preserves_partition_error(client) -> None:
    """Preserve the partition error if closing the progress bar fails."""
    with mock.patch('tqdm.auto.tqdm') as factory, progress():
        factory.return_value.close.side_effect = OSError('log full')
        with pytest.raises(execution.PartitionErrors) as info:
            execution.run(int, ('1', 'bad', '3'),
                          NAMES[:3],
                          client=client,
                          npartitions=1,
                          stop_on_error=True)
    factory.return_value.close.assert_called_once_with()
    assert info.value.completed == NAMES[:1]
    assert 'ValueError' in info.value.failed[NAMES[1]]
    assert info.value.not_attempted == NAMES[2:3]


def test_collect_processes_successful_results_in_the_caller(client) -> None:
    """Process successful results in the caller and omit skipped results."""
    values = {'a': None, 'b': execution.SKIPPED, 'c': 10, 'd': 20}
    received = {}

    def process(item, result):
        received[item] = result
        return execution.SKIPPED if item == 'c' else (item, result)

    results = execution.collect(values.__getitem__,
                                values,
                                NAMES[:4],
                                client=client,
                                npartitions=2,
                                stop_on_error=True,
                                process_result=process)
    assert received == {'a': None, 'c': 10, 'd': 20}
    assert results == (('p0', ('a', None)), ('p3', ('d', 20)))


@pytest.mark.parametrize('stop_on_error', [False, True])
def test_collect_reports_task_and_result_errors(client, stop_on_error) -> None:
    """Report errors from both partition tasks and result processing."""
    values = {'a': 2, 'b': 0, 'd': 4}

    def reciprocal(item, result):
        return 1 / result

    with pytest.raises(execution.PartitionErrors) as info:
        execution.collect(values.__getitem__, ('a', 'b', 'c', 'd'),
                          NAMES[:4],
                          client=client,
                          npartitions=1,
                          stop_on_error=stop_on_error,
                          process_result=reciprocal)

    error = info.value
    assert 'ZeroDivisionError' in error.failed['p1']
    if stop_on_error and client is None:
        assert error.completed == ('p0', )
        assert tuple(error.failed) == ('p1', )
        assert error.not_attempted == ('p2', 'p3')
    else:
        # With Dask, item c is submitted before item b's result is processed.
        assert 'KeyError' in error.failed['p2']
        assert tuple(error.failed) == ('p1', 'p2')
        assert error.completed == (('p0', ) if stop_on_error else ('p0', 'p3'))
        assert error.not_attempted == (('p3', ) if stop_on_error else ())


def test_run_with_dependencies_reuses_an_input(client, tmp_path) -> None:
    """Reuse the result of one input task in two terminal tasks."""
    track = str(tmp_path)

    def prepare():
        record(10, track=track)
        return 10

    def build_inputs(submit):
        shared = submit(prepare)
        yield shared, 1
        yield shared, 2

    def write(shared, offset):
        record(shared + offset, track=track)
        return {}

    assert execution.run_with_dependencies(write,
                                           build_inputs,
                                           NAMES[:2],
                                           client=client,
                                           npartitions=1,
                                           stop_on_error=True) == NAMES[:2]
    assert items(tmp_path) == [10, 11, 12]


def test_run_with_dependencies_input_submit_is_positional(client) -> None:
    """Reject keyword arguments in input task submissions in both modes."""

    def build_inputs(submit):
        yield (submit(dict, scale=2), )

    with pytest.raises(TypeError, match="unexpected keyword argument 'scale'"):
        execution.run_with_dependencies(dict,
                                        build_inputs,
                                        NAMES[:1],
                                        client=client,
                                        npartitions=1,
                                        stop_on_error=True)


def test_run_with_dependencies_rejects_incomplete_inputs(client) -> None:
    """Reject too few argument tuples from the input builder."""

    def build_inputs(_submit):
        yield ({}, )

    with pytest.raises(ValueError, match='arguments for 1 of 3 partitions'):
        execution.run_with_dependencies(dict,
                                        build_inputs,
                                        NAMES[:3],
                                        client=client,
                                        npartitions=1,
                                        stop_on_error=True)


def test_run_with_dependencies_rejects_extra_inputs(client, tmp_path) -> None:
    """Reject extra argument tuples before executing their terminal tasks."""
    track = str(tmp_path)

    def build_inputs(_submit):
        yield (0, )
        yield (1, )

    def write(item):
        record(item, track=track)
        return {}

    with pytest.raises(ValueError, match='more tuples than partition names'):
        execution.run_with_dependencies(write,
                                        build_inputs,
                                        NAMES[:1],
                                        client=client,
                                        npartitions=1,
                                        stop_on_error=True)

    assert items(tmp_path) == [0]


@pytest.mark.parametrize('stop_on_error', [True, False])
def test_run_with_dependencies_reports_invalid_result(client,
                                                      stop_on_error) -> None:
    """Treat invalid terminal task results as failures for ``stop_on_error``."""

    def build_inputs(_submit):
        yield ({}, )
        yield (None, )
        yield ({}, )

    def write(result):
        return result

    with pytest.raises(execution.PartitionErrors,
                       match='got NoneType') as info:
        execution.run_with_dependencies(write,
                                        build_inputs,
                                        NAMES[:3],
                                        client=client,
                                        npartitions=1,
                                        stop_on_error=stop_on_error)

    assert info.value.completed == (('p0', ) if stop_on_error else
                                    ('p0', 'p2'))
    assert tuple(info.value.failed) == ('p1', )
    assert info.value.not_attempted == (('p2', ) if stop_on_error else ())


@pytest.mark.parametrize(('stop_on_error', 'completed', 'not_attempted'), [
    (True, ('p0', ), ('p3', )),
    (False, ('p0', 'p3'), ()),
])
def test_run_with_dependencies_reports_shared_failure(client, stop_on_error,
                                                      completed,
                                                      not_attempted) -> None:
    """Report shared failures even for partitions not yet processed."""
    failure = 'shared input failed'

    def build_inputs(submit):
        yield ({}, )
        shared = submit(dict, {'p2': failure, 'p1': failure})
        yield (shared, )
        yield (shared, )
        yield ({}, )

    with (mock.patch('tqdm.auto.tqdm') as factory, progress(),
          pytest.raises(execution.PartitionErrors, match=failure) as info):
        execution.run_with_dependencies(dict,
                                        build_inputs,
                                        NAMES[:4],
                                        client=client,
                                        npartitions=1,
                                        stop_on_error=stop_on_error)

    assert info.value.completed == completed
    assert tuple(info.value.failed.items()) == (
        ('p1', failure),
        ('p2', failure),
    )
    assert info.value.not_attempted == not_attempted
    # One failed terminal task can account for several failed partitions.
    count = 1 if stop_on_error else 2
    assert factory.return_value.set_postfix_str.call_args_list == [
        mock.call(f'❌ {n} failed', refresh=False) for n in range(1, count + 1)
    ]


def test_run_with_dependencies_reports_unknown_partition(client) -> None:
    """Report failures for unknown partitions under the reporting task."""
    path = '/collection/p1'
    failure = 'could not read partition'

    def build_inputs(_submit):
        yield ({}, )
        yield ({path: failure}, )
        yield ({}, )

    with pytest.raises(execution.PartitionErrors,
                       match='Unknown partition') as info:
        execution.run_with_dependencies(dict,
                                        build_inputs,
                                        NAMES[:3],
                                        client=client,
                                        npartitions=1,
                                        stop_on_error=True)

    assert info.value.completed == ('p0', )
    assert info.value.failed == {
        'p1': f'Unknown partition {path!r} in the error report:\n{failure}'
    }
    assert info.value.not_attempted == ('p2', )


@pytest.mark.parametrize('failed_first', [False, True])
def test_dependency_outcomes_preserve_confirmed_write(failed_first) -> None:
    """Report dependency failures without overriding confirmed writes."""
    failure = 'could not read partition'
    results = [(0, {}), (1, {'p0': failure})]
    if failed_first:
        results.reverse()
    names = NAMES[:3]

    outcomes = execution._dependency_outcomes(dict(results), names)
    with pytest.raises(execution.PartitionErrors, match=failure) as info:
        execution._checked_results(outcomes, names)

    assert info.value.completed == ('p0', )
    assert info.value.failed == {'p1': f"Dependency 'p0' failed:\n{failure}"}
    assert info.value.not_attempted == ('p2', )


def test_dependency_outcomes_report_blocked_operation_and_dependency() -> None:
    """Report both the failed dependency and the operation it blocked."""
    failure = 'could not read partition'
    names = NAMES[:3]

    outcomes = execution._dependency_outcomes({0: {'p1': failure}}, names)
    with pytest.raises(execution.PartitionErrors, match=failure) as info:
        execution._checked_results(outcomes, names)

    assert info.value.completed == ()
    assert info.value.failed == {
        'p0': f"Dependency 'p1' failed:\n{failure}",
        'p1': failure,
    }
    assert info.value.not_attempted == ('p2', )


@pytest.mark.parametrize(
    ('stop_on_error', 'completed', 'failed', 'not_attempted'), [
        (True, NAMES[:3], ['p3'], NAMES[4:]),
        (False, NAMES[:3] + NAMES[4:6] + NAMES[7:], ['p3', 'p6'], ()),
    ])
def test_report(client, tmp_path, stop_on_error, completed, failed,
                not_attempted) -> None:
    """The error gives the partitions completed, failed and not attempted,
    in the order of the operation, and the traceback of the first failure."""
    with pytest.raises(execution.PartitionErrors) as info:
        execution.run(functools.partial(record,
                                        track=str(tmp_path),
                                        fail=(3, 6)),
                      range(10),
                      NAMES,
                      client=client,
                      npartitions=1,
                      stop_on_error=stop_on_error)

    errors = info.value
    assert errors.completed == completed
    assert list(errors.failed) == failed
    assert 'ValueError: item 3 failed' in errors.failed['p3']
    assert errors.not_attempted == not_attempted
    assert items(tmp_path) == [int(name[1:]) for name in completed]
    assert errors.failed['p3'] in str(errors)
    copy = pickle.loads(pickle.dumps(errors))
    assert (copy.completed, copy.failed,
            copy.not_attempted) == (errors.completed, errors.failed,
                                    errors.not_attempted)


def test_returns_once_the_tasks_in_flight_finish(
        dask_client,  # noqa: F811
        tmp_path,
        monkeypatch) -> None:
    """After a failure, the tasks already running finish before the error
    reaches the caller."""
    release = tmp_path.parent / f'{tmp_path.name}.release'

    class ReleasingAsCompleted(dask.distributed.as_completed):
        """Release waiting tasks when ``run`` receives a completed task."""

        def __next__(self):
            future = super().__next__()
            release.touch()
            return future

    monkeypatch.setattr(execution.distributed, 'as_completed',
                        ReleasingAsCompleted)
    try:
        with pytest.raises(execution.PartitionErrors) as info:
            execution.run(functools.partial(record_on_release,
                                            track=str(tmp_path),
                                            release=str(release),
                                            fail=(0, )),
                          range(10),
                          NAMES,
                          client=dask_client,
                          npartitions=4,
                          stop_on_error=True)
    finally:
        release.touch()

    assert info.value.completed == NAMES[1:4]
    assert info.value.not_attempted == NAMES[4:]


class InterruptedAsCompleted(dask.distributed.as_completed):
    """Raise KeyboardInterrupt when the first task finishes."""

    def __next__(self):
        super().__next__()
        raise KeyboardInterrupt


def interrupt(*args, **kwargs) -> None:
    """Raise KeyboardInterrupt."""
    raise KeyboardInterrupt


def record_on_release(item: int,
                      *,
                      track: str,
                      release: str,
                      fail: tuple[int, ...] = ()) -> None:
    """Pass item zero to `record` immediately and the other items once the
    release file exists."""
    if item:
        deadline = time.monotonic() + 30
        while not os.path.exists(release):
            if time.monotonic() > deadline:
                raise TimeoutError('The test did not release the tasks')
            time.sleep(0.01)
    record(item, track=track, fail=fail)


@pytest.mark.parametrize('twice', [False, True])
def test_interruption(
        dask_client,  # noqa: F811
        tmp_path,
        monkeypatch,
        twice) -> None:
    """A first interruption reaches the caller once the tasks in flight
    finish; a second one, during that wait, reaches it at once."""
    monkeypatch.setattr(execution.distributed, 'as_completed',
                        InterruptedAsCompleted)
    if twice:
        monkeypatch.setattr(execution.distributed, 'wait', interrupt)
    release = tmp_path.parent / f'{tmp_path.name}.release'
    callback = (functools.partial(
        record_on_release, track=str(tmp_path), release=str(release)) if twice
                else functools.partial(record, track=str(tmp_path), delay=0.5))
    try:
        with pytest.raises(KeyboardInterrupt):
            execution.run(callback,
                          range(10),
                          NAMES,
                          client=dask_client,
                          npartitions=4,
                          stop_on_error=True)

        if twice:
            assert items(tmp_path) == [0]
        else:
            assert items(tmp_path) == [0, 1, 2, 3]
    finally:
        release.touch()


def test_run_with_dependencies_waits_for_input_on_interruption(
        dask_client,  # noqa: F811
        tmp_path,
        monkeypatch) -> None:
    """Wait for inputs when interrupted before terminal task submission."""
    release = tmp_path.parent / f'{tmp_path.name}.release'
    wait = dask.distributed.wait
    prepare = functools.partial(record_on_release,
                                track=str(tmp_path),
                                release=str(release))
    preparations = []
    waited_for = []

    def build_inputs(submit):
        preparations.append(submit(prepare, 1))
        raise KeyboardInterrupt

    def release_and_wait(futures):
        waited_for.extend(futures)
        release.touch()
        return wait(futures)

    monkeypatch.setattr(execution.distributed, 'wait', release_and_wait)
    try:
        with pytest.raises(KeyboardInterrupt):
            execution.run_with_dependencies(dict,
                                            build_inputs,
                                            NAMES[:1],
                                            client=dask_client,
                                            npartitions=1,
                                            stop_on_error=True)
        assert waited_for == preparations
        assert items(tmp_path) == [1]
    finally:
        release.touch()


def exit_on_one(item: int) -> None:
    """End the worker process running the item one."""
    if item == 1:
        os._exit(1)


def test_a_lost_worker_is_reported_on_its_partition() -> None:
    """When a worker dies, its partition is reported as failed."""
    with dask.config.set({'distributed.scheduler.allowed-failures': 0}):
        with dask.distributed.LocalCluster(n_workers=2,
                                           threads_per_worker=1,
                                           processes=True,
                                           dashboard_address=':0') as cluster:
            with dask.distributed.Client(cluster) as lost_client:
                with pytest.raises(execution.PartitionErrors) as info:
                    execution.run(exit_on_one,
                                  range(3),
                                  NAMES[:3],
                                  client=lost_client,
                                  npartitions=1,
                                  stop_on_error=False)

    assert info.value.completed == ('p0', 'p2')
    assert list(info.value.failed) == ['p1']
