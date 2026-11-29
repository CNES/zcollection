# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""
Executing operations on partitions
==================================

Use :func:`run` to process partitions and return their names, or
:func:`collect` to return their results and optionally process those results
in the calling process. :func:`run_with_dependencies` allows partitions
to share input tasks.

A terminal task executes the operation for one partition. Input tasks
prepare arguments for terminal tasks or other input tasks.

With Dask, the executor maintains a window of at most ``npartitions``
terminal tasks in flight. Admitting a terminal task registers its future
and reserves a slot until its result is collected. Without Dask, partitions
are processed sequentially in the calling process.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple
from collections.abc import Mapping
import contextlib
from itertools import islice
import traceback
import uuid

import distributed

from . import dask_utils
from ._progress import partition_progress

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    _Submit = Callable[..., distributed.Future[Any]]
    _TaskBuilder = Callable[[_Submit], Iterable[distributed.Future[Any]]]
    _DependencyInputs = Callable[[Callable[..., Any]], Iterable[tuple[Any,
                                                                      ...]]]

#: Maximum number of failed partitions named in a PartitionErrors message.
_NAMED_FAILURES = 10


class PartitionErrors(Exception):
    """Error raised when an operation fails on one or more partitions.

    A failed partition may be partly modified. The message names up to ten
    failed partitions, counts any additional failures, and includes the
    traceback or error message of the first failed partition, in the order
    supplied to the executor.

    Attributes:
        completed: Paths of completed partitions, relative to the collection
            or view. Skipped partitions are omitted.
        failed: Error details as text, keyed by partition path.
        not_attempted: Paths of partitions not attempted.
    """

    def __init__(self, completed: Sequence[str], failed: Mapping[str, str],
                 not_attempted: Sequence[str]) -> None:
        self.completed = tuple(completed)
        self.failed = dict(failed)
        self.not_attempted = tuple(not_attempted)
        total = (len(self.completed) + len(self.failed) +
                 len(self.not_attempted))
        names = ', '.join(list(self.failed)[:_NAMED_FAILURES])
        if len(self.failed) > _NAMED_FAILURES:
            names += f' and {len(self.failed) - _NAMED_FAILURES} others'
        first = next(iter(self.failed.values()), '')
        super().__init__(
            f'{len(self.failed)} of {total} partitions failed: {names}\n\n'
            f'{first}')

    def __reduce__(self) -> tuple[Any, ...]:
        # Pickle reconstructs an exception from ``args``, which contains only
        # the message here.
        return type(self), (self.completed, self.failed, self.not_attempted)


class Skipped:
    """The result of a task that skipped its partition."""


#: Marker returned to skip a partition. Skipped partitions are omitted
#: from results and ``PartitionErrors``.
SKIPPED = Skipped()


class _Failure(NamedTuple):
    """A partition failure represented by a traceback or error message."""
    trace: str


def _call(func: Callable[..., Any],
          *args: Any,
          kwargs: dict[str, Any] | None = None) -> Any:
    """Return the function result or a ``_Failure`` containing the traceback."""
    try:
        return func(*args, **(kwargs or {}))
    except Exception as err:
        return _Failure(''.join(traceback.format_exception(err)))


def _process_result(process_result: Callable[[Any, Any], Any] | None,
                    item: Any, result: Any) -> Any:
    """Apply the optional callback to a successful, non-skipped result."""
    if process_result is None or isinstance(result, (_Failure, Skipped)):
        return result
    return _call(process_result, item, result)


def run(func: Callable[..., Any],
        items: Iterable[Any],
        names: Sequence[str],
        *,
        client: distributed.Client | None,
        npartitions: int | None,
        stop_on_error: bool,
        kwargs: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    """Process each partition with ``func``, one task per partition.

    With Dask, wait for submitted tasks to finish before returning. On error
    or interruption, attempt to wait for them before propagating the
    exception. If cleanup fails or is interrupted, tasks may continue running.

    Args:
        func: Function called for each partition as ``func(item, **kwargs)``.
            Return :data:`SKIPPED` to skip the partition.
        items: Argument passed to ``func`` for each partition.
        names: Partition names, in the order of ``items``.
        client: Dask client, or ``None`` for sequential execution in the
            calling process.
        npartitions: Maximum number of terminal tasks in flight with Dask.
            ``None`` uses the number of workers.
        stop_on_error: Whether to stop submitting partitions after the first
            failure. Already submitted tasks can finish.
        kwargs: Keyword arguments passed to ``func``.

    Returns:
        Names of completed partitions, in the order of ``items``, excluding
        skipped partitions.

    Raises:
        ValueError: If ``npartitions`` is below one.
        PartitionErrors: If a partition fails.
    """
    results = collect(func,
                      items,
                      names,
                      client=client,
                      npartitions=npartitions,
                      stop_on_error=stop_on_error,
                      kwargs=kwargs)
    return tuple(name for name, _ in results)


def collect(
    func: Callable[..., Any],
    items: Iterable[Any],
    names: Sequence[str],
    *,
    client: distributed.Client | None,
    npartitions: int | None,
    stop_on_error: bool,
    kwargs: Mapping[str, Any] | None = None,
    process_result: Callable[[Any, Any], Any] | None = None
) -> tuple[tuple[str, Any], ...]:
    """Process each partition with ``func`` and return its results.

    Uses the execution rules of :func:`run`.

    Args:
        func: Function called for each partition as ``func(item, **kwargs)``.
            Return :data:`SKIPPED` to skip the partition.
        items: Argument passed to ``func`` for each partition.
        names: Partition names, in the order of ``items``.
        client: Dask client, or ``None`` for sequential execution in the
            calling process.
        npartitions: Maximum number of terminal tasks in flight with Dask.
            ``None`` uses the number of workers.
        stop_on_error: Whether to stop submitting partitions after the first
            failure. Already submitted tasks can finish.
        kwargs: Keyword arguments passed to ``func``.
        process_result: Optional function called as ``process_result(item,
            result)`` in the calling process for each successful, non-skipped
            task, including tasks returning ``None``. Its return value replaces
            the task result. Return :data:`SKIPPED` to skip the partition.

    Returns:
        ``(name, result)`` pairs in the order of ``items``, excluding skipped
        partitions.

    Raises:
        ValueError: If ``npartitions`` is below one.
        PartitionErrors: If a partition task or its result processing fails.
    """
    check_npartitions(npartitions)
    # Keep the original items so the result callback can retrieve each one
    # by task index in the calling process.
    partition_items = list(items)
    kwargs = dict(kwargs or {})
    if client is None:
        with partition_progress(len(names)) as advance:
            outcomes = _run_sequential(func, partition_items, stop_on_error,
                                       kwargs, process_result, advance)
    else:
        prefix = getattr(func, '__name__', 'partition')

        def submit_tasks(submit: _Submit) -> Iterable[distributed.Future[Any]]:
            for item in partition_items:
                yield submit(_call,
                             func,
                             item,
                             kwargs=kwargs,
                             key=f'{prefix}-{uuid.uuid4().hex}')

        def finish(index: int, result: Any) -> Any:
            return _process_result(process_result, partition_items[index],
                                   result)

        width = npartitions or dask_utils.dask_workers(client, cores_only=True)
        with partition_progress(len(names)) as advance:
            outcomes = _run_distributed(
                client,
                submit_tasks,
                width,
                stop_on_error,
                advance=advance,
                failed=lambda result: isinstance(result, _Failure),
                process_result=finish if process_result is not None else None)
    return _checked_results(outcomes, names)


def check_npartitions(npartitions: int | None) -> None:
    """Check that ``npartitions`` is ``None`` or at least one.

    Args:
        npartitions: Maximum number of terminal tasks in flight, or ``None``.

    Raises:
        ValueError: If ``npartitions`` is below one.
    """
    if npartitions is not None and npartitions < 1:
        raise ValueError('npartitions must be at least one')


def _indexed_dependency_inputs(
    build_inputs: _DependencyInputs,
    submit: Callable[..., Any],
    partition_count: int,
) -> Iterable[tuple[int, tuple[Any, ...]]]:
    """Index argument tuples, allowing at most one per partition.

    Args:
        build_inputs: Generator function yielding argument tuples.
        submit: Function passed to ``build_inputs`` to submit input tasks.
        partition_count: Expected number of partitions.
    """
    for index, args in enumerate(build_inputs(submit)):
        # Reject an extra tuple before its partition operation can run.
        if index >= partition_count:
            raise ValueError(
                'build_inputs yielded more tuples than partition names '
                f'({partition_count} expected)')
        yield index, args


def run_with_dependencies(
    func: Callable[..., Mapping[str, str]],
    build_inputs: _DependencyInputs,
    names: Sequence[str],
    *,
    client: distributed.Client | None,
    npartitions: int | None,
    stop_on_error: bool,
) -> tuple[str, ...]:
    """Run partition operations that can share input tasks.

    Input tasks must be read-only. Tasks submitted in advance for later
    partitions may still be running when this function returns or raises.
    All writes belong in ``func``.

    To report input failures through :class:`PartitionErrors` in both modes,
    return failure information as input values that ``func`` can report.
    Without Dask, exceptions raised by input tasks propagate directly.

    Args:
        func: Partition operation called as ``func(*args)``. Return an empty
            mapping on success or a mapping of partition names from ``names``
            to error tracebacks. A nonempty mapping reports a failure of the
            terminal task's partition and of any unconfirmed partitions it
            identifies. Other result types are treated as failures.
        build_inputs: Generator function called with ``submit``. Yield one
            argument tuple per partition, in the order of ``names``. With
            Dask, the executor requests a tuple when a slot is available.
            ``submit(task, *args)`` runs an input task immediately in
            sequential mode or submits it to Dask. It accepts positional
            arguments only. Use the returned value or future as an argument
            to a terminal task or another input task.
        names: Partition names, in the order of the argument tuples.
        client: Dask client, or ``None`` for sequential execution in the
            calling process.
        npartitions: Maximum number of terminal tasks in flight with Dask.
            ``None`` uses the number of workers.
        stop_on_error: Whether to stop submitting partitions after the first
            failure. Already submitted tasks can finish.

    Returns:
        Names of completed partitions, in the order of ``names``.

    Raises:
        ValueError: If ``npartitions`` is below one, the builder yields an
            extra tuple, or an otherwise successful run receives too few
            tuples.
        PartitionErrors: If a partition fails.
    """
    check_npartitions(npartitions)
    partition_count = len(names)

    if client is None:

        def execute(task, /, *input_args):
            return task(*input_args)

        results: dict[int, Any] = {}
        inputs = _indexed_dependency_inputs(build_inputs, execute,
                                            partition_count)
        with partition_progress(partition_count) as advance:
            for index, args in inputs:
                result = _check_dependency_result(_call(func, *args))
                results[index] = result
                if advance is not None:
                    advance(bool(result))
                if result and stop_on_error:
                    break
    else:
        width = npartitions or dask_utils.dask_workers(client, cores_only=True)

        def submit_tasks(submit: _Submit) -> Iterable[distributed.Future[Any]]:

            def submit_input(task, /, *input_args):
                # Keep the builder's submit interface positional in both modes.
                return submit(task, *input_args)

            task_inputs = _indexed_dependency_inputs(build_inputs,
                                                     submit_input,
                                                     partition_count)
            for _, task_args in task_inputs:
                yield submit(func, *task_args)

        with partition_progress(partition_count) as advance:
            results = _run_distributed(client,
                                       submit_tasks,
                                       width,
                                       stop_on_error,
                                       advance=advance,
                                       failed=bool,
                                       check_result=_check_dependency_result)
    outcomes = _dependency_outcomes(results, names)
    # Stopping on error may leave the builder only partly consumed. Report
    # partition failures before checking for missing argument tuples.
    completed = _checked_results(outcomes, names)
    if len(results) < partition_count:
        raise ValueError(
            f'build_inputs yielded arguments for {len(results)} of '
            f'{partition_count} partitions')
    return tuple(name for name, _ in completed)


def _check_dependency_result(result: Any) -> Mapping[str, str] | _Failure:
    """Report invalid terminal results as failures of their partition."""
    if isinstance(result, (Mapping, _Failure)):
        return result
    return _Failure('TypeError: Partition operation must return a mapping, '
                    f'got {type(result).__name__}')


def _dependency_outcomes(
    results: Mapping[int, Mapping[str, str] | _Failure],
    names: Sequence[str],
) -> dict[int, _Failure | None]:
    """Convert terminal task results into partition outcomes."""
    # Preserve confirmed writes regardless of the order in which results
    # were collected.
    confirmed = {index for index, result in results.items() if not result}
    outcomes: dict[int, _Failure | None] = dict.fromkeys(confirmed)
    positions = {name: index for index, name in enumerate(names)}
    for index, result in results.items():
        # Attribute exceptions and invalid results to the terminal task's
        # partition. A mapping can also report failures of other partitions.
        errors = {
            names[index]: result.trace
        } if isinstance(result, _Failure) else result
        for name, error_trace in errors.items():
            position = positions.get(name)
            trace = error_trace
            if position is None:
                position = index
                trace = (f'Unknown partition {name!r} in the error report:\n'
                         f'{error_trace}')
            elif position in confirmed:
                # A failed dependency must not invalidate a confirmed success.
                # Attribute the error to the reporting terminal task.
                position = index
                trace = f'Dependency {name!r} failed:\n{error_trace}'
            outcomes.setdefault(position, _Failure(trace))
        if errors and index not in outcomes:
            # A terminal task may report only dependency failures. Its partition
            # must also appear in the failure report.
            name, trace = next(iter(errors.items()))
            outcomes[index] = _Failure(f'Dependency {name!r} failed:\n{trace}')
    return outcomes


def _checked_results(outcomes: Mapping[int, Any],
                     names: Sequence[str]) -> tuple[tuple[str, Any], ...]:
    """Pair successful values with their partition names or report failures."""
    completed: list[tuple[str, Any]] = []
    failed: dict[str, str] = {}
    not_attempted: list[str] = []
    # Iterate over all names so the report follows the original order and
    # includes partitions with no outcome.
    for index, name in enumerate(names):
        if index not in outcomes:
            not_attempted.append(name)
            continue
        value = outcomes[index]
        if isinstance(value, _Failure):
            failed[name] = value.trace
        elif not isinstance(value, Skipped):
            completed.append((name, value))
    if failed:
        raise PartitionErrors([name for name, _ in completed], failed,
                              not_attempted)
    return tuple(completed)


def _wait_and_release(futures: Iterable[distributed.Future[Any]]) -> None:
    """Wait for futures to finish, then release them.

    Suppress ordinary exceptions during cleanup; interruptions propagate.
    """
    pending: list[distributed.Future[Any]] = list(futures)
    with contextlib.suppress(Exception):
        distributed.wait(pending)
        # Release the client's references to these results even if the
        # traceback keeps the Future objects alive after the interruption.
        for future in pending:
            future.release()


def _run_sequential(func: Callable[..., Any], items: list[Any],
                    stop_on_error: bool, kwargs: dict[str, Any],
                    process_result: Callable[[Any, Any], Any] | None,
                    advance: Callable[[bool], None] | None) -> dict[int, Any]:
    """Process partitions sequentially in the calling process."""
    outcomes: dict[int, Any] = {}
    for index, item in enumerate(items):
        result = _call(func, item, kwargs=kwargs)
        result = _process_result(process_result, item, result)
        outcomes[index] = result
        if advance is not None:
            advance(isinstance(result, _Failure))
        if stop_on_error and isinstance(result, _Failure):
            break
    return outcomes


def _run_distributed(
    client: distributed.Client,
    build_tasks: _TaskBuilder,
    width: int,
    stop_on_error: bool,
    *,
    advance: Callable[[bool], None] | None,
    failed: Callable[[Any], bool],
    process_result: Callable[[int, Any], Any] | None = None,
    check_result: Callable[[Any], Any] | None = None,
) -> dict[int, Any]:
    """Execute terminal tasks with Dask, up to ``width`` in flight.

    Fill the execution window, then collect results as tasks finish. When
    further submissions are allowed, admit the next terminal task before
    processing the current result in the calling process.

    On error or interruption in the execution loop, attempt to wait for
    terminal tasks in flight and tasks submitted since the last admission
    before propagating the exception. A second interruption stops the wait.

    Args:
        client: Dask client.
        build_tasks: Generator function called with ``submit``. Use it to
            submit all tasks, and yield only terminal task futures. Pass an
            input task's future as an argument to any task that depends on
            it. For example, submit one read and pass its future to two
            writes, yielding each write's future.
        width: Maximum number of terminal tasks in flight.
        stop_on_error: Whether to stop admitting terminal tasks after the
            first failure. Already admitted tasks can finish.
        advance: Optional callback receiving the failure status of each
            terminal task after its result has been processed and recorded.
        failed: Function determining whether a result represents a failure.
        process_result: Optional function called with the task index and
            result in the calling process. Its return value replaces the
            result and is checked for failure.
        check_result: Optional function validating or normalizing each result
            before checking for failure and admitting the next task.

    Returns:
        Results keyed by the zero-based position of each terminal task's
        future in the generator.
    """
    outcomes: dict[int, Any] = {}
    # Each terminal task occupies a slot until its result is collected.
    in_flight: dict[distributed.Future[Any], int] = {}
    # Track new submissions separately so cleanup can also wait for tasks
    # submitted during an admission that fails or is interrupted.
    submitted: list[distributed.Future[Any]] = []
    # Use the client's event loop for completion notifications.
    # Iterating over finished waits for the next completed future.
    finished = distributed.as_completed(loop=client.loop)

    def submit(task, *args, key=None, **kwargs):
        submitted_future = client.submit(task,
                                         *args,
                                         key=key,
                                         pure=False,
                                         **kwargs)
        submitted.append(submitted_future)
        return submitted_future

    def admit(indexed_future: tuple[int, distributed.Future[Any]]) -> None:
        """Register a terminal task and reserve its slot until collection."""
        task_index, task_future = indexed_future
        in_flight[task_future] = task_index
        finished.add(task_future)
        # Dask tracks the dependencies of the admitted terminal task. Clear
        # the temporary list; input tasks submitted for later partitions may
        # continue running after an interruption.
        submitted.clear()

    try:
        tasks = enumerate(build_tasks(submit))
        # Fill the initial window before checking for failures.
        for initial_task in islice(tasks, width):
            admit(initial_task)
        stopped = False
        while in_flight:
            future = next(finished)
            result = _call(future.result)
            index = in_flight.pop(future)
            # The result is now local. Release the future so Dask can
            # discard the worker's copy when it is no longer needed.
            future.release()
            if check_result is not None:
                result = check_result(result)
            stopped = stopped or (stop_on_error and failed(result))
            # Admit the next task, if allowed, so Dask can keep working during
            # result processing. A callback failure is detected after this step.
            next_task = None if stopped else next(tasks, None)
            if next_task is not None:
                admit(next_task)
            if process_result is not None:
                result = process_result(index, result)
                stopped = stopped or (stop_on_error and failed(result))
            outcomes[index] = result
            if advance is not None:
                advance(failed(result))
    except BaseException:
        # distributed.wait uses the current client.
        with client.as_current():
            _wait_and_release(set(in_flight).union(submitted))
        raise
    return outcomes
