# Copyright (c) 2026 CNES
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.
"""Optional progress reporting for partition operations."""
from __future__ import annotations

from typing import TYPE_CHECKING
from contextlib import contextmanager, suppress
from contextvars import ContextVar

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from tqdm import tqdm

# Scope progress reporting to the current context. Each execution creates
# a separate bar, so nested operations have independent counters.
_bar_factory: ContextVar[type[tqdm] | None] = ContextVar(
    'zcollection_progress', default=None)

_BAR_FORMAT = ('{desc}: {percentage:3.0f}%|{bar}| '
               '{n_fmt}/{total_fmt} [{elapsed}]{postfix}')


@contextmanager
def progress() -> Iterator[None]:
    """Display progress bars for partition operations within a context.

    Each supported operation displays a progress bar when there are partitions
    to process. If a partition fails, the bar shows the number of failures.
    The optional tqdm dependency is required.
    See :doc:`/progress` for installation and supported operations.

    Example:
        Display progress while inserting a dataset::

            with zcollection.progress():
                collection.insert(data)

    Returns:
        Context manager enabling progress reporting within the block.

    Raises:
        ImportError: If the optional tqdm dependency is missing.
    """
    try:
        from tqdm.auto import tqdm as auto_tqdm
    except ModuleNotFoundError as exc:
        # Preserve the original diagnostic if an installed tqdm fails to
        # import one of its own dependencies.
        if exc.name != 'tqdm':
            raise
        raise ImportError("Install 'zcollection[progress]' to display "
                          'partition progress.') from exc

    token = _bar_factory.set(auto_tqdm)
    try:
        yield
    finally:
        _bar_factory.reset(token)


@contextmanager
def partition_progress(total: int) -> Iterator[Callable[[bool], None] | None]:
    """Create a progress bar and yield its update callback.

    Args:
        total: Number of partitions selected for this execution. Input tasks
            do not contribute to this count.

    Yields:
        Callback accepting a boolean failure flag for each terminal task,
        or ``None`` if the display is disabled or unavailable.
    """
    factory = _bar_factory.get()
    bar = None
    if factory is not None and total:
        with suppress(Exception):
            bar = factory(total=total,
                          unit='partition',
                          bar_format=_BAR_FORMAT)
    if bar is None:
        yield None
        return

    update: Callable[[], object] | None = bar.update
    set_postfix = bar.set_postfix_str
    failures = 0

    def advance(failed: bool) -> None:
        """Advance the bar and update the failure count when needed."""
        nonlocal failures, update
        if update is not None:
            # Display backends can raise different exceptions. Disable progress
            # updates on failure without interrupting partition processing.
            try:
                if failed:
                    failures += 1
                    set_postfix(f'❌ {failures} failed', refresh=False)
                update()
            except Exception:
                update = None

    # Exceptions raised at the yield belong to the partition operation.
    # Only display calls may fail silently.
    try:
        yield advance
    finally:
        # Closing the bar must not change the outcome of the operation.
        with suppress(Exception):
            bar.close()
