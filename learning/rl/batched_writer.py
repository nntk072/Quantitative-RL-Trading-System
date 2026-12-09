"""Batched, bounded background writes for ledger and telemetry records.

The producer (the step loop) calls :meth:`BatchedRecordWriter.submit`, which
enqueues one record in constant time. A single background thread drains the
bounded queue and hands the sink batches of at most ``batch_size`` records, in
submission order. The queue holds at most ``max_pending`` records. When it is
full, ``submit`` waits up to ``put_timeout_s`` and then raises
:class:`WriterBackpressureError`, so the producer sees the pressure. A record is
never dropped silently. A sink failure stops further delivery, and the failure
is raised by the next ``submit``, ``flush`` or ``close``. The records that the
failure rejected are counted in :attr:`BatchedRecordWriter.rejected`.

The writer assumes one producer thread. ``submit``, ``flush`` and ``close`` are
not safe to call concurrently from several threads.
"""

from __future__ import annotations

import math
import queue
import threading
from collections.abc import Callable
from types import TracebackType
from typing import Any, Final, Generic, TypeVar

T = TypeVar("T")

_STOP: Final = object()


class WriterBackpressureError(RuntimeError):
    """Raised when the pending queue stays full for the whole put timeout."""


class WriterFailedError(RuntimeError):
    """Raised when the sink failed; the original exception is chained as the cause."""


class BatchedRecordWriter(Generic[T]):
    """Write records in order from a background thread, in bounded batches."""

    def __init__(
        self,
        sink: Callable[[list[T]], None],
        *,
        batch_size: int,
        max_pending: int,
        put_timeout_s: float,
        name: str = "batched-record-writer",
    ) -> None:
        """Validate the bounds and start the writer thread.

        Args:
            sink: Callable that receives one non-empty batch of records in submission order.
            batch_size: Maximum records per sink call.
            max_pending: Maximum records waiting in the queue. Must be at least ``batch_size``.
            put_timeout_s: Seconds that ``submit`` waits for queue space before it raises.
            name: Thread name, for diagnostics.

        Raises:
            ValueError: If a bound is not positive, the queue is smaller than a batch, or
                the timeout is negative or not finite.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if max_pending < batch_size:
            raise ValueError(
                f"max_pending ({max_pending}) must be at least batch_size ({batch_size})"
            )
        if not math.isfinite(put_timeout_s) or put_timeout_s < 0.0:
            raise ValueError(f"put_timeout_s must be finite and non-negative, got {put_timeout_s}")
        self._sink = sink
        self._batch_size = batch_size
        self._put_timeout_s = put_timeout_s
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_pending)
        self._lock = threading.Lock()
        self._error: BaseException | None = None
        self._closed = False
        self._submitted = 0
        self._written = 0
        self._rejected = 0
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    @property
    def submitted(self) -> int:
        """Return the number of records accepted by :meth:`submit`.

        Returns:
            Accepted record count.
        """
        with self._lock:
            return self._submitted

    @property
    def written(self) -> int:
        """Return the number of records the sink has accepted.

        Returns:
            Written record count.
        """
        with self._lock:
            return self._written

    @property
    def rejected(self) -> int:
        """Return the number of queued records that were not written after a sink failure.

        Returns:
            Rejected record count; zero unless the sink failed.
        """
        with self._lock:
            return self._rejected

    def submit(self, record: T) -> None:
        """Enqueue one record for the sink.

        Args:
            record: Record to write. It is delivered in submission order.

        Raises:
            WriterFailedError: If the sink failed earlier.
            WriterBackpressureError: If the queue stayed full for ``put_timeout_s``.
            RuntimeError: If the writer is closed.
        """
        self._raise_if_failed()
        if self._closed:
            raise RuntimeError("cannot submit to a closed writer")
        try:
            self._queue.put(record, block=True, timeout=self._put_timeout_s)
        except queue.Full as exc:
            raise WriterBackpressureError(
                f"writer queue stayed full for {self._put_timeout_s} s; "
                "the sink is slower than the producer"
            ) from exc
        with self._lock:
            self._submitted += 1

    def flush(self) -> None:
        """Block until every accepted record has been handed to the sink.

        Raises:
            WriterFailedError: If the sink failed before or while flushing.
        """
        self._queue.join()
        self._raise_if_failed()

    def close(self) -> None:
        """Flush the remaining records, stop the thread and reject further submits.

        Calling ``close`` on a closed writer does nothing.

        Raises:
            WriterFailedError: If the sink failed before or while closing.
        """
        if self._closed:
            return
        self._closed = True
        self._queue.put(_STOP)
        self._thread.join()
        self._raise_if_failed()

    def __enter__(self) -> BatchedRecordWriter[T]:
        """Return this writer for use in a ``with`` block.

        Returns:
            This writer.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the writer when the block ends.

        Args:
            exc_type: Exception type raised in the block, if any.
            exc: Exception raised in the block, if any.
            traceback: Traceback of that exception, if any.
        """
        self.close()

    def _run(self) -> None:
        """Drain the queue in batches until the stop marker arrives."""
        while True:
            item = self._queue.get()
            if item is _STOP:
                self._queue.task_done()
                return
            batch: list[T] = [item]
            stop_after_batch = False
            while len(batch) < self._batch_size:
                try:
                    following = self._queue.get_nowait()
                except queue.Empty:
                    break
                if following is _STOP:
                    stop_after_batch = True
                    break
                batch.append(following)
            self._deliver(batch)
            for _ in range(len(batch)):
                self._queue.task_done()
            if stop_after_batch:
                self._queue.task_done()
                return

    def _deliver(self, batch: list[T]) -> None:
        """Hand one batch to the sink, or count it as rejected after a failure.

        Args:
            batch: Records in submission order.
        """
        with self._lock:
            if self._error is not None:
                self._rejected += len(batch)
                return
        try:
            self._sink(batch)
        except Exception as exc:  # the failure is re-raised to the producer, never swallowed
            with self._lock:
                self._error = exc
                self._rejected += len(batch)
            return
        with self._lock:
            self._written += len(batch)

    def _raise_if_failed(self) -> None:
        """Raise :class:`WriterFailedError` with the sink's exception as its cause.

        Raises:
            WriterFailedError: If the sink has failed.
        """
        with self._lock:
            error = self._error
            rejected = self._rejected
        if error is not None:
            raise WriterFailedError(
                f"sink failed; {rejected} record(s) were not written"
            ) from error
