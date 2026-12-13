"""Ordering, batch bounds, backpressure, sink failure and lifecycle for the batched record writer."""

from __future__ import annotations

import threading

import pytest

from learning.rl.batched_writer import (
    BatchedRecordWriter,
    WriterBackpressureError,
    WriterFailedError,
)


def test_records_reach_sink_in_order_in_bounded_batches() -> None:
    batches: list[list[int]] = []
    with BatchedRecordWriter(
        batches.append, batch_size=3, max_pending=6, put_timeout_s=5.0
    ) as writer:
        for value in range(10):
            writer.submit(value)

    flat = [record for batch in batches for record in batch]
    assert flat == list(range(10))
    assert all(1 <= len(batch) <= 3 for batch in batches)
    assert writer.submitted == 10
    assert writer.written == 10
    assert writer.rejected == 0


def test_flush_waits_until_every_accepted_record_is_written() -> None:
    received: list[int] = []
    writer: BatchedRecordWriter[int] = BatchedRecordWriter(
        lambda batch: received.extend(batch), batch_size=2, max_pending=4, put_timeout_s=5.0
    )
    try:
        for value in range(5):
            writer.submit(value)
        writer.flush()
        assert received == [0, 1, 2, 3, 4]
        assert writer.written == 5
    finally:
        writer.close()


def test_full_queue_raises_backpressure_and_keeps_every_accepted_record() -> None:
    entered = threading.Event()
    release = threading.Event()
    received: list[int] = []

    def sink(batch: list[int]) -> None:
        entered.set()
        release.wait(timeout=10.0)
        received.extend(batch)

    writer = BatchedRecordWriter(sink, batch_size=1, max_pending=2, put_timeout_s=0.05)
    try:
        writer.submit(0)
        assert entered.wait(timeout=10.0)
        writer.submit(1)
        writer.submit(2)
        with pytest.raises(WriterBackpressureError):
            writer.submit(3)
    finally:
        release.set()
        writer.close()

    assert received == [0, 1, 2]
    assert writer.submitted == 3
    assert writer.written == 3


def test_sink_failure_is_raised_and_queued_records_are_counted_as_rejected() -> None:
    def failing_sink(batch: list[int]) -> None:
        raise OSError("disk full")

    writer = BatchedRecordWriter(failing_sink, batch_size=2, max_pending=4, put_timeout_s=5.0)
    writer.submit(1)
    writer.submit(2)
    with pytest.raises(WriterFailedError) as info:
        writer.close()
    assert isinstance(info.value.__cause__, OSError)
    assert writer.written == 0
    assert writer.rejected == 2


def test_failure_surfaces_on_the_next_submit_after_it_happens() -> None:
    def failing_sink(batch: list[int]) -> None:
        raise OSError("disk full")

    writer = BatchedRecordWriter(failing_sink, batch_size=1, max_pending=1, put_timeout_s=5.0)
    writer.submit(1)
    with pytest.raises(WriterFailedError):
        writer.flush()
    with pytest.raises(WriterFailedError):
        writer.submit(2)
    with pytest.raises(WriterFailedError):
        writer.close()


def test_close_is_idempotent_and_rejects_later_submits() -> None:
    received: list[int] = []
    writer: BatchedRecordWriter[int] = BatchedRecordWriter(
        lambda batch: received.extend(batch), batch_size=4, max_pending=4, put_timeout_s=1.0
    )
    writer.submit(7)
    writer.close()
    writer.close()
    assert received == [7]
    with pytest.raises(RuntimeError, match="closed writer"):
        writer.submit(8)


@pytest.mark.parametrize(
    ("batch_size", "max_pending", "timeout"),
    [
        (0, 4, 1.0),
        (3, 2, 1.0),
        (2, 4, -0.1),
        (2, 4, float("nan")),
    ],
)
def test_invalid_bounds_are_rejected(batch_size: int, max_pending: int, timeout: float) -> None:
    with pytest.raises(ValueError):
        BatchedRecordWriter(
            lambda batch: None,
            batch_size=batch_size,
            max_pending=max_pending,
            put_timeout_s=timeout,
        )
