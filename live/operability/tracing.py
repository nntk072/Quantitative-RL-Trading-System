"""Lightweight stdlib nanosecond execution tracer with OTLP-compatible JSON export."""

from __future__ import annotations

import time
import uuid
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class TraceSpan:
    """One timed execution span from tick ingest through fill acknowledgement."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    start_time_ns: int
    end_time_ns: int
    status: str = "ok"
    attributes: Mapping[str, Any] = field(default_factory=dict)

    @property
    def duration_ns(self) -> int:
        """Elapsed span duration in nanoseconds.

        Returns:
            Non-negative elapsed duration in nanoseconds.
        """
        return max(0, self.end_time_ns - self.start_time_ns)

    def to_otlp_dict(self) -> dict[str, Any]:
        """Serialize the span to an OTLP-compatible JSON object.

        Returns:
            Dictionary matching the core fields of an OTLP trace span.
        """
        return {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "parentSpanId": self.parent_span_id,
            "name": self.name,
            "startTimeUnixNano": str(self.start_time_ns),
            "endTimeUnixNano": str(self.end_time_ns),
            "durationNs": self.duration_ns,
            "status": {"code": self.status},
            "attributes": dict(self.attributes),
        }


class ExecutionTracer:
    """Bounded in-memory execution tracer recording end-to-end latency spans."""

    def __init__(self, *, max_spans: int = 10_000) -> None:
        """Create a tracer retaining up to ``max_spans`` completed spans.

        Args:
            max_spans: Positive ring-buffer capacity for completed spans.

        Raises:
            ValueError: If ``max_spans`` is not positive.
        """
        if max_spans <= 0:
            raise ValueError("max_spans must be positive")
        self._spans: deque[TraceSpan] = deque(maxlen=max_spans)

    @contextmanager
    def span(
        self,
        name: str,
        *,
        trace_id: str | None = None,
        parent_span_id: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> Iterator[TraceSpan]:
        """Time a named block and append its completed :class:`TraceSpan`.

        Args:
            name: Logical stage name (for example ``tick_ingest`` or ``policy_infer``).
            trace_id: Optional caller-supplied correlation trace ID.
            parent_span_id: Optional parent span ID for nested stages.
            attributes: Optional key-value metadata recorded on the span.

        Yields:
            Provisional span object populated before exiting the context.
        """
        tid = trace_id or uuid.uuid4().hex
        sid = uuid.uuid4().hex[:16]
        start_ns = time.time_ns()
        attrs = dict(attributes or {})
        status = "ok"
        provisional = TraceSpan(
            trace_id=tid,
            span_id=sid,
            parent_span_id=parent_span_id,
            name=name,
            start_time_ns=start_ns,
            end_time_ns=start_ns,
            status=status,
            attributes=attrs,
        )
        try:
            yield provisional
        except Exception as exc:
            status = f"error:{type(exc).__name__}"
            raise
        finally:
            end_ns = time.time_ns()
            completed = TraceSpan(
                trace_id=tid,
                span_id=sid,
                parent_span_id=parent_span_id,
                name=name,
                start_time_ns=start_ns,
                end_time_ns=max(start_ns, end_ns),
                status=status,
                attributes=attrs,
            )
            self._spans.append(completed)

    def export_otlp(self) -> list[dict[str, Any]]:
        """Return all retained spans formatted as OTLP-compatible dictionaries.

        Returns:
            List of serialized span dictionaries in completion order.
        """
        return [span.to_otlp_dict() for span in self._spans]
