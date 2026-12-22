"""Hierarchical agent trace data model and JSONL ingestion/export.

Pure Python standard library only. Models agent executions as:
    Trace -> list[Span] -> list[ToolCall]
with strict validation, derived token/cost/latency totals, and
line-numbered JSONL streaming helpers.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_SPAN_KINDS: frozenset[str] = frozenset(
    {"agent", "llm", "tool", "retrieval", "chain", "custom"}
)
VALID_STATUSES: frozenset[str] = frozenset({"ok", "error"})


class TraceError(ValueError):
    """Raised when trace, span, tool-call, or JSONL data is invalid."""


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TraceError(f"{field_name} must be a non-empty string")
    return value


def _require_non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TraceError(f"{field_name} must be a non-negative integer")
    return value


def _require_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TraceError(f"{field_name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise TraceError(f"{field_name} must be finite")
    return result


def _require_non_negative_float(value: Any, field_name: str) -> float:
    result = _require_finite_float(value, field_name)
    if result < 0.0:
        raise TraceError(f"{field_name} must be non-negative")
    return result


@dataclass
class ToolCall:
    """One tool invocation emitted within a span."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    output: Any = None
    status: str = "ok"
    error: str | None = None
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "ToolCall.name")
        _require_non_empty_str(self.call_id, "ToolCall.call_id")
        if not isinstance(self.arguments, dict):
            raise TraceError(
                f"ToolCall.arguments must be a dict, got {type(self.arguments).__name__}"
            )
        if self.status not in VALID_STATUSES:
            raise TraceError(
                f"ToolCall.status must be one of {sorted(VALID_STATUSES)}, "
                f"got {self.status!r}"
            )
        if self.error is not None and not isinstance(self.error, str):
            raise TraceError(
                f"ToolCall.error must be a string or None, got {type(self.error).__name__}"
            )
        self.latency_ms = _require_non_negative_float(
            self.latency_ms, "ToolCall.latency_ms"
        )

    @property
    def is_error(self) -> bool:
        return self.status == "error"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arguments": dict(self.arguments),
            "call_id": self.call_id,
            "output": self.output,
            "status": self.status,
            "error": self.error,
            "latency_ms": self.latency_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        if not isinstance(data, dict):
            raise TraceError(f"ToolCall must be an object, got {type(data).__name__}")
        if "name" not in data:
            raise TraceError("ToolCall missing required field: 'name'")
        arguments = data.get("arguments", {})
        if not isinstance(arguments, dict):
            raise TraceError(
                f"ToolCall.arguments must be a dict, got {type(arguments).__name__}"
            )
        kwargs: dict[str, Any] = {
            "name": data["name"],
            "arguments": dict(arguments),
            "output": data.get("output"),
            "status": data.get("status", "ok"),
            "error": data.get("error"),
            "latency_ms": data.get("latency_ms", 0.0),
        }
        if "call_id" in data:
            kwargs["call_id"] = data["call_id"]
        return cls(**kwargs)


@dataclass
class Span:
    """One timed operation inside an agent trace."""

    span_id: str
    name: str
    kind: str = "custom"
    parent_span_id: str | None = None
    start_time_ms: float | None = None
    end_time_ms: float | None = None
    latency_ms: float | None = None
    status: str = "ok"
    error: str | None = None
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    input: Any = None
    output: Any = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.span_id, "Span.span_id")
        _require_non_empty_str(self.name, "Span.name")
        if self.kind not in VALID_SPAN_KINDS:
            raise TraceError(
                f"Span.kind must be one of {sorted(VALID_SPAN_KINDS)}, "
                f"got {self.kind!r}"
            )
        if self.status not in VALID_STATUSES:
            raise TraceError(
                f"Span.status must be one of {sorted(VALID_STATUSES)}, "
                f"got {self.status!r}"
            )
        if self.parent_span_id is not None:
            _require_non_empty_str(self.parent_span_id, "Span.parent_span_id")
            if self.parent_span_id == self.span_id:
                raise TraceError(
                    f"Span {self.span_id!r} cannot be its own parent"
                )
        if self.start_time_ms is not None:
            self.start_time_ms = _require_finite_float(
                self.start_time_ms, "Span.start_time_ms"
            )
        if self.end_time_ms is not None:
            self.end_time_ms = _require_finite_float(
                self.end_time_ms, "Span.end_time_ms"
            )
        if (
            self.start_time_ms is not None
            and self.end_time_ms is not None
            and self.end_time_ms < self.start_time_ms
        ):
            raise TraceError(
                f"Span.end_time_ms ({self.end_time_ms}) cannot be before "
                f"Span.start_time_ms ({self.start_time_ms})"
            )
        if self.latency_ms is not None:
            self.latency_ms = _require_non_negative_float(
                self.latency_ms, "Span.latency_ms"
            )
        if self.error is not None and not isinstance(self.error, str):
            raise TraceError(
                f"Span.error must be a string or None, got {type(self.error).__name__}"
            )
        if not isinstance(self.model, str):
            raise TraceError(
                f"Span.model must be a string, got {type(self.model).__name__}"
            )
        self.input_tokens = _require_non_negative_int(
            self.input_tokens, "Span.input_tokens"
        )
        self.output_tokens = _require_non_negative_int(
            self.output_tokens, "Span.output_tokens"
        )
        self.cost_usd = _require_non_negative_float(self.cost_usd, "Span.cost_usd")
        if not isinstance(self.attributes, dict):
            raise TraceError(
                f"Span.attributes must be a dict, got {type(self.attributes).__name__}"
            )
        if not isinstance(self.tool_calls, list):
            raise TraceError(
                f"Span.tool_calls must be a list, got {type(self.tool_calls).__name__}"
            )
        for index, tc in enumerate(self.tool_calls):
            if not isinstance(tc, ToolCall):
                raise TraceError(
                    f"Span.tool_calls[{index}] must be a ToolCall, "
                    f"got {type(tc).__name__}"
                )

    @property
    def duration_ms(self) -> float:
        if self.latency_ms is not None:
            return self.latency_ms
        if self.start_time_ms is not None and self.end_time_ms is not None:
            return self.end_time_ms - self.start_time_ms
        return 0.0

    @property
    def is_error(self) -> bool:
        return self.status == "error"

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "name": self.name,
            "kind": self.kind,
            "parent_span_id": self.parent_span_id,
            "start_time_ms": self.start_time_ms,
            "end_time_ms": self.end_time_ms,
            "latency_ms": self.latency_ms,
            "status": self.status,
            "error": self.error,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "input": self.input,
            "output": self.output,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "attributes": dict(self.attributes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Span":
        if not isinstance(data, dict):
            raise TraceError(f"Span must be an object, got {type(data).__name__}")
        missing = [k for k in ("span_id", "name") if k not in data]
        if missing:
            raise TraceError(
                f"Span missing required field(s): {', '.join(missing)}"
            )
        raw_tool_calls = data.get("tool_calls", [])
        if not isinstance(raw_tool_calls, list):
            raise TraceError(
                f"Span.tool_calls must be a list, got {type(raw_tool_calls).__name__}"
            )
        tool_calls = [ToolCall.from_dict(tc) for tc in raw_tool_calls]
        attributes = data.get("attributes", {})
        if not isinstance(attributes, dict):
            raise TraceError(
                f"Span.attributes must be a dict, got {type(attributes).__name__}"
            )
        return cls(
            span_id=data["span_id"],
            name=data["name"],
            kind=data.get("kind", "custom"),
            parent_span_id=data.get("parent_span_id"),
            start_time_ms=data.get("start_time_ms"),
            end_time_ms=data.get("end_time_ms"),
            latency_ms=data.get("latency_ms"),
            status=data.get("status", "ok"),
            error=data.get("error"),
            model=data.get("model", ""),
            input_tokens=data.get("input_tokens", 0),
            output_tokens=data.get("output_tokens", 0),
            cost_usd=data.get("cost_usd", 0.0),
            input=data.get("input"),
            output=data.get("output"),
            tool_calls=tool_calls,
            attributes=dict(attributes),
        )


@dataclass
class Trace:
    """Complete execution trace for one agent run."""

    trace_id: str
    input: str = ""
    output: str = ""
    spans: list[Span] = field(default_factory=list)
    status: str = "ok"
    error: str | None = None
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.trace_id, "Trace.trace_id")
        if not isinstance(self.input, str):
            raise TraceError(
                f"Trace.input must be a string, got {type(self.input).__name__}"
            )
        if not isinstance(self.output, str):
            raise TraceError(
                f"Trace.output must be a string, got {type(self.output).__name__}"
            )
        if self.status not in VALID_STATUSES:
            raise TraceError(
                f"Trace.status must be one of {sorted(VALID_STATUSES)}, "
                f"got {self.status!r}"
            )
        if self.error is not None and not isinstance(self.error, str):
            raise TraceError(
                f"Trace.error must be a string or None, got {type(self.error).__name__}"
            )
        self.timestamp = _require_finite_float(self.timestamp, "Trace.timestamp")
        if not isinstance(self.metadata, dict):
            raise TraceError(
                f"Trace.metadata must be a dict, got {type(self.metadata).__name__}"
            )
        if not isinstance(self.tags, list):
            raise TraceError(
                f"Trace.tags must be a list, got {type(self.tags).__name__}"
            )
        for index, tag in enumerate(self.tags):
            if not isinstance(tag, str):
                raise TraceError(
                    f"Trace.tags[{index}] must be a string, got {type(tag).__name__}"
                )
        if not isinstance(self.spans, list):
            raise TraceError(
                f"Trace.spans must be a list, got {type(self.spans).__name__}"
            )

        span_by_id: dict[str, Span] = {}
        for index, span in enumerate(self.spans):
            if not isinstance(span, Span):
                raise TraceError(
                    f"Trace.spans[{index}] must be a Span, got {type(span).__name__}"
                )
            if span.span_id in span_by_id:
                raise TraceError(
                    f"Trace {self.trace_id!r} contains duplicate span_id {span.span_id!r}"
                )
            span_by_id[span.span_id] = span

        for span in self.spans:
            if span.parent_span_id is not None and span.parent_span_id not in span_by_id:
                raise TraceError(
                    f"Span {span.span_id!r} references missing parent_span_id "
                    f"{span.parent_span_id!r}"
                )

        for span in self.spans:
            visited: set[str] = set()
            current_id: str | None = span.span_id
            while current_id is not None:
                if current_id in visited:
                    raise TraceError(
                        f"Trace {self.trace_id!r} contains a parent_span_id cycle "
                        f"involving span {current_id!r}"
                    )
                visited.add(current_id)
                current_id = span_by_id[current_id].parent_span_id

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [tc for span in self.spans for tc in span.tool_calls]

    @property
    def root_spans(self) -> list[Span]:
        return [s for s in self.spans if s.parent_span_id is None]

    def span_map(self) -> dict[str, Span]:
        return {s.span_id: s for s in self.spans}

    def children_of(self, span_id: str) -> list[Span]:
        return [s for s in self.spans if s.parent_span_id == span_id]

    def spans_by_kind(self, kind: str) -> list[Span]:
        if kind not in VALID_SPAN_KINDS:
            raise TraceError(
                f"Span kind must be one of {sorted(VALID_SPAN_KINDS)}, got {kind!r}"
            )
        return [s for s in self.spans if s.kind == kind]

    @property
    def total_input_tokens(self) -> int:
        return sum(s.input_tokens for s in self.spans)

    @property
    def total_output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.spans)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def total_cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.spans)

    @property
    def total_latency_ms(self) -> float:
        timestamped = [
            s
            for s in self.spans
            if s.start_time_ms is not None and s.end_time_ms is not None
        ]
        if timestamped:
            return max(s.end_time_ms for s in timestamped if s.end_time_ms is not None) - min(
                s.start_time_ms for s in timestamped if s.start_time_ms is not None
            )
        return sum(s.duration_ms for s in self.root_spans)

    @property
    def has_errors(self) -> bool:
        return (
            self.status == "error"
            or any(s.is_error for s in self.spans)
            or any(tc.is_error for tc in self.tool_calls)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "input": self.input,
            "output": self.output,
            "spans": [s.to_dict() for s in self.spans],
            "status": self.status,
            "error": self.error,
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Trace":
        if not isinstance(data, dict):
            raise TraceError(f"Trace must be an object, got {type(data).__name__}")
        if "trace_id" not in data:
            raise TraceError("Trace missing required field: 'trace_id'")
        raw_spans = data.get("spans", [])
        if not isinstance(raw_spans, list):
            raise TraceError(
                f"Trace.spans must be a list, got {type(raw_spans).__name__}"
            )
        spans = [Span.from_dict(s) for s in raw_spans]
        metadata = data.get("metadata", {})
        if not isinstance(metadata, dict):
            raise TraceError(
                f"Trace.metadata must be a dict, got {type(metadata).__name__}"
            )
        tags = data.get("tags", [])
        if not isinstance(tags, list):
            raise TraceError(
                f"Trace.tags must be a list, got {type(tags).__name__}"
            )
        kwargs: dict[str, Any] = {
            "trace_id": data["trace_id"],
            "input": data.get("input", ""),
            "output": data.get("output", ""),
            "spans": spans,
            "status": data.get("status", "ok"),
            "error": data.get("error"),
            "metadata": dict(metadata),
            "tags": list(tags),
        }
        if "timestamp" in data:
            kwargs["timestamp"] = data["timestamp"]
        return cls(**kwargs)


def iter_traces_jsonl(path: str | Path) -> Iterator[Trace]:
    """Stream validated Trace objects from a UTF-8 JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        raise TraceError(f"Trace file not found: {file_path}")
    seen_ids: set[str] = set()
    with file_path.open("r", encoding="utf-8") as handle:
        for lineno, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                trace = Trace.from_dict(obj)
            except (json.JSONDecodeError, TraceError) as exc:
                raise TraceError(f"{file_path}:{lineno}: {exc}") from exc
            if trace.trace_id in seen_ids:
                raise TraceError(
                    f"{file_path}:{lineno}: duplicate trace_id {trace.trace_id!r}"
                )
            seen_ids.add(trace.trace_id)
            yield trace


def load_traces_jsonl(
    path: str | Path, *, allow_empty: bool = False
) -> list[Trace]:
    """Load all validated Trace objects from a JSONL file."""
    file_path = Path(path)
    traces = list(iter_traces_jsonl(file_path))
    if not traces and not allow_empty:
        raise TraceError(f"{file_path}: trace file contains no traces")
    return traces


def save_traces_jsonl(traces: Iterable[Trace], path: str | Path) -> Path:
    """Write Trace objects to a UTF-8 JSONL file (one JSON object per line)."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")
    return file_path
