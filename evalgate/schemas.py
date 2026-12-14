"""Core data schemas for EvalGate.

Plain dataclasses (stdlib only) so the harness runs anywhere Python 3.10+
runs, with no third-party dependencies.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EvalCase:
    """One golden-dataset test case."""

    id: str
    question: str
    expected_sources: list[str] = field(default_factory=list)
    expected_answer_contains: list[str] = field(default_factory=list)
    should_refuse: bool = False
    filters: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalCase":
        if not isinstance(data, dict):
            raise ValueError(f"EvalCase must be an object, got {type(data).__name__}")
        missing = [k for k in ("id", "question") if not data.get(k)]
        if missing:
            raise ValueError(f"EvalCase missing required field(s): {', '.join(missing)}")
        raw_filters = data.get("filters")
        if raw_filters is None:
            filters: dict[str, Any] = {}
        elif isinstance(raw_filters, dict):
            filters = dict(raw_filters)
        else:
            raise ValueError(
                f"EvalCase 'filters' must be an object, got {type(raw_filters).__name__}"
            )
        return cls(
            id=str(data["id"]),
            question=str(data["question"]),
            expected_sources=[str(s) for s in data.get("expected_sources", [])],
            expected_answer_contains=[
                str(s) for s in data.get("expected_answer_contains", [])
            ],
            should_refuse=bool(data.get("should_refuse", False)),
            filters=filters,
            tags=[str(t) for t in data.get("tags", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AdapterResponse:
    """What an adapter returns for one question."""

    answer: str
    retrieved_sources: list[str] = field(default_factory=list)
    refused: bool = False
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class CaseResult:
    """Result of running one EvalCase through an adapter."""

    case_id: str
    answer: str
    retrieved_sources: list[str] = field(default_factory=list)
    refused: bool = False
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)
    passed: bool = False
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CaseResult":
        return cls(
            case_id=str(data["case_id"]),
            answer=str(data.get("answer", "")),
            retrieved_sources=[str(s) for s in data.get("retrieved_sources", [])],
            refused=bool(data.get("refused", False)),
            latency_ms=float(data.get("latency_ms", 0.0)),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
            metrics={k: float(v) for k, v in data.get("metrics", {}).items()},
            passed=bool(data.get("passed", False)),
            failure_reasons=[str(r) for r in data.get("failure_reasons", [])],
        )


@dataclass
class RunReport:
    """Aggregate result of one dataset run."""

    dataset_name: str
    adapter_name: str = "unknown"
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: float = field(default_factory=time.time)
    aggregate_metrics: dict[str, float] = field(default_factory=dict)
    case_results: list[CaseResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "dataset_name": self.dataset_name,
            "adapter_name": self.adapter_name,
            "aggregate_metrics": self.aggregate_metrics,
            "case_results": [c.to_dict() for c in self.case_results],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunReport":
        return cls(
            dataset_name=str(data.get("dataset_name", "unknown")),
            adapter_name=str(data.get("adapter_name", "unknown")),
            run_id=str(data.get("run_id", uuid.uuid4().hex[:12])),
            timestamp=float(data.get("timestamp", time.time())),
            aggregate_metrics={
                k: float(v) for k, v in data.get("aggregate_metrics", {}).items()
            },
            case_results=[CaseResult.from_dict(c) for c in data.get("case_results", [])],
        )
