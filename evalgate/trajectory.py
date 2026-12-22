"""Deterministic trajectory and tool-call scorers for agent traces.

Pure Python standard library only. Every scorer is side-effect free and
easy to verify by hand against small synthetic traces.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from . import metrics
from .trace_model import ToolCall, Trace, TraceError, VALID_STATUSES


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TraceError(f"{field_name} must be a non-empty string")
    return value


def _require_non_negative_int_arg(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


@dataclass
class ExpectedToolCall:
    """Expected tool invocation and argument constraints."""

    name: str
    required_args: dict[str, Any] = field(default_factory=dict)
    forbidden_args: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "ExpectedToolCall.name")
        if not isinstance(self.required_args, dict):
            raise TraceError(
                "ExpectedToolCall.required_args must be a dict, "
                f"got {type(self.required_args).__name__}"
            )
        if not isinstance(self.forbidden_args, list) or not all(
            isinstance(k, str) for k in self.forbidden_args
        ):
            raise TraceError(
                "ExpectedToolCall.forbidden_args must be a list of strings"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "required_args": dict(self.required_args),
            "forbidden_args": list(self.forbidden_args),
        }

    @classmethod
    def from_dict(cls, data: str | dict[str, Any]) -> "ExpectedToolCall":
        if isinstance(data, str):
            return cls(name=data)
        if not isinstance(data, dict):
            raise TraceError(
                f"ExpectedToolCall must be a string or object, got {type(data).__name__}"
            )
        if "name" not in data:
            raise TraceError("ExpectedToolCall missing required field: 'name'")
        required_args = data.get("required_args", {})
        if not isinstance(required_args, dict):
            raise TraceError(
                "ExpectedToolCall.required_args must be a dict, "
                f"got {type(required_args).__name__}"
            )
        forbidden_args = data.get("forbidden_args", [])
        if not isinstance(forbidden_args, list):
            raise TraceError(
                "ExpectedToolCall.forbidden_args must be a list of strings"
            )
        return cls(
            name=data["name"],
            required_args=dict(required_args),
            forbidden_args=list(forbidden_args),
        )


@dataclass
class TrajectoryExpectation:
    """Reference expectation for evaluating a single agent Trace."""

    trace_id: str
    expected_tools: list[ExpectedToolCall] = field(default_factory=list)
    forbidden_tools: list[str] = field(default_factory=list)
    expected_output_contains: list[str] = field(default_factory=list)
    expect_status: str = "ok"
    max_steps: int | None = None
    ordered: bool = True

    def __post_init__(self) -> None:
        _require_non_empty_str(self.trace_id, "TrajectoryExpectation.trace_id")
        if not isinstance(self.expected_tools, list):
            raise TraceError("TrajectoryExpectation.expected_tools must be a list")
        coerced: list[ExpectedToolCall] = []
        for index, item in enumerate(self.expected_tools):
            if isinstance(item, ExpectedToolCall):
                coerced.append(item)
            elif isinstance(item, str):
                coerced.append(ExpectedToolCall(name=item))
            else:
                raise TraceError(
                    f"TrajectoryExpectation.expected_tools[{index}] must be an "
                    f"ExpectedToolCall or string, got {type(item).__name__}"
                )
        self.expected_tools = coerced
        if not isinstance(self.forbidden_tools, list) or not all(
            isinstance(t, str) for t in self.forbidden_tools
        ):
            raise TraceError(
                "TrajectoryExpectation.forbidden_tools must be a list of strings"
            )
        if not isinstance(self.expected_output_contains, list) or not all(
            isinstance(f, str) for f in self.expected_output_contains
        ):
            raise TraceError(
                "TrajectoryExpectation.expected_output_contains must be a list of strings"
            )
        if self.expect_status not in VALID_STATUSES:
            raise TraceError(
                f"TrajectoryExpectation.expect_status must be one of "
                f"{sorted(VALID_STATUSES)}, got {self.expect_status!r}"
            )
        if self.max_steps is not None:
            if (
                isinstance(self.max_steps, bool)
                or not isinstance(self.max_steps, int)
                or self.max_steps < 0
            ):
                raise TraceError(
                    "TrajectoryExpectation.max_steps must be a non-negative integer or None"
                )
        if not isinstance(self.ordered, bool):
            raise TraceError("TrajectoryExpectation.ordered must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "expected_tools": [t.to_dict() for t in self.expected_tools],
            "forbidden_tools": list(self.forbidden_tools),
            "expected_output_contains": list(self.expected_output_contains),
            "expect_status": self.expect_status,
            "max_steps": self.max_steps,
            "ordered": self.ordered,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrajectoryExpectation":
        if not isinstance(data, dict):
            raise TraceError(
                f"TrajectoryExpectation must be an object, got {type(data).__name__}"
            )
        if "trace_id" not in data:
            raise TraceError(
                "TrajectoryExpectation missing required field: 'trace_id'"
            )
        raw_expected = data.get("expected_tools", [])
        if not isinstance(raw_expected, list):
            raise TraceError("TrajectoryExpectation.expected_tools must be a list")
        expected_tools = [ExpectedToolCall.from_dict(item) for item in raw_expected]
        return cls(
            trace_id=data["trace_id"],
            expected_tools=expected_tools,
            forbidden_tools=data.get("forbidden_tools", []),
            expected_output_contains=data.get("expected_output_contains", []),
            expect_status=data.get("expect_status", "ok"),
            max_steps=data.get("max_steps"),
            ordered=data.get("ordered", True),
        )


@dataclass
class TrajectoryScore:
    """Scored outcome for one agent Trace."""

    trace_id: str
    metrics: dict[str, float] = field(default_factory=dict)
    passed: bool = False
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "metrics": dict(self.metrics),
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrajectoryScore":
        if not isinstance(data, dict):
            raise TraceError(
                f"TrajectoryScore must be an object, got {type(data).__name__}"
            )
        if "trace_id" not in data:
            raise TraceError("TrajectoryScore missing required field: 'trace_id'")
        return cls(
            trace_id=str(data["trace_id"]),
            metrics={k: float(v) for k, v in data.get("metrics", {}).items()},
            passed=bool(data.get("passed", False)),
            failure_reasons=[str(r) for r in data.get("failure_reasons", [])],
        )


def _values_match(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) != isinstance(expected, bool):
        return False
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        for key, exp_val in expected.items():
            if key not in actual:
                return False
            if not _values_match(actual[key], exp_val):
                return False
        return True
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(_values_match(a, e) for a, e in zip(actual, expected))
    return bool(actual == expected)


def arguments_match(
    actual_args: dict[str, Any],
    required_args: dict[str, Any],
    forbidden_args: Iterable[str] = (),
) -> bool:
    """Return True if actual_args contains no forbidden keys and matches required_args."""
    for key in forbidden_args:
        if key in actual_args:
            return False
    return _values_match(actual_args, required_args)


def tool_selection_prf(
    actual_names: list[str], expected_names: list[str]
) -> dict[str, float]:
    """Multiset precision, recall, and F1 over tool names."""
    if not actual_names and not expected_names:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not actual_names:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if not expected_names:
        return {"precision": 0.0, "recall": 1.0, "f1": 0.0}

    tp = sum((Counter(actual_names) & Counter(expected_names)).values())
    precision = tp / len(actual_names)
    recall = tp / len(expected_names)
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def tool_sequence_match(
    actual_names: list[str],
    expected_names: list[str],
    *,
    mode: str = "lcs",
) -> float:
    """Compare actual and expected tool-call sequences.

    Modes:
    - ``"exact"``: 1.0 only if sequences are identical, else 0.0.
    - ``"in_order"``: fraction of expected_names matched greedily in order.
    - ``"lcs"``: Dice/F1 similarity over the longest common subsequence length.
    """
    if mode == "exact":
        return 1.0 if actual_names == expected_names else 0.0

    if mode == "in_order":
        if not expected_names:
            return 1.0
        exp_idx = 0
        for name in actual_names:
            if name == expected_names[exp_idx]:
                exp_idx += 1
                if exp_idx == len(expected_names):
                    break
        return exp_idx / len(expected_names)

    if mode == "lcs":
        if not actual_names and not expected_names:
            return 1.0
        if not actual_names or not expected_names:
            return 0.0
        m, n = len(actual_names), len(expected_names)
        prev = [0] * (n + 1)
        for i in range(1, m + 1):
            curr = [0] * (n + 1)
            a_item = actual_names[i - 1]
            for j in range(1, n + 1):
                if a_item == expected_names[j - 1]:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
            prev = curr
        lcs_len = prev[n]
        return (2.0 * lcs_len) / (m + n)

    raise ValueError(
        f"Unsupported mode {mode!r}; expected one of 'exact', 'in_order', 'lcs'"
    )


def tool_argument_accuracy(
    actual_calls: list[ToolCall], expected_calls: list[ExpectedToolCall]
) -> float:
    """Fraction of expected tool calls matched by name and arguments."""
    if not expected_calls:
        return 1.0

    used: set[int] = set()
    matched = 0
    for exp in expected_calls:
        exact_idx: int | None = None
        name_only_idx: int | None = None
        for idx, actual in enumerate(actual_calls):
            if idx in used or actual.name != exp.name:
                continue
            if name_only_idx is None:
                name_only_idx = idx
            if arguments_match(
                actual.arguments, exp.required_args, exp.forbidden_args
            ):
                exact_idx = idx
                break
        if exact_idx is not None:
            used.add(exact_idx)
            matched += 1
        elif name_only_idx is not None:
            used.add(name_only_idx)
    return matched / len(expected_calls)


def tool_call_success_rate(tool_calls: list[ToolCall]) -> float:
    """Fraction of tool calls that completed without error."""
    if not tool_calls:
        return 1.0
    return sum(1 for tc in tool_calls if not tc.is_error) / len(tool_calls)


def tool_error_recovery_rate(tool_calls: list[ToolCall]) -> float:
    """Fraction of failed tool calls followed later by a successful call to the same tool."""
    failed_indices = [i for i, tc in enumerate(tool_calls) if tc.is_error]
    if not failed_indices:
        return 1.0
    recovered = 0
    for i in failed_indices:
        failed_name = tool_calls[i].name
        if any(
            tool_calls[j].name == failed_name and not tool_calls[j].is_error
            for j in range(i + 1, len(tool_calls))
        ):
            recovered += 1
    return recovered / len(failed_indices)


def redundant_tool_call_rate(tool_calls: list[ToolCall]) -> float:
    """Fraction of calls repeating an already-succeeded (name, arguments) signature."""
    if not tool_calls:
        return 0.0
    succeeded_signatures: set[tuple[str, str]] = set()
    redundant = 0
    for tc in tool_calls:
        sig = (
            tc.name,
            json.dumps(tc.arguments, sort_keys=True, separators=(",", ":")),
        )
        if sig in succeeded_signatures:
            redundant += 1
        elif not tc.is_error:
            succeeded_signatures.add(sig)
    return redundant / len(tool_calls)


def step_efficiency(actual_steps: int, optimal_steps: int) -> float:
    """Ratio of optimal_steps to actual_steps, capped at 1.0."""
    actual = _require_non_negative_int_arg(actual_steps, "actual_steps")
    optimal = _require_non_negative_int_arg(optimal_steps, "optimal_steps")
    if optimal == 0:
        return 1.0 if actual == 0 else 0.0
    if actual == 0:
        return 0.0
    return min(1.0, optimal / actual)


def forbidden_tool_violation_count(
    tool_calls: list[ToolCall], forbidden_tools: Iterable[str]
) -> int:
    """Number of tool calls whose name appears in forbidden_tools."""
    forbidden = set(forbidden_tools)
    return sum(1 for tc in tool_calls if tc.name in forbidden)


def score_trajectory(
    trace: Trace, expectation: TrajectoryExpectation | None = None
) -> TrajectoryScore:
    """Score one agent Trace, optionally against a TrajectoryExpectation."""
    calls = trace.tool_calls
    score_metrics: dict[str, float] = {
        "tool_call_count": float(len(calls)),
        "span_count": float(len(trace.spans)),
        "tool_success_rate": tool_call_success_rate(calls),
        "tool_recovery_rate": tool_error_recovery_rate(calls),
        "redundant_call_rate": redundant_tool_call_rate(calls),
        "task_completed": 1.0 if trace.status == "ok" else 0.0,
        "latency_ms": trace.total_latency_ms,
        "cost_usd": trace.total_cost_usd,
    }
    reasons: list[str] = []

    if expectation is None:
        if trace.status != "ok":
            reasons.append(f"trace status is {trace.status!r} (expected 'ok')")
        return TrajectoryScore(
            trace_id=trace.trace_id,
            metrics=score_metrics,
            passed=not reasons,
            failure_reasons=reasons,
        )

    actual_names = [tc.name for tc in calls]
    expected_names = [et.name for et in expectation.expected_tools]
    prf = tool_selection_prf(actual_names, expected_names)
    seq_match = tool_sequence_match(actual_names, expected_names, mode="lcs")
    in_order = tool_sequence_match(actual_names, expected_names, mode="in_order")
    arg_acc = tool_argument_accuracy(calls, expectation.expected_tools)
    efficiency = step_efficiency(len(calls), len(expectation.expected_tools))
    output_score = metrics.answer_contains_score(
        trace.output, expectation.expected_output_contains
    )
    forbidden_count = forbidden_tool_violation_count(
        calls, expectation.forbidden_tools
    )

    score_metrics.update(
        {
            "tool_precision": prf["precision"],
            "tool_recall": prf["recall"],
            "tool_f1": prf["f1"],
            "sequence_match": seq_match,
            "in_order_match": in_order,
            "argument_accuracy": arg_acc,
            "step_efficiency": efficiency,
            "output_contains": output_score,
            "forbidden_tool_violations": float(forbidden_count),
        }
    )

    if trace.status != expectation.expect_status:
        reasons.append(
            f"trace status is {trace.status!r} (expected {expectation.expect_status!r})"
        )
    if forbidden_count > 0:
        forbidden_set = set(expectation.forbidden_tools)
        violated = sorted({tc.name for tc in calls if tc.name in forbidden_set})
        reasons.append(f"forbidden tool(s) called: {', '.join(violated)}")
    if prf["recall"] < 1.0:
        missing_counter = Counter(expected_names) - Counter(actual_names)
        missing = sorted(missing_counter.elements())
        reasons.append(f"missing expected tool(s): {', '.join(missing)}")
    if arg_acc < 1.0:
        reasons.append(
            f"tool argument mismatch (accuracy {arg_acc:.3f} < 1.000)"
        )
    if expectation.ordered and expectation.expected_tools and in_order < 1.0:
        reasons.append(
            f"tools called out of expected order (in_order_match {in_order:.3f} < 1.000)"
        )
    if expectation.max_steps is not None and len(calls) > expectation.max_steps:
        reasons.append(
            f"tool call count {len(calls)} exceeded max_steps {expectation.max_steps}"
        )
    if output_score < 1.0:
        lowered = trace.output.lower()
        missing_frags = [
            frag
            for frag in expectation.expected_output_contains
            if frag.lower() not in lowered
        ]
        reasons.append(
            f"output missing expected fragment(s): {', '.join(missing_frags)}"
        )

    return TrajectoryScore(
        trace_id=trace.trace_id,
        metrics=score_metrics,
        passed=not reasons,
        failure_reasons=reasons,
    )


def aggregate_trajectory_scores(scores: list[TrajectoryScore]) -> dict[str, float]:
    """Aggregate per-trace TrajectoryScore metrics into summary statistics."""
    if not scores:
        return {
            "traces": 0.0,
            "pass_rate": 0.0,
            "total_cost_usd": 0.0,
            "mean_cost_usd": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "latency_mean_ms": 0.0,
        }

    latencies = [s.metrics.get("latency_ms", 0.0) for s in scores]
    costs = [s.metrics.get("cost_usd", 0.0) for s in scores]

    aggregate: dict[str, float] = {
        "traces": float(len(scores)),
        "pass_rate": mean(1.0 if s.passed else 0.0 for s in scores),
        "total_cost_usd": sum(costs),
        "mean_cost_usd": metrics.mean_cost(costs),
    }
    aggregate.update(metrics.latency_percentiles(latencies))

    keys: list[str] = []
    seen_keys: set[str] = {"latency_ms", "cost_usd"}
    for score in scores:
        for key in score.metrics:
            if key not in seen_keys:
                seen_keys.add(key)
                keys.append(key)

    for key in keys:
        vals = [s.metrics[key] for s in scores if key in s.metrics]
        if vals:
            aggregate[key] = mean(vals)

    return aggregate


def evaluate_traces(
    traces: list[Trace],
    expectations: (
        dict[str, TrajectoryExpectation] | list[TrajectoryExpectation] | None
    ) = None,
) -> tuple[dict[str, float], list[TrajectoryScore]]:
    """Score a batch of traces and return (aggregate_metrics, per_trace_scores)."""
    exp_map: dict[str, TrajectoryExpectation] = {}
    if isinstance(expectations, dict):
        exp_map = expectations
    elif isinstance(expectations, list):
        for exp in expectations:
            if exp.trace_id in exp_map:
                raise TraceError(
                    f"Duplicate expectation for trace_id {exp.trace_id!r}"
                )
            exp_map[exp.trace_id] = exp

    scores = [score_trajectory(t, exp_map.get(t.trace_id)) for t in traces]
    return aggregate_trajectory_scores(scores), scores


def load_trajectory_expectations(path: str | Path) -> dict[str, TrajectoryExpectation]:
    """Load TrajectoryExpectation records from a JSON file keyed by trace_id."""
    file_path = Path(path)
    if not file_path.exists():
        raise TraceError(f"Expectations file not found: {file_path}")
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TraceError(f"{file_path}: invalid JSON: {exc}") from exc

    if isinstance(raw, list):
        raw_items = raw
    elif isinstance(raw, dict) and isinstance(raw.get("expectations"), list):
        raw_items = raw["expectations"]
    else:
        raise TraceError(
            f"{file_path}: expected a JSON list or an object with an 'expectations' list"
        )

    result: dict[str, TrajectoryExpectation] = {}
    for index, item in enumerate(raw_items):
        try:
            exp = TrajectoryExpectation.from_dict(item)
        except TraceError as exc:
            raise TraceError(f"{file_path}: expectation #{index}: {exc}") from exc
        if exp.trace_id in result:
            raise TraceError(
                f"{file_path}: duplicate expectation trace_id {exp.trace_id!r}"
            )
        result[exp.trace_id] = exp
    return result
