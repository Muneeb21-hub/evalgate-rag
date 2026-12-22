"""Baseline comparison and the CI regression gate.

Save a known-good run as a baseline, then gate every new run against it:
the gate fails when quality drops or latency/cost rises beyond tolerance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schemas import RunReport


@dataclass
class GateThresholds:
    """Maximum tolerated regressions and absolute budgets."""

    max_mrr_drop: float = 0.02
    max_recall_drop: float = 0.02
    max_refusal_accuracy_drop: float = 0.0
    max_p95_latency_rise_pct: float = 25.0
    max_mean_cost_rise_pct: float = 25.0
    # Percentage rises are noise at tiny absolute latencies (e.g. 0.1ms ->
    # 0.2ms is +100%); only gate latency once P95 exceeds this floor.
    min_p95_latency_ms_for_gate: float = 50.0
    # Absolute cost and latency budget ceilings (None = disabled).
    max_p95_latency_ms: float | None = None
    max_mean_latency_ms: float | None = None
    max_mean_cost_usd: float | None = None
    max_total_cost_usd: float | None = None
    # Agent / trajectory / judge regression tolerances.
    max_pass_rate_drop: float | None = None
    max_tool_f1_drop: float = 0.02
    max_sequence_match_drop: float = 0.02
    max_argument_accuracy_drop: float = 0.02
    max_task_completed_drop: float = 0.02
    max_redundant_call_rate_rise: float = 0.05
    max_judge_score_drop: float = 0.02
    min_judge_kappa: float | None = None


@dataclass
class GateVerdict:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    diffs: dict[str, dict[str, float]] = field(default_factory=dict)

    def summary(self) -> str:
        if self.passed:
            return "GATE PASSED: no regression beyond tolerance."
        lines = ["GATE FAILED:"]
        lines.extend(f"  - {reason}" for reason in self.reasons)
        return "\n".join(lines)


def save_report(report: RunReport, path: str | Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return path


def load_report(path: str | Path) -> RunReport:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Report file not found: {path}")
    return RunReport.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _pct_rise(baseline: float, current: float) -> float:
    if baseline <= 0:
        return 0.0 if current <= 0 else float("inf")
    return (current - baseline) / baseline * 100


def check_budgets(report: Any, thresholds: GateThresholds) -> GateVerdict:
    """Check absolute cost, latency, and judge-calibration budgets."""
    cur = report.aggregate_metrics
    reasons: list[str] = []
    diffs: dict[str, dict[str, float]] = {}

    def check_upper(metric: str, limit: float | None, label: str, unit: str) -> None:
        if limit is None:
            return
        value = float(cur.get(metric, 0.0))
        diffs[metric] = {"budget": limit, "current": value, "delta": value - limit}
        if value > limit:
            if unit == "$":
                reasons.append(
                    f"{label} ${value:.6f} exceeded budget ${limit:.6f}"
                )
            else:
                reasons.append(
                    f"{label} {value:.1f}{unit} exceeded budget {limit:.1f}{unit}"
                )

    check_upper("latency_p95_ms", thresholds.max_p95_latency_ms, "P95 latency", "ms")
    check_upper("latency_mean_ms", thresholds.max_mean_latency_ms, "Mean latency", "ms")
    check_upper("mean_cost_usd", thresholds.max_mean_cost_usd, "Mean cost", "$")
    check_upper("total_cost_usd", thresholds.max_total_cost_usd, "Total cost", "$")

    if thresholds.min_judge_kappa is not None:
        limit = thresholds.min_judge_kappa
        if "judge_cohens_kappa" not in cur:
            reasons.append(
                f"Judge Cohen's kappa missing (minimum required {limit:.3f})"
            )
        else:
            value = float(cur["judge_cohens_kappa"])
            diffs["judge_cohens_kappa"] = {
                "budget": limit,
                "current": value,
                "delta": value - limit,
            }
            if value < limit:
                reasons.append(
                    f"Judge Cohen's kappa {value:.3f} below minimum {limit:.3f}"
                )

    return GateVerdict(passed=not reasons, reasons=reasons, diffs=diffs)


def compare_reports(
    current: Any,
    baseline: Any,
    thresholds: GateThresholds | None = None,
) -> GateVerdict:
    thresholds = thresholds or GateThresholds()
    cur, base = current.aggregate_metrics, baseline.aggregate_metrics
    reasons: list[str] = []
    diffs: dict[str, dict[str, float]] = {}

    def record(metric: str) -> tuple[float, float]:
        b, c = float(base.get(metric, 0.0)), float(cur.get(metric, 0.0))
        diffs[metric] = {"baseline": b, "current": c, "delta": c - b}
        return b, c

    def check_drop(metric: str, max_drop: float, label: str) -> None:
        if metric not in base and metric not in cur:
            return
        b, c = record(metric)
        if b - c > max_drop:
            reasons.append(
                f"{label} dropped {b - c:.3f} ({b:.3f} -> {c:.3f}), "
                f"tolerance {max_drop:.3f}"
            )

    def check_rise(metric: str, max_rise: float, label: str) -> None:
        if metric not in base and metric not in cur:
            return
        b, c = record(metric)
        if c - b > max_rise:
            reasons.append(
                f"{label} rose {c - b:.3f} ({b:.3f} -> {c:.3f}), "
                f"tolerance {max_rise:.3f}"
            )

    # RAG metrics (checked when present in baseline or current)
    check_drop("mrr", thresholds.max_mrr_drop, "MRR")
    check_drop("recall_at_5", thresholds.max_recall_drop, "Recall@5")
    check_drop(
        "refusal_accuracy",
        thresholds.max_refusal_accuracy_drop,
        "Refusal accuracy",
    )

    if "latency_p95_ms" in base or "latency_p95_ms" in cur:
        b, c = record("latency_p95_ms")
        rise = _pct_rise(b, c)
        diffs["latency_p95_ms"]["rise_pct"] = rise
        if (
            rise > thresholds.max_p95_latency_rise_pct
            and c > thresholds.min_p95_latency_ms_for_gate
        ):
            reasons.append(
                f"P95 latency rose {rise:.1f}% ({b:.1f}ms -> {c:.1f}ms), "
                f"tolerance {thresholds.max_p95_latency_rise_pct:.1f}%"
            )

    if "mean_cost_usd" in base or "mean_cost_usd" in cur:
        b, c = record("mean_cost_usd")
        rise = _pct_rise(b, c)
        diffs["mean_cost_usd"]["rise_pct"] = rise
        if rise > thresholds.max_mean_cost_rise_pct:
            reasons.append(
                f"Mean cost rose {rise:.1f}% (${b:.6f} -> ${c:.6f}), "
                f"tolerance {thresholds.max_mean_cost_rise_pct:.1f}%"
            )

    # Agent / trajectory / judge metrics (checked when present)
    check_drop("tool_f1", thresholds.max_tool_f1_drop, "Tool F1")
    check_drop("sequence_match", thresholds.max_sequence_match_drop, "Sequence match")
    check_drop(
        "argument_accuracy",
        thresholds.max_argument_accuracy_drop,
        "Argument accuracy",
    )
    check_drop("task_completed", thresholds.max_task_completed_drop, "Task completed")
    check_rise(
        "redundant_call_rate",
        thresholds.max_redundant_call_rate_rise,
        "Redundant call rate",
    )
    check_drop(
        "judge_mean_score", thresholds.max_judge_score_drop, "Judge mean score"
    )

    if thresholds.max_pass_rate_drop is not None:
        check_drop("pass_rate", thresholds.max_pass_rate_drop, "Pass rate")
    elif "pass_rate" in base or "pass_rate" in cur:
        record("pass_rate")

    if "citation_accuracy" in base or "citation_accuracy" in cur:
        record("citation_accuracy")

    # Enforce configured absolute cost / latency / calibration budgets
    budget_verdict = check_budgets(current, thresholds)
    reasons.extend(budget_verdict.reasons)
    for metric, entry in budget_verdict.diffs.items():
        if metric in diffs:
            diffs[metric]["budget"] = entry["budget"]
        else:
            diffs[metric] = entry

    return GateVerdict(passed=not reasons, reasons=reasons, diffs=diffs)
