"""Baseline comparison and the CI regression gate.

Save a known-good run as a baseline, then gate every new run against it:
the gate fails when quality drops or latency/cost rises beyond tolerance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .schemas import RunReport


@dataclass
class GateThresholds:
    """Maximum tolerated regressions versus the baseline."""

    max_mrr_drop: float = 0.02
    max_recall_drop: float = 0.02
    max_refusal_accuracy_drop: float = 0.0
    max_p95_latency_rise_pct: float = 25.0
    max_mean_cost_rise_pct: float = 25.0
    # Percentage rises are noise at tiny absolute latencies (e.g. 0.1ms ->
    # 0.2ms is +100%); only gate latency once P95 exceeds this floor.
    min_p95_latency_ms_for_gate: float = 50.0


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


def compare_reports(
    current: RunReport,
    baseline: RunReport,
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

    b, c = record("mrr")
    if b - c > thresholds.max_mrr_drop:
        reasons.append(
            f"MRR dropped {b - c:.3f} ({b:.3f} -> {c:.3f}), "
            f"tolerance {thresholds.max_mrr_drop:.3f}"
        )
    b, c = record("recall_at_5")
    if b - c > thresholds.max_recall_drop:
        reasons.append(
            f"Recall@5 dropped {b - c:.3f} ({b:.3f} -> {c:.3f}), "
            f"tolerance {thresholds.max_recall_drop:.3f}"
        )
    b, c = record("refusal_accuracy")
    if b - c > thresholds.max_refusal_accuracy_drop:
        reasons.append(
            f"Refusal accuracy dropped {b - c:.3f} ({b:.3f} -> {c:.3f}), "
            f"tolerance {thresholds.max_refusal_accuracy_drop:.3f}"
        )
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
    b, c = record("mean_cost_usd")
    rise = _pct_rise(b, c)
    diffs["mean_cost_usd"]["rise_pct"] = rise
    if rise > thresholds.max_mean_cost_rise_pct:
        reasons.append(
            f"Mean cost rose {rise:.1f}% (${b:.6f} -> ${c:.6f}), "
            f"tolerance {thresholds.max_mean_cost_rise_pct:.1f}%"
        )
    record("pass_rate")
    record("citation_accuracy")

    return GateVerdict(passed=not reasons, reasons=reasons, diffs=diffs)
