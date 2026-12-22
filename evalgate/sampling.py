"""Online-eval trace sampling, evaluation runner, and AgentEvalReport I/O.

Pure Python standard library only. Provides deterministic seeded and
hash-based streaming sampling with priority retention for errors,
high-latency, and high-cost traces.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
import uuid
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from .judge import Judge, JudgeInput, JudgeRubric, JudgeVerdict
from .trace_model import Trace
from .trajectory import TrajectoryExpectation, TrajectoryScore, evaluate_traces


def _require_unit_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number between 0.0 and 1.0")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0, got {result}")
    return result


def _require_optional_non_negative_float(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a non-negative finite number or None")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{field_name} must be non-negative and finite")
    return result


def _require_optional_non_negative_int(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer or None")
    return value


@dataclass
class SamplingPolicy:
    """Configuration for OnlineSampler."""

    sample_rate: float = 1.0
    max_samples: int | None = None
    always_sample_errors: bool = True
    high_latency_ms: float | None = None
    high_cost_usd: float | None = None
    seed: int = 42
    deterministic_hash: bool = False

    def __post_init__(self) -> None:
        self.sample_rate = _require_unit_float(
            self.sample_rate, "SamplingPolicy.sample_rate"
        )
        self.max_samples = _require_optional_non_negative_int(
            self.max_samples, "SamplingPolicy.max_samples"
        )
        if not isinstance(self.always_sample_errors, bool):
            raise ValueError("SamplingPolicy.always_sample_errors must be a boolean")
        self.high_latency_ms = _require_optional_non_negative_float(
            self.high_latency_ms, "SamplingPolicy.high_latency_ms"
        )
        self.high_cost_usd = _require_optional_non_negative_float(
            self.high_cost_usd, "SamplingPolicy.high_cost_usd"
        )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("SamplingPolicy.seed must be an integer")
        if not isinstance(self.deterministic_hash, bool):
            raise ValueError("SamplingPolicy.deterministic_hash must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "max_samples": self.max_samples,
            "always_sample_errors": self.always_sample_errors,
            "high_latency_ms": self.high_latency_ms,
            "high_cost_usd": self.high_cost_usd,
            "seed": self.seed,
            "deterministic_hash": self.deterministic_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SamplingPolicy":
        if not isinstance(data, dict):
            raise ValueError(
                f"SamplingPolicy must be an object, got {type(data).__name__}"
            )
        return cls(
            sample_rate=data.get("sample_rate", 1.0),
            max_samples=data.get("max_samples"),
            always_sample_errors=data.get("always_sample_errors", True),
            high_latency_ms=data.get("high_latency_ms"),
            high_cost_usd=data.get("high_cost_usd"),
            seed=data.get("seed", 42),
            deterministic_hash=data.get("deterministic_hash", False),
        )


@dataclass
class SampledTrace:
    """One trace selected by OnlineSampler along with the selection reason."""

    trace: Trace
    reason: str


@dataclass
class SamplingResult:
    """Summary and selected traces produced by OnlineSampler.sample()."""

    total_seen: int
    sampled: list[SampledTrace]
    reason_counts: dict[str, int]
    effective_rate: float
    policy: SamplingPolicy

    @property
    def traces(self) -> list[Trace]:
        return [item.trace for item in self.sampled]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_seen": self.total_seen,
            "sampled_count": len(self.sampled),
            "effective_rate": self.effective_rate,
            "reason_counts": dict(self.reason_counts),
            "policy": self.policy.to_dict(),
            "sampled_trace_ids": [
                {"trace_id": item.trace.trace_id, "reason": item.reason}
                for item in self.sampled
            ],
        }


class OnlineSampler:
    """Streaming sampler with priority retention for errors, slow, and costly traces."""

    def __init__(self, policy: SamplingPolicy | None = None) -> None:
        self.policy = policy or SamplingPolicy()

    def _hash_accept(self, trace_id: str) -> bool:
        if self.policy.sample_rate <= 0.0:
            return False
        if self.policy.sample_rate >= 1.0:
            return True
        digest = hashlib.sha256(
            f"{self.policy.seed}:{trace_id}".encode("utf-8")
        ).digest()
        value = int.from_bytes(digest[:8], "big") / float(1 << 64)
        return value < self.policy.sample_rate

    def _priority_reason(self, trace: Trace) -> str | None:
        if self.policy.always_sample_errors and trace.has_errors:
            return "error"
        if (
            self.policy.high_latency_ms is not None
            and trace.total_latency_ms >= self.policy.high_latency_ms
        ):
            return "high_latency"
        if (
            self.policy.high_cost_usd is not None
            and trace.total_cost_usd >= self.policy.high_cost_usd
        ):
            return "high_cost"
        return None

    def sample(self, traces: Iterable[Trace]) -> SamplingResult:
        rng = random.Random(self.policy.seed)
        max_samples = self.policy.max_samples
        priority_items: list[tuple[int, SampledTrace]] = []
        normal_items: list[tuple[int, SampledTrace]] = []
        priority_seen = 0
        normal_seen = 0
        total_seen = 0

        for idx, trace in enumerate(traces):
            total_seen += 1
            reason = self._priority_reason(trace)
            if reason is not None:
                item = SampledTrace(trace=trace, reason=reason)
                if max_samples is None:
                    priority_items.append((idx, item))
                elif max_samples > 0:
                    priority_seen += 1
                    if len(priority_items) < max_samples:
                        priority_items.append((idx, item))
                    else:
                        slot = rng.randrange(priority_seen)
                        if slot < max_samples:
                            priority_items[slot] = (idx, item)
                continue

            if self.policy.deterministic_hash:
                accepted = self._hash_accept(trace.trace_id)
            else:
                accepted = self.policy.sample_rate >= 1.0 or (
                    self.policy.sample_rate > 0.0
                    and rng.random() < self.policy.sample_rate
                )
            if not accepted:
                continue

            item = SampledTrace(trace=trace, reason="random")
            if max_samples is None:
                normal_items.append((idx, item))
            elif max_samples > 0:
                normal_seen += 1
                if len(normal_items) < max_samples:
                    normal_items.append((idx, item))
                else:
                    slot = rng.randrange(normal_seen)
                    if slot < max_samples:
                        normal_items[slot] = (idx, item)

        if max_samples == 0:
            selected: list[tuple[int, SampledTrace]] = []
        elif max_samples is None:
            selected = priority_items + normal_items
        else:
            remaining = max(0, max_samples - len(priority_items))
            selected = priority_items + normal_items[:remaining]

        selected.sort(key=lambda pair: pair[0])
        sampled = [item for _, item in selected]
        counts = dict(Counter(item.reason for item in sampled))
        effective_rate = len(sampled) / total_seen if total_seen else 0.0
        return SamplingResult(
            total_seen=total_seen,
            sampled=sampled,
            reason_counts=counts,
            effective_rate=effective_rate,
            policy=self.policy,
        )


@dataclass
class AgentEvalReport:
    """Serialized evaluation report for an agent trace run."""

    dataset_name: str
    report_type: str = "agent"
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: float = field(default_factory=time.time)
    aggregate_metrics: dict[str, float] = field(default_factory=dict)
    trajectory_scores: list[TrajectoryScore] = field(default_factory=list)
    sampling: dict[str, Any] = field(default_factory=dict)
    judge_verdicts: list[JudgeVerdict] = field(default_factory=list)
    calibration: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_type": self.report_type,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "dataset_name": self.dataset_name,
            "aggregate_metrics": dict(self.aggregate_metrics),
            "trajectory_scores": [s.to_dict() for s in self.trajectory_scores],
            "sampling": dict(self.sampling),
            "judge_verdicts": [v.to_dict() for v in self.judge_verdicts],
            "calibration": (
                dict(self.calibration) if self.calibration is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentEvalReport":
        if not isinstance(data, dict):
            raise ValueError(
                f"AgentEvalReport must be an object, got {type(data).__name__}"
            )
        return cls(
            dataset_name=str(data.get("dataset_name", "unknown")),
            report_type=str(data.get("report_type", "agent")),
            run_id=str(data.get("run_id", uuid.uuid4().hex[:12])),
            timestamp=float(data.get("timestamp", time.time())),
            aggregate_metrics={
                k: float(v) for k, v in data.get("aggregate_metrics", {}).items()
            },
            trajectory_scores=[
                TrajectoryScore.from_dict(s)
                for s in data.get("trajectory_scores", [])
            ],
            sampling=dict(data.get("sampling", {})),
            judge_verdicts=[
                JudgeVerdict.from_dict(v) for v in data.get("judge_verdicts", [])
            ],
            calibration=(
                dict(data["calibration"])
                if data.get("calibration") is not None
                else None
            ),
        )


def run_online_eval(
    traces: Iterable[Trace],
    *,
    policy: SamplingPolicy | None = None,
    expectations: (
        dict[str, TrajectoryExpectation] | list[TrajectoryExpectation] | None
    ) = None,
    judge: Judge | None = None,
    rubric: JudgeRubric | None = None,
    dataset_name: str = "online-traces",
) -> AgentEvalReport:
    """Sample traces, score trajectories, and optionally evaluate with a Judge."""
    if judge is not None and rubric is None:
        raise ValueError("rubric is required when judge is provided")

    sampling_result = OnlineSampler(policy).sample(traces)
    agg, traj_scores = evaluate_traces(sampling_result.traces, expectations)
    agg["traces_seen"] = float(sampling_result.total_seen)
    agg["traces_sampled"] = float(len(sampling_result.sampled))
    agg["sample_rate_effective"] = sampling_result.effective_rate

    verdicts: list[JudgeVerdict] = []
    if judge is not None and rubric is not None and sampling_result.traces:
        inputs = [JudgeInput.from_trace(t) for t in sampling_result.traces]
        verdicts = judge.evaluate_batch(inputs, rubric)
        highest_label = rubric.labels[-1]
        agg["judge_mean_score"] = mean(v.score for v in verdicts)
        agg["judge_pass_rate"] = mean(
            1.0 if v.label == highest_label else 0.0 for v in verdicts
        )
        agg["judge_total_cost_usd"] = sum(v.cost_usd for v in verdicts)

    return AgentEvalReport(
        dataset_name=dataset_name,
        aggregate_metrics=agg,
        trajectory_scores=traj_scores,
        sampling=sampling_result.to_dict(),
        judge_verdicts=verdicts,
    )


def save_agent_report(report: AgentEvalReport, path: str | Path) -> Path:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return file_path


def load_agent_report(path: str | Path) -> AgentEvalReport:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Agent report file not found: {file_path}")
    return AgentEvalReport.from_dict(json.loads(file_path.read_text(encoding="utf-8")))
