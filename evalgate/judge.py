"""LLM-as-judge interface, deterministic fakes, calibration, and bias checks.

Pure Python standard library only. This module defines the judge contract
and statistical calibration checks (Cohen's kappa, weighted kappa,
confusion matrices, position-bias swap checks, and verbosity-bias checks)
without bundling any live network or provider SDK calls.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from .trace_model import Trace

VALID_PAIRWISE_WINNERS: frozenset[str] = frozenset({"A", "B", "tie"})


class JudgeError(ValueError):
    """Raised when judge inputs, rubrics, verdicts, or calibration data are invalid."""


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise JudgeError(f"{field_name} must be a non-empty string")
    return value


def _require_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise JudgeError(f"{field_name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise JudgeError(f"{field_name} must be finite")
    return result


def _require_unit_float(value: Any, field_name: str) -> float:
    result = _require_finite_float(value, field_name)
    if not 0.0 <= result <= 1.0:
        raise JudgeError(f"{field_name} must be between 0.0 and 1.0, got {result}")
    return result


def _require_non_negative_float(value: Any, field_name: str) -> float:
    result = _require_finite_float(value, field_name)
    if result < 0.0:
        raise JudgeError(f"{field_name} must be non-negative")
    return result


@dataclass
class JudgeRubric:
    """Ordered evaluation rubric mapping categorical labels to [0.0, 1.0] scores."""

    name: str
    description: str
    labels: list[str] = field(default_factory=lambda: ["fail", "pass"])
    score_map: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "JudgeRubric.name")
        _require_non_empty_str(self.description, "JudgeRubric.description")
        if not isinstance(self.labels, list) or len(self.labels) < 2:
            raise JudgeError("JudgeRubric.labels must contain at least 2 labels")
        seen: set[str] = set()
        for label in self.labels:
            _require_non_empty_str(label, "JudgeRubric.labels entry")
            if label in seen:
                raise JudgeError(f"JudgeRubric.labels contains duplicate {label!r}")
            seen.add(label)

        if not self.score_map:
            denom = len(self.labels) - 1
            self.score_map = {
                label: idx / denom for idx, label in enumerate(self.labels)
            }
        else:
            if not isinstance(self.score_map, dict):
                raise JudgeError("JudgeRubric.score_map must be a dict")
            unknown = set(self.score_map) - seen
            if unknown:
                raise JudgeError(
                    f"JudgeRubric.score_map contains unknown label(s): "
                    f"{sorted(unknown)}"
                )
            missing = seen - set(self.score_map)
            if missing:
                raise JudgeError(
                    f"JudgeRubric.score_map missing label(s): {sorted(missing)}"
                )
            self.score_map = {
                label: _require_unit_float(
                    self.score_map[label], f"JudgeRubric.score_map[{label!r}]"
                )
                for label in self.labels
            }

    def score_for(self, label: str) -> float:
        if label not in self.score_map:
            raise JudgeError(
                f"Unknown label {label!r} for rubric {self.name!r}; "
                f"expected one of {self.labels}"
            )
        return self.score_map[label]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "labels": list(self.labels),
            "score_map": dict(self.score_map),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JudgeRubric":
        if not isinstance(data, dict):
            raise JudgeError(
                f"JudgeRubric must be an object, got {type(data).__name__}"
            )
        missing = [k for k in ("name", "description") if k not in data]
        if missing:
            raise JudgeError(
                f"JudgeRubric missing required field(s): {', '.join(missing)}"
            )
        return cls(
            name=data["name"],
            description=data["description"],
            labels=data.get("labels", ["fail", "pass"]),
            score_map=data.get("score_map", {}),
        )


@dataclass
class JudgeInput:
    """One item to be graded by a Judge."""

    item_id: str
    prompt: str
    response: str
    reference: str | None = None
    context: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.item_id, "JudgeInput.item_id")
        if not isinstance(self.prompt, str):
            raise JudgeError("JudgeInput.prompt must be a string")
        if not isinstance(self.response, str):
            raise JudgeError("JudgeInput.response must be a string")
        if self.reference is not None and not isinstance(self.reference, str):
            raise JudgeError("JudgeInput.reference must be a string or None")
        if not isinstance(self.context, list) or not all(
            isinstance(c, str) for c in self.context
        ):
            raise JudgeError("JudgeInput.context must be a list of strings")
        if not isinstance(self.metadata, dict):
            raise JudgeError("JudgeInput.metadata must be a dict")

    @classmethod
    def from_trace(
        cls, trace: Trace, *, reference: str | None = None
    ) -> "JudgeInput":
        context = [
            f"{tc.name}({json.dumps(tc.arguments, sort_keys=True)}) -> {tc.status}"
            for tc in trace.tool_calls
        ]
        return cls(
            item_id=trace.trace_id,
            prompt=trace.input,
            response=trace.output,
            reference=reference,
            context=context,
            metadata=dict(trace.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "prompt": self.prompt,
            "response": self.response,
            "reference": self.reference,
            "context": list(self.context),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JudgeInput":
        if not isinstance(data, dict):
            raise JudgeError(
                f"JudgeInput must be an object, got {type(data).__name__}"
            )
        missing = [k for k in ("item_id", "prompt", "response") if k not in data]
        if missing:
            raise JudgeError(
                f"JudgeInput missing required field(s): {', '.join(missing)}"
            )
        return cls(
            item_id=data["item_id"],
            prompt=data["prompt"],
            response=data["response"],
            reference=data.get("reference"),
            context=data.get("context", []),
            metadata=data.get("metadata", {}),
        )


@dataclass
class JudgeVerdict:
    """Single-item judgment returned by a Judge."""

    item_id: str
    label: str
    score: float
    reasoning: str = ""
    judge_name: str = "unknown"
    latency_ms: float = 0.0
    cost_usd: float = 0.0

    def __post_init__(self) -> None:
        _require_non_empty_str(self.item_id, "JudgeVerdict.item_id")
        _require_non_empty_str(self.label, "JudgeVerdict.label")
        self.score = _require_unit_float(self.score, "JudgeVerdict.score")
        if not isinstance(self.reasoning, str):
            raise JudgeError("JudgeVerdict.reasoning must be a string")
        if not isinstance(self.judge_name, str):
            raise JudgeError("JudgeVerdict.judge_name must be a string")
        self.latency_ms = _require_non_negative_float(
            self.latency_ms, "JudgeVerdict.latency_ms"
        )
        self.cost_usd = _require_non_negative_float(
            self.cost_usd, "JudgeVerdict.cost_usd"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "label": self.label,
            "score": self.score,
            "reasoning": self.reasoning,
            "judge_name": self.judge_name,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JudgeVerdict":
        if not isinstance(data, dict):
            raise JudgeError(
                f"JudgeVerdict must be an object, got {type(data).__name__}"
            )
        missing = [k for k in ("item_id", "label", "score") if k not in data]
        if missing:
            raise JudgeError(
                f"JudgeVerdict missing required field(s): {', '.join(missing)}"
            )
        return cls(
            item_id=data["item_id"],
            label=data["label"],
            score=data["score"],
            reasoning=data.get("reasoning", ""),
            judge_name=data.get("judge_name", "unknown"),
            latency_ms=data.get("latency_ms", 0.0),
            cost_usd=data.get("cost_usd", 0.0),
        )


@dataclass
class PairwiseCase:
    """Two candidate responses compared under the same prompt for bias testing."""

    item_id: str
    prompt: str
    response_a: str
    response_b: str

    def __post_init__(self) -> None:
        _require_non_empty_str(self.item_id, "PairwiseCase.item_id")
        if not isinstance(self.prompt, str):
            raise JudgeError("PairwiseCase.prompt must be a string")
        if not isinstance(self.response_a, str):
            raise JudgeError("PairwiseCase.response_a must be a string")
        if not isinstance(self.response_b, str):
            raise JudgeError("PairwiseCase.response_b must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "prompt": self.prompt,
            "response_a": self.response_a,
            "response_b": self.response_b,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PairwiseCase":
        if not isinstance(data, dict):
            raise JudgeError(
                f"PairwiseCase must be an object, got {type(data).__name__}"
            )
        missing = [
            k for k in ("item_id", "prompt", "response_a", "response_b") if k not in data
        ]
        if missing:
            raise JudgeError(
                f"PairwiseCase missing required field(s): {', '.join(missing)}"
            )
        return cls(
            item_id=data["item_id"],
            prompt=data["prompt"],
            response_a=data["response_a"],
            response_b=data["response_b"],
        )


@dataclass
class PairwiseChoice:
    """Outcome of a pairwise judge comparison."""

    item_id: str
    winner: str
    reasoning: str = ""
    judge_name: str = "unknown"

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str):
            raise JudgeError("PairwiseChoice.item_id must be a string")
        if self.winner not in VALID_PAIRWISE_WINNERS:
            raise JudgeError(
                f"PairwiseChoice.winner must be one of "
                f"{sorted(VALID_PAIRWISE_WINNERS)}, got {self.winner!r}"
            )
        if not isinstance(self.reasoning, str):
            raise JudgeError("PairwiseChoice.reasoning must be a string")
        if not isinstance(self.judge_name, str):
            raise JudgeError("PairwiseChoice.judge_name must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "winner": self.winner,
            "reasoning": self.reasoning,
            "judge_name": self.judge_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PairwiseChoice":
        if not isinstance(data, dict):
            raise JudgeError(
                f"PairwiseChoice must be an object, got {type(data).__name__}"
            )
        missing = [k for k in ("item_id", "winner") if k not in data]
        if missing:
            raise JudgeError(
                f"PairwiseChoice missing required field(s): {', '.join(missing)}"
            )
        return cls(
            item_id=data["item_id"],
            winner=data["winner"],
            reasoning=data.get("reasoning", ""),
            judge_name=data.get("judge_name", "unknown"),
        )


@dataclass
class HumanLabel:
    """Reference human annotation for calibrating a judge."""

    item_id: str
    label: str
    annotator: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_str(self.item_id, "HumanLabel.item_id")
        _require_non_empty_str(self.label, "HumanLabel.label")
        if not isinstance(self.annotator, str):
            raise JudgeError("HumanLabel.annotator must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "label": self.label,
            "annotator": self.annotator,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HumanLabel":
        if not isinstance(data, dict):
            raise JudgeError(
                f"HumanLabel must be an object, got {type(data).__name__}"
            )
        missing = [k for k in ("item_id", "label") if k not in data]
        if missing:
            raise JudgeError(
                f"HumanLabel missing required field(s): {', '.join(missing)}"
            )
        return cls(
            item_id=data["item_id"],
            label=data["label"],
            annotator=data.get("annotator", ""),
        )


class Judge(ABC):
    """Abstract base class for evaluation judges."""

    name: str = "judge"

    @abstractmethod
    def evaluate(self, item: JudgeInput, rubric: JudgeRubric) -> JudgeVerdict:
        """Grade a single JudgeInput against a JudgeRubric."""
        raise NotImplementedError

    def compare(
        self,
        prompt: str,
        response_a: str,
        response_b: str,
        rubric: JudgeRubric,
        *,
        item_id: str = "",
    ) -> PairwiseChoice:
        """Compare two candidate responses; defaults to pointwise score comparison."""
        va = self.evaluate(
            JudgeInput(item_id=f"{item_id}:A", prompt=prompt, response=response_a),
            rubric,
        )
        vb = self.evaluate(
            JudgeInput(item_id=f"{item_id}:B", prompt=prompt, response=response_b),
            rubric,
        )
        if va.score > vb.score:
            winner = "A"
        elif vb.score > va.score:
            winner = "B"
        else:
            winner = "tie"
        return PairwiseChoice(
            item_id=item_id,
            winner=winner,
            reasoning=f"pointwise scores A={va.score:.3f}, B={vb.score:.3f}",
            judge_name=self.name,
        )

    def evaluate_batch(
        self, items: list[JudgeInput], rubric: JudgeRubric
    ) -> list[JudgeVerdict]:
        """Evaluate a batch of items and verify every emitted label matches rubric."""
        valid = set(rubric.labels)
        verdicts: list[JudgeVerdict] = []
        for item in items:
            verdict = self.evaluate(item, rubric)
            if verdict.label not in valid:
                raise JudgeError(
                    f"Judge {self.name!r} emitted invalid label {verdict.label!r} "
                    f"for item {item.item_id!r}; expected one of {rubric.labels}"
                )
            verdicts.append(verdict)
        return verdicts


class FakeJudge(Judge):
    """Deterministic offline judge for unit tests and CI (zero network calls)."""

    def __init__(
        self,
        *,
        label_map: dict[str, str] | None = None,
        scorer: Callable[[JudgeInput, JudgeRubric], str] | None = None,
        default_label: str | None = None,
        pairwise_fn: Callable[[str, str, str, JudgeRubric], str] | None = None,
        position_bias: str | None = None,
        name: str = "fake-judge",
    ) -> None:
        if position_bias not in {None, "A", "B"}:
            raise JudgeError(
                f"position_bias must be None, 'A', or 'B', got {position_bias!r}"
            )
        self.label_map = dict(label_map) if label_map is not None else {}
        self.scorer = scorer
        self.default_label = default_label
        self.pairwise_fn = pairwise_fn
        self.position_bias = position_bias
        self.name = name

    def evaluate(self, item: JudgeInput, rubric: JudgeRubric) -> JudgeVerdict:
        if item.item_id in self.label_map:
            label = self.label_map[item.item_id]
            reason = "label_map"
        elif self.scorer is not None:
            label = self.scorer(item, rubric)
            reason = "scorer"
        elif self.default_label is not None:
            label = self.default_label
            reason = "default_label"
        else:
            label = rubric.labels[-1]
            reason = "rubric_highest"
        score = rubric.score_for(label)
        return JudgeVerdict(
            item_id=item.item_id,
            label=label,
            score=score,
            reasoning=f"fake judge decision via {reason}",
            judge_name=self.name,
        )

    def compare(
        self,
        prompt: str,
        response_a: str,
        response_b: str,
        rubric: JudgeRubric,
        *,
        item_id: str = "",
    ) -> PairwiseChoice:
        if self.position_bias is not None:
            return PairwiseChoice(
                item_id=item_id,
                winner=self.position_bias,
                reasoning=f"simulated position bias toward {self.position_bias}",
                judge_name=self.name,
            )
        if self.pairwise_fn is not None:
            winner = self.pairwise_fn(prompt, response_a, response_b, rubric)
            return PairwiseChoice(
                item_id=item_id,
                winner=winner,
                reasoning="fake judge pairwise_fn",
                judge_name=self.name,
            )
        return super().compare(
            prompt, response_a, response_b, rubric, item_id=item_id
        )


class CallableJudge(Judge):
    """Pluggable judge wrapper around user-supplied Python callables."""

    def __init__(
        self,
        fn: Callable[[JudgeInput, JudgeRubric], JudgeVerdict | dict[str, Any]],
        *,
        compare_fn: (
            Callable[[str, str, str, JudgeRubric], PairwiseChoice | str] | None
        ) = None,
        name: str = "callable-judge",
    ) -> None:
        self._fn = fn
        self._compare_fn = compare_fn
        self.name = name

    def evaluate(self, item: JudgeInput, rubric: JudgeRubric) -> JudgeVerdict:
        raw = self._fn(item, rubric)
        if isinstance(raw, JudgeVerdict):
            return raw
        if isinstance(raw, dict):
            data = dict(raw)
            data.setdefault("item_id", item.item_id)
            data.setdefault("judge_name", self.name)
            return JudgeVerdict.from_dict(data)
        raise JudgeError(
            f"CallableJudge fn must return JudgeVerdict or dict, got {type(raw).__name__}"
        )

    def compare(
        self,
        prompt: str,
        response_a: str,
        response_b: str,
        rubric: JudgeRubric,
        *,
        item_id: str = "",
    ) -> PairwiseChoice:
        if self._compare_fn is None:
            return super().compare(
                prompt, response_a, response_b, rubric, item_id=item_id
            )
        raw = self._compare_fn(prompt, response_a, response_b, rubric)
        if isinstance(raw, PairwiseChoice):
            return raw
        if isinstance(raw, str):
            return PairwiseChoice(
                item_id=item_id,
                winner=raw,
                reasoning="callable judge compare_fn",
                judge_name=self.name,
            )
        raise JudgeError(
            "CallableJudge compare_fn must return PairwiseChoice or str, "
            f"got {type(raw).__name__}"
        )


def _validate_label_pair(
    labels_a: list[str], labels_b: list[str]
) -> tuple[list[str], list[str]]:
    if not labels_a or not labels_b:
        raise JudgeError("Label lists must be non-empty")
    if len(labels_a) != len(labels_b):
        raise JudgeError(
            f"Label lists must have equal length, got {len(labels_a)} and {len(labels_b)}"
        )
    return labels_a, labels_b


def _resolve_label_list(
    labels_a: list[str], labels_b: list[str], labels: list[str] | None
) -> list[str]:
    observed = set(labels_a) | set(labels_b)
    if labels is None:
        return sorted(observed)
    label_list = list(labels)
    if len(set(label_list)) != len(label_list):
        raise JudgeError("labels must not contain duplicates")
    unknown = observed - set(label_list)
    if unknown:
        raise JudgeError(
            f"Observed label(s) not present in allowed labels: {sorted(unknown)}"
        )
    return label_list


def agreement_rate(labels_a: list[str], labels_b: list[str]) -> float:
    """Raw fraction of items where two annotators emit the exact same label."""
    a, b = _validate_label_pair(labels_a, labels_b)
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def confusion_matrix(
    human_labels: list[str],
    judge_labels: list[str],
    *,
    labels: list[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Confusion matrix keyed as matrix[human_label][judge_label]."""
    h_list, j_list = _validate_label_pair(human_labels, judge_labels)
    label_list = _resolve_label_list(h_list, j_list, labels)
    matrix = {h: {j: 0 for j in label_list} for h in label_list}
    for h, j in zip(h_list, j_list):
        matrix[h][j] += 1
    return matrix


def cohens_kappa(
    labels_a: list[str],
    labels_b: list[str],
    *,
    labels: list[str] | None = None,
) -> float:
    """Unweighted Cohen's kappa coefficient for two categorical raters."""
    a, b = _validate_label_pair(labels_a, labels_b)
    label_list = _resolve_label_list(a, b, labels)
    n = len(a)
    p_o = sum(1 for x, y in zip(a, b) if x == y) / n
    counts_a = Counter(a)
    counts_b = Counter(b)
    p_e = sum((counts_a[lbl] / n) * (counts_b[lbl] / n) for lbl in label_list)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return (p_o - p_e) / (1.0 - p_e)


def weighted_cohens_kappa(
    labels_a: list[str],
    labels_b: list[str],
    ordered_labels: list[str],
    *,
    weights: str = "linear",
) -> float:
    """Weighted Cohen's kappa for ordinal labels ('linear' or 'quadratic')."""
    a, b = _validate_label_pair(labels_a, labels_b)
    if weights not in {"linear", "quadratic"}:
        raise JudgeError(
            f"weights must be 'linear' or 'quadratic', got {weights!r}"
        )
    if len(ordered_labels) < 2:
        raise JudgeError("ordered_labels must contain at least 2 labels")
    label_list = _resolve_label_list(a, b, ordered_labels)
    k = len(label_list)
    idx = {lbl: i for i, lbl in enumerate(label_list)}
    n = len(a)

    def w(i: int, j: int) -> float:
        dist = abs(i - j) / (k - 1)
        return dist if weights == "linear" else dist * dist

    d_o = sum(w(idx[x], idx[y]) for x, y in zip(a, b)) / n
    counts_a = Counter(a)
    counts_b = Counter(b)
    d_e = sum(
        w(i, j) * (counts_a[la] / n) * (counts_b[lb] / n)
        for i, la in enumerate(label_list)
        for j, lb in enumerate(label_list)
    )
    if abs(d_e) < 1e-12:
        return 1.0
    return 1.0 - (d_o / d_e)


def interpret_kappa(kappa: float) -> str:
    """Landis & Koch (1977) qualitative agreement band for Cohen's kappa."""
    if kappa < 0.0:
        return "poor"
    if kappa < 0.20:
        return "slight"
    if kappa < 0.40:
        return "fair"
    if kappa < 0.60:
        return "moderate"
    if kappa < 0.80:
        return "substantial"
    return "almost_perfect"


@dataclass
class CalibrationReport:
    """Result of calibrating a Judge against human reference labels."""

    judge_name: str
    rubric_name: str
    items_evaluated: int
    agreement_rate: float
    cohens_kappa: float
    weighted_kappa: float
    kappa_band: str
    confusion_matrix: dict[str, dict[str, int]]
    mean_judge_score: float
    min_kappa: float
    calibrated: bool
    verdicts: list[JudgeVerdict] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "judge_name": self.judge_name,
            "rubric_name": self.rubric_name,
            "items_evaluated": self.items_evaluated,
            "agreement_rate": self.agreement_rate,
            "cohens_kappa": self.cohens_kappa,
            "weighted_kappa": self.weighted_kappa,
            "kappa_band": self.kappa_band,
            "confusion_matrix": {
                h: dict(row) for h, row in self.confusion_matrix.items()
            },
            "mean_judge_score": self.mean_judge_score,
            "min_kappa": self.min_kappa,
            "calibrated": self.calibrated,
            "verdicts": [v.to_dict() for v in self.verdicts],
        }


def calibrate_judge(
    judge: Judge,
    items: list[JudgeInput],
    human_labels: list[HumanLabel] | dict[str, str],
    rubric: JudgeRubric,
    *,
    min_kappa: float = 0.6,
    weights: str = "linear",
) -> CalibrationReport:
    """Run a judge over labeled items and compute agreement + kappa vs human labels."""
    if not items:
        raise JudgeError("Cannot calibrate judge with an empty items list")
    seen_items: set[str] = set()
    for item in items:
        if item.item_id in seen_items:
            raise JudgeError(f"Duplicate item_id in items: {item.item_id!r}")
        seen_items.add(item.item_id)

    label_map: dict[str, str] = {}
    if isinstance(human_labels, dict):
        label_map = dict(human_labels)
    else:
        for hl in human_labels:
            if hl.item_id in label_map:
                raise JudgeError(
                    f"Duplicate human label for item_id {hl.item_id!r}"
                )
            label_map[hl.item_id] = hl.label

    valid_labels = set(rubric.labels)
    human_seq: list[str] = []
    for item in items:
        if item.item_id not in label_map:
            raise JudgeError(
                f"Missing human label for item_id {item.item_id!r}"
            )
        lbl = label_map[item.item_id]
        if lbl not in valid_labels:
            raise JudgeError(
                f"Human label {lbl!r} for item {item.item_id!r} not in rubric labels "
                f"{rubric.labels}"
            )
        human_seq.append(lbl)

    verdicts = judge.evaluate_batch(items, rubric)
    judge_seq = [v.label for v in verdicts]

    agree = agreement_rate(human_seq, judge_seq)
    kappa = cohens_kappa(human_seq, judge_seq, labels=rubric.labels)
    w_kappa = weighted_cohens_kappa(
        human_seq, judge_seq, rubric.labels, weights=weights
    )
    matrix = confusion_matrix(human_seq, judge_seq, labels=rubric.labels)
    mean_score = mean(v.score for v in verdicts)

    return CalibrationReport(
        judge_name=judge.name,
        rubric_name=rubric.name,
        items_evaluated=len(items),
        agreement_rate=agree,
        cohens_kappa=kappa,
        weighted_kappa=w_kappa,
        kappa_band=interpret_kappa(kappa),
        confusion_matrix=matrix,
        mean_judge_score=mean_score,
        min_kappa=min_kappa,
        calibrated=kappa >= min_kappa,
        verdicts=verdicts,
    )


@dataclass
class PositionBiasReport:
    """Result of A/B swap consistency check for position bias."""

    judge_name: str
    pairs_evaluated: int
    consistent_count: int
    flip_count: int
    flip_rate: float
    consistency_rate: float
    first_position_rate: float
    second_position_rate: float
    tie_rate: float
    max_flip_rate: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "judge_name": self.judge_name,
            "pairs_evaluated": self.pairs_evaluated,
            "consistent_count": self.consistent_count,
            "flip_count": self.flip_count,
            "flip_rate": self.flip_rate,
            "consistency_rate": self.consistency_rate,
            "first_position_rate": self.first_position_rate,
            "second_position_rate": self.second_position_rate,
            "tie_rate": self.tie_rate,
            "max_flip_rate": self.max_flip_rate,
            "passed": self.passed,
        }


def check_position_bias(
    judge: Judge,
    pairs: list[PairwiseCase],
    rubric: JudgeRubric,
    *,
    max_flip_rate: float = 0.1,
) -> PositionBiasReport:
    """Evaluate A/B order-swap consistency to detect position bias."""
    if not pairs:
        raise JudgeError("Cannot check position bias with an empty pairs list")
    _require_unit_float(max_flip_rate, "max_flip_rate")

    consistent = 0
    first_wins = 0
    second_wins = 0
    ties = 0

    for pair in pairs:
        fwd = judge.compare(
            pair.prompt,
            pair.response_a,
            pair.response_b,
            rubric,
            item_id=pair.item_id,
        )
        rev = judge.compare(
            pair.prompt,
            pair.response_b,
            pair.response_a,
            rubric,
            item_id=f"{pair.item_id}:swapped",
        )
        for choice in (fwd.winner, rev.winner):
            if choice == "A":
                first_wins += 1
            elif choice == "B":
                second_wins += 1
            else:
                ties += 1
        if (
            (fwd.winner == "A" and rev.winner == "B")
            or (fwd.winner == "B" and rev.winner == "A")
            or (fwd.winner == "tie" and rev.winner == "tie")
        ):
            consistent += 1

    total_pairs = len(pairs)
    flips = total_pairs - consistent
    flip_rate = flips / total_pairs
    total_decisions = 2 * total_pairs

    return PositionBiasReport(
        judge_name=judge.name,
        pairs_evaluated=total_pairs,
        consistent_count=consistent,
        flip_count=flips,
        flip_rate=flip_rate,
        consistency_rate=1.0 - flip_rate,
        first_position_rate=first_wins / total_decisions,
        second_position_rate=second_wins / total_decisions,
        tie_rate=ties / total_decisions,
        max_flip_rate=max_flip_rate,
        passed=flip_rate <= max_flip_rate,
    )


def pearson_correlation(xs: list[float], ys: list[float]) -> float:
    """Pearson product-moment correlation coefficient r."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise JudgeError(
            "pearson_correlation requires two equal-length lists with at least 2 values"
        )
    mean_x = mean(xs)
    mean_y = mean(ys)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0.0 or var_y == 0.0:
        return 0.0
    return cov / math.sqrt(var_x * var_y)


@dataclass
class VerbosityBiasReport:
    """Result of checking correlation between response length and judge score."""

    judge_name: str
    items_evaluated: int
    length_score_correlation: float
    mean_length_by_label: dict[str, float]
    max_abs_correlation: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "judge_name": self.judge_name,
            "items_evaluated": self.items_evaluated,
            "length_score_correlation": self.length_score_correlation,
            "mean_length_by_label": dict(self.mean_length_by_label),
            "max_abs_correlation": self.max_abs_correlation,
            "passed": self.passed,
        }


def check_verbosity_bias(
    items: list[JudgeInput],
    verdicts: list[JudgeVerdict],
    *,
    max_abs_correlation: float = 0.5,
) -> VerbosityBiasReport:
    """Check whether judge scores correlate strongly with response character length."""
    _require_unit_float(max_abs_correlation, "max_abs_correlation")
    verdict_by_id: dict[str, JudgeVerdict] = {}
    for verdict in verdicts:
        if verdict.item_id in verdict_by_id:
            raise JudgeError(
                f"Duplicate verdict for item_id {verdict.item_id!r}"
            )
        verdict_by_id[verdict.item_id] = verdict

    lengths: list[float] = []
    scores: list[float] = []
    lengths_by_label: dict[str, list[float]] = {}
    judge_name = verdicts[0].judge_name if verdicts else "unknown"

    for item in items:
        if item.item_id not in verdict_by_id:
            raise JudgeError(
                f"Missing verdict for item_id {item.item_id!r}"
            )
        verdict = verdict_by_id[item.item_id]
        length = float(len(item.response))
        lengths.append(length)
        scores.append(verdict.score)
        lengths_by_label.setdefault(verdict.label, []).append(length)

    if len(lengths) < 2:
        raise JudgeError(
            "check_verbosity_bias requires at least 2 aligned items/verdicts"
        )

    corr = pearson_correlation(lengths, scores)
    mean_by_label = {
        label: mean(vals) for label, vals in sorted(lengths_by_label.items())
    }
    return VerbosityBiasReport(
        judge_name=judge_name,
        items_evaluated=len(lengths),
        length_score_correlation=corr,
        mean_length_by_label=mean_by_label,
        max_abs_correlation=max_abs_correlation,
        passed=abs(corr) <= max_abs_correlation,
    )


def load_judge_calibration_set(
    path: str | Path,
) -> tuple[JudgeRubric, list[JudgeInput], list[HumanLabel], list[PairwiseCase]]:
    """Load a judge calibration JSON fixture."""
    file_path = Path(path)
    if not file_path.exists():
        raise JudgeError(f"Calibration file not found: {file_path}")
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise JudgeError(f"{file_path}: invalid JSON: {exc}") from exc

    if not isinstance(raw, dict):
        raise JudgeError(f"{file_path}: top-level JSON must be an object")

    missing = [k for k in ("rubric", "items", "human_labels") if k not in raw]
    if missing:
        raise JudgeError(
            f"{file_path}: missing required section(s): {', '.join(missing)}"
        )

    rubric = JudgeRubric.from_dict(raw["rubric"])
    if not isinstance(raw["items"], list):
        raise JudgeError(f"{file_path}: 'items' must be a list")
    if not isinstance(raw["human_labels"], list):
        raise JudgeError(f"{file_path}: 'human_labels' must be a list")
    raw_pairs = raw.get("pairwise_cases", [])
    if not isinstance(raw_pairs, list):
        raise JudgeError(f"{file_path}: 'pairwise_cases' must be a list")

    items = [JudgeInput.from_dict(item) for item in raw["items"]]
    human_labels = [HumanLabel.from_dict(hl) for hl in raw["human_labels"]]
    pairwise_cases = [PairwiseCase.from_dict(pair) for pair in raw_pairs]
    return rubric, items, human_labels, pairwise_cases
