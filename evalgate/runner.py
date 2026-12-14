"""Dataset runner: executes cases through an adapter and scores them."""

from __future__ import annotations

import re
import time
from statistics import mean

from . import metrics
from .adapters import Adapter
from .schemas import CaseResult, EvalCase, RunReport
from .tracing import TraceStore, estimate_cost_usd

_CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9\-_]*)\]")
_LEGAL_BRACKET_RE = re.compile(r"\[[^\[\],]+,\s*([^\[\],]+?),\s*\d{4}\]")


def extract_citations(answer: str) -> list[str]:
    """Extract [source-id] or [Court, Citation, Year] citations in order, de-duplicated."""
    matches: list[tuple[int, str]] = []
    for match in _CITATION_RE.finditer(answer):
        matches.append((match.start(), match.group(1)))
    for match in _LEGAL_BRACKET_RE.finditer(answer):
        citation = match.group(1).strip()
        if citation:
            matches.append((match.start(), citation))
    matches.sort(key=lambda item: item[0])

    seen: list[str] = []
    for _, citation in matches:
        if citation not in seen:
            seen.append(citation)
    return seen


def score_case(case: EvalCase, result: CaseResult) -> CaseResult:
    """Populate per-case metrics, pass/fail, and failure reasons in place."""
    cited = extract_citations(result.answer) or result.retrieved_sources
    result.metrics = {
        "recall_at_5": metrics.recall_at_k(
            result.retrieved_sources, case.expected_sources, k=5
        ),
        "reciprocal_rank": metrics.reciprocal_rank(
            result.retrieved_sources, case.expected_sources
        ),
        "citation_accuracy": metrics.citation_accuracy(
            cited, result.retrieved_sources, case.expected_sources or None
        ),
        "answer_contains": metrics.answer_contains_score(
            result.answer, case.expected_answer_contains
        ),
        "refusal_correct": 1.0 if result.refused == case.should_refuse else 0.0,
    }

    reasons: list[str] = []
    if result.refused != case.should_refuse:
        reasons.append(
            "expected refusal but answered"
            if case.should_refuse
            else "refused but should have answered"
        )
    if not case.should_refuse:
        if case.expected_sources:
            if result.metrics["recall_at_5"] < 1.0:
                missing = sorted(
                    set(case.expected_sources) - set(result.retrieved_sources)
                )
                reasons.append(f"missing expected source(s): {', '.join(missing)}")
        elif not result.refused and not result.retrieved_sources:
            reasons.append("no sources retrieved")
        if result.metrics["answer_contains"] < 1.0:
            lowered = result.answer.lower()
            missing_frags = [
                f for f in case.expected_answer_contains if f.lower() not in lowered
            ]
            reasons.append(
                f"answer missing expected fragment(s): {', '.join(missing_frags)}"
            )
    result.failure_reasons = reasons
    result.passed = not reasons
    return result


def run_dataset(
    adapter: Adapter,
    cases: list[EvalCase],
    dataset_name: str = "dataset",
    trace_store: TraceStore | None = None,
) -> RunReport:
    """Run every case through the adapter and build a RunReport."""
    report = RunReport(dataset_name=dataset_name, adapter_name=adapter.name)

    try:
        for case in cases:
            start = time.perf_counter()
            response = adapter.answer_case(case)
            latency_ms = (time.perf_counter() - start) * 1000
            cost = estimate_cost_usd(
                adapter.model, response.input_tokens, response.output_tokens
            )
            result = score_case(
                case,
                CaseResult(
                    case_id=case.id,
                    answer=response.answer,
                    retrieved_sources=response.retrieved_sources,
                    refused=response.refused,
                    latency_ms=latency_ms,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    cost_usd=cost,
                ),
            )
            report.case_results.append(result)
            if trace_store is not None:
                trace_store.log(
                    question=case.question,
                    answer=response.answer,
                    sources=response.retrieved_sources,
                    adapter=adapter.name,
                    model=adapter.model,
                    refused=response.refused,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    latency_ms=latency_ms,
                    cost_usd=cost,
                    run_id=report.run_id,
                    case_id=case.id,
                )
    finally:
        if hasattr(adapter, "close"):
            adapter.close()

    answerable = [
        (case, result)
        for case, result in zip(cases, report.case_results)
        if not case.should_refuse
    ]
    with_expected_sources = [
        (case, result) for case, result in answerable if case.expected_sources
    ]
    latencies = [r.latency_ms for r in report.case_results]
    costs = [r.cost_usd for r in report.case_results]

    aggregate: dict[str, float] = {
        "cases": float(len(cases)),
        "pass_rate": (
            mean(1.0 if r.passed else 0.0 for r in report.case_results)
            if report.case_results
            else 0.0
        ),
        "recall_at_5": (
            mean(r.metrics["recall_at_5"] for _, r in with_expected_sources)
            if with_expected_sources
            else 1.0
        ),
        "mrr": (
            metrics.mean_reciprocal_rank(
                [
                    (r.retrieved_sources, c.expected_sources)
                    for c, r in with_expected_sources
                ]
            )
            if with_expected_sources
            else 0.0
        ),
        "citation_accuracy": (
            mean(r.metrics["citation_accuracy"] for _, r in answerable)
            if answerable
            else 1.0
        ),
        "answer_contains": (
            mean(r.metrics["answer_contains"] for _, r in answerable)
            if answerable
            else 1.0
        ),
        "refusal_accuracy": metrics.refusal_accuracy(
            [(c.should_refuse, r.refused) for c, r in zip(cases, report.case_results)]
        ),
        "mean_cost_usd": metrics.mean_cost(costs),
        "total_cost_usd": sum(costs),
    }
    aggregate.update(metrics.latency_percentiles(latencies))
    report.aggregate_metrics = aggregate
    return report
