"""EvalGate command-line interface.

Examples:
    evalgate run --dataset examples/legal_golden.json --adapter demo \
        --out report.html --baseline baseline.json
    evalgate gate --report run.json --baseline baseline.json
    evalgate traces --limit 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .adapters import (
    AILawyersDiaryAdapter,
    DemoRAGAdapter,
    GeminiAdapter,
    GroqAdapter,
    HTTPAdapter,
)
from .dataset import DatasetError, load_dataset
from .gate import GateThresholds, compare_reports, load_report, save_report
from .report import render_html
from .runner import run_dataset
from .tracing import TraceStore


def _build_adapter(args: argparse.Namespace):
    if args.adapter == "demo":
        return DemoRAGAdapter()
    if args.adapter == "ai-lawyers-diary":
        return AILawyersDiaryAdapter(endpoint=args.endpoint or None)
    if args.adapter == "http":
        if not args.endpoint:
            raise SystemExit("--adapter http requires --endpoint URL")
        return HTTPAdapter(args.endpoint)
    if args.adapter == "gemini":
        return GeminiAdapter()
    if args.adapter == "groq":
        return GroqAdapter()
    raise SystemExit(f"Unknown adapter: {args.adapter}")


def _print_metrics(report) -> None:
    agg = report.aggregate_metrics
    print(f"Dataset: {report.dataset_name}  Adapter: {report.adapter_name}")
    print(
        f"Cases: {agg['cases']:.0f}  Pass rate: {agg['pass_rate']:.1%}  "
        f"Recall@5: {agg['recall_at_5']:.3f}  MRR: {agg['mrr']:.3f}"
    )
    print(
        f"Citation accuracy: {agg['citation_accuracy']:.3f}  "
        f"Refusal accuracy: {agg['refusal_accuracy']:.3f}"
    )
    print(
        f"Latency P50: {agg['latency_p50_ms']:.1f}ms  "
        f"P95: {agg['latency_p95_ms']:.1f}ms  "
        f"Mean cost: ${agg['mean_cost_usd']:.6f}"
    )


def cmd_run(args: argparse.Namespace) -> int:
    try:
        dataset_name, cases = load_dataset(args.dataset)
    except DatasetError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    adapter = _build_adapter(args)
    trace_store = None if args.no_trace else TraceStore(args.trace_db)
    try:
        report = run_dataset(adapter, cases, dataset_name, trace_store)
    finally:
        if trace_store is not None:
            trace_store.close()

    _print_metrics(report)

    json_path = Path(args.json_out) if args.json_out else Path(args.out).with_suffix(".json")
    save_report(report, json_path)
    print(f"Run JSON: {json_path}")

    verdict = None
    exit_code = 0
    if args.baseline:
        baseline_path = Path(args.baseline)
        if baseline_path.exists() and not args.save_baseline:
            verdict = compare_reports(report, load_report(baseline_path))
            print(verdict.summary())
            exit_code = 0 if verdict.passed else 1
        else:
            save_report(report, baseline_path)
            print(f"Baseline saved: {baseline_path}")

    Path(args.out).write_text(render_html(report, verdict), encoding="utf-8")
    print(f"HTML report: {args.out}")
    return exit_code


def cmd_gate(args: argparse.Namespace) -> int:
    thresholds = GateThresholds(
        max_mrr_drop=args.max_mrr_drop,
        max_recall_drop=args.max_recall_drop,
        max_p95_latency_rise_pct=args.max_p95_rise_pct,
        max_mean_cost_rise_pct=args.max_cost_rise_pct,
    )
    try:
        verdict = compare_reports(
            load_report(args.report), load_report(args.baseline), thresholds
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(verdict.summary())
    return 0 if verdict.passed else 1


def cmd_traces(args: argparse.Namespace) -> int:
    with TraceStore(args.trace_db) as store:
        summary = store.summary()
        print(
            f"Traces: {summary['requests']}  Refusals: {summary['refusals']}  "
            f"Avg latency: {summary['avg_latency_ms']:.1f}ms  "
            f"Total cost: ${summary['total_cost_usd']:.6f}"
        )
        for trace in store.recent(args.limit):
            print(
                f"[{trace['id']}] {trace['adapter']}/{trace['model']} "
                f"{trace['latency_ms']:.1f}ms ${trace['cost_usd']:.6f} "
                f"refused={trace['refused']} Q: {trace['question'][:80]}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalgate",
        description="LLM evaluation & observability harness: golden datasets, "
        "regression gates, and request tracing.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run a golden dataset through an adapter")
    run.add_argument("--dataset", required=True, help="Path to .json/.jsonl dataset")
    run.add_argument(
        "--adapter",
        default="demo",
        choices=["demo", "ai-lawyers-diary", "http", "gemini", "groq"],
        help="Adapter to evaluate (default: demo)",
    )
    run.add_argument("--endpoint", help="Endpoint URL for --adapter http")
    run.add_argument("--out", default="report.html", help="HTML report path")
    run.add_argument("--json-out", help="Run JSON path (default: --out with .json)")
    run.add_argument(
        "--baseline",
        help="Baseline JSON: gate against it if it exists, otherwise save it",
    )
    run.add_argument(
        "--save-baseline",
        action="store_true",
        help="Overwrite --baseline with this run instead of gating",
    )
    run.add_argument("--trace-db", default="evalgate_traces.db")
    run.add_argument("--no-trace", action="store_true", help="Do not log traces")
    run.set_defaults(func=cmd_run)

    gate = sub.add_parser("gate", help="Compare a run report against a baseline")
    gate.add_argument("--report", required=True)
    gate.add_argument("--baseline", required=True)
    gate.add_argument("--max-mrr-drop", type=float, default=0.02)
    gate.add_argument("--max-recall-drop", type=float, default=0.02)
    gate.add_argument("--max-p95-rise-pct", type=float, default=25.0)
    gate.add_argument("--max-cost-rise-pct", type=float, default=25.0)
    gate.set_defaults(func=cmd_gate)

    traces = sub.add_parser("traces", help="Show recent request traces")
    traces.add_argument("--limit", type=int, default=20)
    traces.add_argument("--trace-db", default="evalgate_traces.db")
    traces.set_defaults(func=cmd_traces)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
