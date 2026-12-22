"""EvalGate command-line interface.

Examples:
    evalgate run --dataset examples/legal_golden.json --adapter demo \
        --out report.html --baseline baseline.json
    evalgate gate --report run.json --baseline baseline.json
    evalgate traces --limit 20
"""

from __future__ import annotations

import argparse
import json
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
from .gate import (
    GateThresholds,
    GateVerdict,
    check_budgets,
    compare_reports,
    load_report,
    save_report,
)
from .report import render_agent_html, render_html, render_markdown
from .runner import run_dataset
from .sampling import (
    AgentEvalReport,
    SamplingPolicy,
    load_agent_report,
    run_online_eval,
    save_agent_report,
)
from .schemas import RunReport
from .trace_model import TraceError, load_traces_jsonl
from .tracing import TraceStore
from .trajectory import load_trajectory_expectations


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
    if args.md_out:
        Path(args.md_out).write_text(render_markdown(report, verdict), encoding="utf-8")
        print(f"Markdown report: {args.md_out}")
    return exit_code


def _load_any_report(path: str | Path) -> RunReport | AgentEvalReport:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Report file not found: {file_path}")
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and data.get("report_type") == "agent":
        return AgentEvalReport.from_dict(data)
    return RunReport.from_dict(data)


def _has_budget_flags(args: argparse.Namespace) -> bool:
    return any(
        getattr(args, attr, None) is not None
        for attr in (
            "max_p95_latency_ms",
            "max_mean_latency_ms",
            "max_mean_cost_usd",
            "max_total_cost_usd",
        )
    )


def _print_agent_metrics(report: AgentEvalReport) -> None:
    agg = report.aggregate_metrics
    print(f"Dataset: {report.dataset_name}  Report: agent")
    print(
        f"Seen: {agg.get('traces_seen', 0):.0f}  "
        f"Sampled: {agg.get('traces_sampled', 0):.0f}  "
        f"Pass rate: {agg.get('pass_rate', 0):.1%}  "
        f"Task completed: {agg.get('task_completed', 0):.1%}"
    )
    if "tool_f1" in agg:
        print(
            f"Tool P/R/F1: {agg.get('tool_precision', 0):.3f}/"
            f"{agg.get('tool_recall', 0):.3f}/{agg.get('tool_f1', 0):.3f}  "
            f"Recovery: {agg.get('tool_recovery_rate', 0):.3f}"
        )
    print(
        f"Latency P50: {agg.get('latency_p50_ms', 0):.1f}ms  "
        f"P95: {agg.get('latency_p95_ms', 0):.1f}ms  "
        f"Total cost: ${agg.get('total_cost_usd', 0):.6f}"
    )


def cmd_gate(args: argparse.Namespace) -> int:
    thresholds = GateThresholds(
        max_mrr_drop=args.max_mrr_drop,
        max_recall_drop=args.max_recall_drop,
        max_p95_latency_rise_pct=args.max_p95_rise_pct,
        max_mean_cost_rise_pct=args.max_cost_rise_pct,
        max_p95_latency_ms=args.max_p95_latency_ms,
        max_mean_latency_ms=args.max_mean_latency_ms,
        max_mean_cost_usd=args.max_mean_cost_usd,
        max_total_cost_usd=args.max_total_cost_usd,
        max_tool_f1_drop=args.max_tool_f1_drop,
        max_task_completed_drop=args.max_task_completed_drop,
        max_pass_rate_drop=args.max_pass_rate_drop,
    )
    if not args.baseline and not _has_budget_flags(args):
        print(
            "Error: gate requires --baseline or at least one budget flag",
            file=sys.stderr,
        )
        return 2
    try:
        current = _load_any_report(args.report)
        if args.baseline:
            verdict = compare_reports(
                current, _load_any_report(args.baseline), thresholds
            )
        else:
            verdict = check_budgets(current, thresholds)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(verdict.summary())
    return 0 if verdict.passed else 1


def cmd_eval_traces(args: argparse.Namespace) -> int:
    try:
        traces = load_traces_jsonl(args.traces)
        expectations = (
            load_trajectory_expectations(args.expectations)
            if args.expectations
            else None
        )
        policy = SamplingPolicy(
            sample_rate=args.sample_rate,
            max_samples=args.max_samples,
            always_sample_errors=not args.no_always_sample_errors,
            high_latency_ms=args.high_latency_ms,
            high_cost_usd=args.high_cost_usd,
            seed=args.seed,
            deterministic_hash=args.deterministic_hash,
        )
        dataset_name = Path(args.traces).stem
        report = run_online_eval(
            traces,
            policy=policy,
            expectations=expectations,
            dataset_name=dataset_name,
        )
    except (TraceError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    _print_agent_metrics(report)
    json_path = Path(args.json_out)
    save_agent_report(report, json_path)
    print(f"Agent report JSON: {json_path}")

    thresholds = GateThresholds(
        max_p95_latency_ms=args.max_p95_latency_ms,
        max_mean_latency_ms=args.max_mean_latency_ms,
        max_mean_cost_usd=args.max_mean_cost_usd,
        max_total_cost_usd=args.max_total_cost_usd,
    )
    verdict: GateVerdict | None = None
    exit_code = 0
    if args.baseline:
        baseline_path = Path(args.baseline)
        if baseline_path.exists() and not args.save_baseline:
            try:
                verdict = compare_reports(
                    report, load_agent_report(baseline_path), thresholds
                )
            except (FileNotFoundError, ValueError) as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 2
            print(verdict.summary())
            exit_code = 0 if verdict.passed else 1
        else:
            save_agent_report(report, baseline_path)
            print(f"Baseline saved: {baseline_path}")
            if _has_budget_flags(args):
                verdict = check_budgets(report, thresholds)
                print(verdict.summary())
                exit_code = 0 if verdict.passed else 1
    elif _has_budget_flags(args):
        verdict = check_budgets(report, thresholds)
        print(verdict.summary())
        exit_code = 0 if verdict.passed else 1

    if args.out:
        sampled_ids = {s.trace_id for s in report.trajectory_scores}
        sampled_traces = [t for t in traces if t.trace_id in sampled_ids]
        Path(args.out).write_text(
            render_agent_html(report, verdict, traces=sampled_traces),
            encoding="utf-8",
        )
        print(f"HTML report: {args.out}")
    if args.md_out:
        Path(args.md_out).write_text(
            render_markdown(report, verdict),
            encoding="utf-8",
        )
        print(f"Markdown report: {args.md_out}")

    return exit_code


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
    run.add_argument("--md-out", default=None, help="Optional Markdown report path")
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

    gate = sub.add_parser(
        "gate", help="Compare a run report against a baseline and/or budgets"
    )
    gate.add_argument("--report", required=True)
    gate.add_argument("--baseline", default=None)
    gate.add_argument("--max-mrr-drop", type=float, default=0.02)
    gate.add_argument("--max-recall-drop", type=float, default=0.02)
    gate.add_argument("--max-p95-rise-pct", type=float, default=25.0)
    gate.add_argument("--max-cost-rise-pct", type=float, default=25.0)
    gate.add_argument("--max-p95-latency-ms", type=float, default=None)
    gate.add_argument("--max-mean-latency-ms", type=float, default=None)
    gate.add_argument("--max-mean-cost-usd", type=float, default=None)
    gate.add_argument("--max-total-cost-usd", type=float, default=None)
    gate.add_argument("--max-tool-f1-drop", type=float, default=0.02)
    gate.add_argument("--max-task-completed-drop", type=float, default=0.02)
    gate.add_argument("--max-pass-rate-drop", type=float, default=None)
    gate.set_defaults(func=cmd_gate)

    eval_traces = sub.add_parser(
        "eval-traces",
        help="Sample and evaluate agent traces from a JSONL file",
    )
    eval_traces.add_argument("--traces", required=True, help="Path to traces .jsonl")
    eval_traces.add_argument(
        "--expectations", default=None, help="Optional expectations .json"
    )
    eval_traces.add_argument("--sample-rate", type=float, default=1.0)
    eval_traces.add_argument("--max-samples", type=int, default=None)
    eval_traces.add_argument(
        "--no-always-sample-errors",
        action="store_true",
        help="Do not force-sample traces containing errors",
    )
    eval_traces.add_argument("--high-latency-ms", type=float, default=None)
    eval_traces.add_argument("--high-cost-usd", type=float, default=None)
    eval_traces.add_argument("--seed", type=int, default=42)
    eval_traces.add_argument("--deterministic-hash", action="store_true")
    eval_traces.add_argument("--json-out", default="agent_run.json")
    eval_traces.add_argument("--out", default=None, help="Optional HTML report path")
    eval_traces.add_argument(
        "--md-out", default=None, help="Optional Markdown report path"
    )
    eval_traces.add_argument("--baseline", default=None)
    eval_traces.add_argument("--save-baseline", action="store_true")
    eval_traces.add_argument("--max-p95-latency-ms", type=float, default=None)
    eval_traces.add_argument("--max-mean-latency-ms", type=float, default=None)
    eval_traces.add_argument("--max-mean-cost-usd", type=float, default=None)
    eval_traces.add_argument("--max-total-cost-usd", type=float, default=None)
    eval_traces.set_defaults(func=cmd_eval_traces)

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
