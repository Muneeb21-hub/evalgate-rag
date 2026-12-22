"""Self-contained HTML and Markdown report rendering (no external assets)."""

from __future__ import annotations

import html
import time
from typing import Any

from .gate import GateVerdict
from .judge import CalibrationReport, PositionBiasReport, VerbosityBiasReport
from .sampling import AgentEvalReport
from .schemas import RunReport
from .trace_model import Span, Trace

_NAVY = "#14243A"
_GOLD = "#C5A46D"
_IVORY = "#F8F6F1"

_CSS = f"""
body {{ font-family: -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
  background: {_IVORY}; color: #1c2733; margin: 0; padding: 2rem; }}
h1 {{ color: {_NAVY}; border-bottom: 3px solid {_GOLD}; padding-bottom: .4rem; }}
h2 {{ color: {_NAVY}; margin-top: 2rem; }}
h3 {{ color: {_NAVY}; margin-top: 1.4rem; margin-bottom: .4rem; }}
.meta {{ color: #5a6a7a; font-size: .9rem; }}
table {{ border-collapse: collapse; width: 100%; background: #fff;
  box-shadow: 0 1px 4px rgba(20,36,58,.12); margin-bottom: 1rem; }}
th {{ background: {_NAVY}; color: #fff; text-align: left; padding: .55rem .8rem; }}
td {{ padding: .5rem .8rem; border-bottom: 1px solid #e5e0d5; vertical-align: top; }}
.pass {{ color: #1e7d32; font-weight: 600; }}
.fail {{ color: #b3261e; font-weight: 600; }}
.badge {{ display: inline-block; padding: .1rem .4rem; border-radius: 3px;
  font-size: .78rem; background: #efe9dc; color: {_NAVY}; font-weight: 600; }}
.verdict-pass {{ background: #e6f4ea; border-left: 4px solid #1e7d32; padding: .8rem 1rem; margin-bottom: .8rem; }}
.verdict-fail {{ background: #fce8e6; border-left: 4px solid #b3261e; padding: .8rem 1rem; margin-bottom: .8rem; }}
code {{ background: #efe9dc; padding: .1rem .3rem; border-radius: 3px; }}
.small {{ font-size: .85rem; color: #5a6a7a; }}
"""

_METRIC_LABELS = [
    ("cases", "Cases", "{:.0f}"),
    ("pass_rate", "Pass rate", "{:.1%}"),
    ("recall_at_5", "Recall@5", "{:.3f}"),
    ("mrr", "MRR", "{:.3f}"),
    ("citation_accuracy", "Citation accuracy", "{:.3f}"),
    ("answer_contains", "Answer contains", "{:.3f}"),
    ("refusal_accuracy", "Refusal accuracy", "{:.3f}"),
    ("latency_p50_ms", "Latency P50 (ms)", "{:.1f}"),
    ("latency_p95_ms", "Latency P95 (ms)", "{:.1f}"),
    ("mean_cost_usd", "Mean cost / query (USD)", "${:.6f}"),
    ("total_cost_usd", "Total cost (USD)", "${:.6f}"),
]

_AGENT_METRIC_LABELS = [
    ("traces_seen", "Traces seen", "{:.0f}"),
    ("traces_sampled", "Traces sampled", "{:.0f}"),
    ("sample_rate_effective", "Effective sample rate", "{:.1%}"),
    ("traces", "Traces evaluated", "{:.0f}"),
    ("pass_rate", "Pass rate", "{:.1%}"),
    ("task_completed", "Task completed", "{:.1%}"),
    ("tool_precision", "Tool precision", "{:.3f}"),
    ("tool_recall", "Tool recall", "{:.3f}"),
    ("tool_f1", "Tool F1", "{:.3f}"),
    ("sequence_match", "Sequence match (LCS)", "{:.3f}"),
    ("in_order_match", "In-order match", "{:.3f}"),
    ("argument_accuracy", "Argument accuracy", "{:.3f}"),
    ("tool_success_rate", "Tool call success rate", "{:.3f}"),
    ("tool_recovery_rate", "Tool error recovery rate", "{:.3f}"),
    ("redundant_call_rate", "Redundant call rate", "{:.3f}"),
    ("step_efficiency", "Step efficiency", "{:.3f}"),
    ("output_contains", "Output contains", "{:.3f}"),
    ("forbidden_tool_violations", "Forbidden tool violations", "{:.2f}"),
    ("judge_mean_score", "Judge mean score", "{:.3f}"),
    ("judge_pass_rate", "Judge pass rate", "{:.1%}"),
    ("judge_cohens_kappa", "Judge Cohen's kappa", "{:.3f}"),
    ("latency_p50_ms", "Latency P50 (ms)", "{:.1f}"),
    ("latency_p95_ms", "Latency P95 (ms)", "{:.1f}"),
    ("latency_mean_ms", "Latency mean (ms)", "{:.1f}"),
    ("mean_cost_usd", "Mean cost / trace (USD)", "${:.6f}"),
    ("total_cost_usd", "Total cost (USD)", "${:.6f}"),
    ("judge_total_cost_usd", "Judge total cost (USD)", "${:.6f}"),
]


def _esc(value: object) -> str:
    return html.escape(str(value))


def _md_cell(value: object) -> str:
    return str(value).replace("\r\n", " ").replace("\n", " ").replace("|", "\\|")


def _format_verdict_diffs_html(verdict: GateVerdict) -> str:
    if not verdict.diffs:
        return ""
    has_baseline = any("baseline" in d for d in verdict.diffs.values())
    has_budget = any("budget" in d for d in verdict.diffs.values())
    headers = ["Metric"]
    if has_baseline:
        headers.extend(["Baseline", "Current", "Delta"])
    else:
        headers.append("Current")
    if has_budget:
        headers.append("Budget")
    if not has_baseline and has_budget:
        headers.append("Delta")

    rows: list[str] = []
    for metric, d in verdict.diffs.items():
        cells = [f"<td><code>{_esc(metric)}</code></td>"]
        if has_baseline:
            if "baseline" in d:
                cells.append(f"<td>{d['baseline']:.4f}</td>")
                cells.append(f"<td>{d['current']:.4f}</td>")
                cells.append(f"<td>{d['delta']:+.4f}</td>")
            else:
                cells.append("<td>—</td>")
                cells.append(f"<td>{d['current']:.4f}</td>")
                cells.append(f"<td>{d['delta']:+.4f}</td>")
        else:
            cells.append(f"<td>{d['current']:.4f}</td>")
        if has_budget:
            cells.append(
                f"<td>{d['budget']:.4f}</td>" if "budget" in d else "<td>—</td>"
            )
        if not has_baseline and has_budget:
            cells.append(f"<td>{d['delta']:+.4f}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")

    header_html = "".join(f"<th>{h}</th>" for h in headers)
    return f"<table><tr>{header_html}</tr>{''.join(rows)}</table>"


def _format_verdict_diffs_md(verdict: GateVerdict) -> list[str]:
    if not verdict.diffs:
        return []
    has_baseline = any("baseline" in d for d in verdict.diffs.values())
    has_budget = any("budget" in d for d in verdict.diffs.values())
    headers = ["Metric"]
    if has_baseline:
        headers.extend(["Baseline", "Current", "Delta"])
    else:
        headers.append("Current")
    if has_budget:
        headers.append("Budget")
    if not has_baseline and has_budget:
        headers.append("Delta")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for metric, d in verdict.diffs.items():
        row = [f"`{_md_cell(metric)}`"]
        if has_baseline:
            row.append(f"{d['baseline']:.4f}" if "baseline" in d else "—")
            row.append(f"{d['current']:.4f}")
            row.append(f"{d['delta']:+.4f}")
        else:
            row.append(f"{d['current']:.4f}")
        if has_budget:
            row.append(f"{d['budget']:.4f}" if "budget" in d else "—")
        if not has_baseline and has_budget:
            row.append(f"{d['delta']:+.4f}")
        lines.append("| " + " | ".join(row) + " |")
    return lines


def _ordered_spans_with_depth(trace: Trace) -> list[tuple[Span, int]]:
    children: dict[str | None, list[Span]] = {}
    for span in trace.spans:
        children.setdefault(span.parent_span_id, []).append(span)
    ordered: list[tuple[Span, int]] = []
    visited: set[str] = set()

    def walk(parent_id: str | None, depth: int) -> None:
        for span in children.get(parent_id, []):
            if span.span_id in visited:
                continue
            visited.add(span.span_id)
            ordered.append((span, depth))
            walk(span.span_id, depth + 1)

    walk(None, 0)
    for span in trace.spans:
        if span.span_id not in visited:
            ordered.append((span, 0))
    return ordered


def _render_calibration_html(
    calibration: CalibrationReport | dict[str, Any] | None,
    position_bias: PositionBiasReport | None,
    verbosity_bias: VerbosityBiasReport | None,
) -> str:
    if calibration is None and position_bias is None and verbosity_bias is None:
        return ""
    parts = ["<h2>Judge calibration &amp; bias checks</h2>"]
    if calibration is not None:
        cal = (
            calibration.to_dict()
            if isinstance(calibration, CalibrationReport)
            else calibration
        )
        cal_status = (
            '<span class="pass">CALIBRATED</span>'
            if cal.get("calibrated")
            else '<span class="fail">BELOW THRESHOLD</span>'
        )
        parts.append(
            "<h3>Calibration vs human labels</h3>"
            "<table><tr><th>Judge</th><th>Rubric</th><th>Items</th>"
            "<th>Agreement</th><th>Cohen's &kappa;</th><th>Weighted &kappa;</th>"
            "<th>Band</th><th>Status</th></tr>"
            f"<tr><td>{_esc(cal.get('judge_name', 'unknown'))}</td>"
            f"<td>{_esc(cal.get('rubric_name', 'unknown'))}</td>"
            f"<td>{int(cal.get('items_evaluated', 0))}</td>"
            f"<td>{float(cal.get('agreement_rate', 0.0)):.1%}</td>"
            f"<td>{float(cal.get('cohens_kappa', 0.0)):.3f}</td>"
            f"<td>{float(cal.get('weighted_kappa', 0.0)):.3f}</td>"
            f"<td><code>{_esc(cal.get('kappa_band', ''))}</code></td>"
            f"<td>{cal_status}</td></tr></table>"
        )
        cm = cal.get("confusion_matrix") or {}
        if isinstance(cm, dict) and cm:
            labels = list(cm.keys())
            header = "<th>human \\ judge</th>" + "".join(
                f"<th>{_esc(lbl)}</th>" for lbl in labels
            )
            cm_rows = "".join(
                f"<tr><td><strong>{_esc(h)}</strong></td>"
                + "".join(f"<td>{int(cm[h].get(j, 0))}</td>" for j in labels)
                + "</tr>"
                for h in labels
            )
            parts.append(
                f"<table><tr>{header}</tr>{cm_rows}</table>"
            )

    if position_bias is not None:
        status = (
            '<span class="pass">PASS</span>'
            if position_bias.passed
            else '<span class="fail">FAIL</span>'
        )
        parts.append(
            "<h3>Position bias (A/B swap check)</h3>"
            "<table><tr><th>Judge</th><th>Pairs</th><th>Flip rate</th>"
            "<th>Consistency</th><th>1st pos rate</th><th>2nd pos rate</th>"
            "<th>Tie rate</th><th>Status</th></tr>"
            f"<tr><td>{_esc(position_bias.judge_name)}</td>"
            f"<td>{position_bias.pairs_evaluated}</td>"
            f"<td>{position_bias.flip_rate:.1%}</td>"
            f"<td>{position_bias.consistency_rate:.1%}</td>"
            f"<td>{position_bias.first_position_rate:.1%}</td>"
            f"<td>{position_bias.second_position_rate:.1%}</td>"
            f"<td>{position_bias.tie_rate:.1%}</td>"
            f"<td>{status}</td></tr></table>"
        )

    if verbosity_bias is not None:
        status = (
            '<span class="pass">PASS</span>'
            if verbosity_bias.passed
            else '<span class="fail">FAIL</span>'
        )
        lengths_summary = ", ".join(
            f"{_esc(lbl)}: {val:.1f} chars"
            for lbl, val in verbosity_bias.mean_length_by_label.items()
        )
        parts.append(
            "<h3>Verbosity bias (length vs score)</h3>"
            "<table><tr><th>Judge</th><th>Items</th><th>Pearson r</th>"
            "<th>Max |r|</th><th>Mean length by label</th><th>Status</th></tr>"
            f"<tr><td>{_esc(verbosity_bias.judge_name)}</td>"
            f"<td>{verbosity_bias.items_evaluated}</td>"
            f"<td>{verbosity_bias.length_score_correlation:+.3f}</td>"
            f"<td>{verbosity_bias.max_abs_correlation:.3f}</td>"
            f"<td class=small>{lengths_summary or '—'}</td>"
            f"<td>{status}</td></tr></table>"
        )

    return "".join(parts)


def render_agent_html(
    report: AgentEvalReport,
    verdict: GateVerdict | None = None,
    *,
    traces: list[Trace] | None = None,
    calibration: CalibrationReport | None = None,
    position_bias: PositionBiasReport | None = None,
    verbosity_bias: VerbosityBiasReport | None = None,
) -> str:
    """Render a self-contained HTML report for an AgentEvalReport."""
    agg = report.aggregate_metrics
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(report.timestamp))

    metric_rows = "".join(
        f"<tr><td>{label}</td><td>{fmt.format(agg[key])}</td></tr>"
        for key, label, fmt in _AGENT_METRIC_LABELS
        if key in agg
    )

    sampling_html = ""
    if report.sampling:
        reasons = report.sampling.get("reason_counts") or {}
        reason_str = ", ".join(
            f"<code>{_esc(k)}</code>: {int(v)}" for k, v in sorted(reasons.items())
        )
        sampling_html = (
            "<h2>Online sampling summary</h2>"
            "<table><tr><th>Seen</th><th>Sampled</th><th>Effective rate</th>"
            "<th>Reasons</th></tr>"
            f"<tr><td>{int(report.sampling.get('total_seen', 0))}</td>"
            f"<td>{int(report.sampling.get('sampled_count', 0))}</td>"
            f"<td>{float(report.sampling.get('effective_rate', 0.0)):.1%}</td>"
            f"<td>{reason_str or '<span class=small>none</span>'}</td></tr></table>"
        )

    verdict_html = ""
    if verdict is not None:
        css_class = "verdict-pass" if verdict.passed else "verdict-fail"
        reasons_li = "".join(f"<li>{_esc(r)}</li>" for r in verdict.reasons)
        verdict_html = (
            f'<h2>Regression &amp; budget gate</h2><div class="{css_class}">'
            f"<strong>{'PASSED' if verdict.passed else 'FAILED'}</strong>"
            + (
                f"<ul>{reasons_li}</ul>"
                if reasons_li
                else " — no regression or budget breach."
            )
            + "</div>"
            + _format_verdict_diffs_html(verdict)
        )

    calibration_html = _render_calibration_html(
        calibration if calibration is not None else report.calibration,
        position_bias,
        verbosity_bias,
    )

    traj_rows = []
    for score in report.trajectory_scores:
        status = (
            '<span class="pass">PASS</span>'
            if score.passed
            else '<span class="fail">FAIL</span>'
        )
        m = score.metrics
        notes = "<br>".join(_esc(r) for r in score.failure_reasons)
        def _opt(key: str, fmt: str) -> str:
            return fmt.format(m[key]) if key in m else "—"

        traj_rows.append(
            f"<tr><td><code>{_esc(score.trace_id)}</code></td><td>{status}</td>"
            f"<td>{_opt('tool_f1', '{:.3f}')}</td>"
            f"<td>{_opt('sequence_match', '{:.3f}')}</td>"
            f"<td>{_opt('argument_accuracy', '{:.3f}')}</td>"
            f"<td>{_opt('tool_recovery_rate', '{:.3f}')}</td>"
            f"<td>{_opt('latency_ms', '{:.1f}')}</td>"
            f"<td>{_opt('cost_usd', '${:.6f}')}</td>"
            f"<td class=small>{notes}</td></tr>"
        )

    timeline_html = ""
    if traces:
        trace_blocks = []
        for trace in traces:
            span_rows = []
            for span, depth in _ordered_spans_with_depth(trace):
                indent = "&nbsp;" * (depth * 4)
                st_cls = "fail" if span.is_error else "pass"
                tc_desc = ", ".join(
                    f"<code>{_esc(tc.name)}</code> ({_esc(tc.status)}, {tc.latency_ms:.1f}ms)"
                    for tc in span.tool_calls
                )
                span_rows.append(
                    f"<tr><td>{indent}<code>{_esc(span.name)}</code></td>"
                    f"<td><span class='badge'>{_esc(span.kind)}</span></td>"
                    f"<td><span class='{st_cls}'>{_esc(span.status.upper())}</span></td>"
                    f"<td>{span.duration_ms:.1f}</td>"
                    f"<td>{span.input_tokens + span.output_tokens}</td>"
                    f"<td>${span.cost_usd:.6f}</td>"
                    f"<td class=small>{tc_desc or '—'}</td></tr>"
                )
            trace_blocks.append(
                f"<h3>Trace <code>{_esc(trace.trace_id)}</code> "
                f"<span class='small'>(status={_esc(trace.status)}, "
                f"latency={trace.total_latency_ms:.1f}ms, "
                f"tokens={trace.total_tokens}, "
                f"cost=${trace.total_cost_usd:.6f})</span></h3>"
                f"<p class=small><strong>Input:</strong> {_esc(trace.input[:240])}<br>"
                f"<strong>Output:</strong> {_esc(trace.output[:240])}</p>"
                "<table><tr><th>Span</th><th>Kind</th><th>Status</th>"
                "<th>Duration (ms)</th><th>Tokens</th><th>Cost (USD)</th>"
                f"<th>Tool calls</th></tr>{''.join(span_rows)}</table>"
            )
        timeline_html = (
            "<h2>Trace span &amp; tool-call timeline</h2>" + "".join(trace_blocks)
        )

    judge_html = ""
    if report.judge_verdicts:
        j_rows = "".join(
            f"<tr><td><code>{_esc(v.item_id)}</code></td>"
            f"<td><code>{_esc(v.label)}</code></td>"
            f"<td>{v.score:.3f}</td>"
            f"<td>{_esc(v.judge_name)}</td>"
            f"<td class=small>{_esc(v.reasoning)}</td></tr>"
            for v in report.judge_verdicts
        )
        judge_html = (
            "<h2>Judge verdicts</h2>"
            "<table><tr><th>Item</th><th>Label</th><th>Score</th>"
            f"<th>Judge</th><th>Reasoning</th></tr>{j_rows}</table>"
        )

    failures = [s for s in report.trajectory_scores if not s.passed]
    failure_html = ""
    if failures:
        items = "".join(
            f"<li><code>{_esc(s.trace_id)}</code>: "
            f"{_esc('; '.join(s.failure_reasons))}</li>"
            for s in failures
        )
        failure_html = f"<h2>Failures ({len(failures)})</h2><ul>{items}</ul>"

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>EvalGate agent report — {_esc(report.dataset_name)}</title>
<style>{_CSS}</style></head><body>
<h1>EvalGate agent report</h1>
<p class="meta">Dataset: <strong>{_esc(report.dataset_name)}</strong> ·
Type: <strong>agent</strong> ·
Run: <code>{_esc(report.run_id)}</code> · {when}</p>
<h2>Aggregate metrics</h2>
<table><tr><th>Metric</th><th>Value</th></tr>{metric_rows}</table>
{sampling_html}
{verdict_html}
{calibration_html}
<h2>Trace trajectory scores</h2>
<table><tr><th>Trace</th><th>Status</th><th>Tool F1</th><th>Seq Match</th>
<th>Arg Acc</th><th>Recovery</th><th>Latency (ms)</th><th>Cost (USD)</th>
<th>Notes</th></tr>{''.join(traj_rows)}</table>
{timeline_html}
{judge_html}
{failure_html}
<p class="small">Generated by EvalGate. Cost figures reflect recorded trace values or example prices.</p>
</body></html>
"""


def render_html(
    report: RunReport | AgentEvalReport,
    verdict: GateVerdict | None = None,
) -> str:
    """Render a self-contained HTML report for a RunReport or AgentEvalReport."""
    if isinstance(report, AgentEvalReport):
        return render_agent_html(report, verdict)

    agg = report.aggregate_metrics
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(report.timestamp))

    metric_rows = "".join(
        f"<tr><td>{label}</td><td>{fmt.format(agg.get(key, 0.0))}</td></tr>"
        for key, label, fmt in _METRIC_LABELS
    )

    verdict_html = ""
    if verdict is not None:
        css_class = "verdict-pass" if verdict.passed else "verdict-fail"
        reasons = "".join(f"<li>{_esc(r)}</li>" for r in verdict.reasons)
        verdict_html = (
            f'<h2>Regression gate vs baseline</h2><div class="{css_class}">'
            f"<strong>{'PASSED' if verdict.passed else 'FAILED'}</strong>"
            + (f"<ul>{reasons}</ul>" if reasons else " — no regression beyond tolerance.")
            + "</div>"
            + _format_verdict_diffs_html(verdict)
        )

    case_rows = []
    for result in report.case_results:
        status = (
            '<span class="pass">PASS</span>'
            if result.passed
            else '<span class="fail">FAIL</span>'
        )
        reasons = "<br>".join(_esc(r) for r in result.failure_reasons)
        sources = ", ".join(f"<code>{_esc(s)}</code>" for s in result.retrieved_sources)
        case_rows.append(
            f"<tr><td><code>{_esc(result.case_id)}</code></td><td>{status}</td>"
            f"<td>{result.metrics.get('recall_at_5', 0):.2f}</td>"
            f"<td>{result.metrics.get('reciprocal_rank', 0):.2f}</td>"
            f"<td>{'yes' if result.refused else 'no'}</td>"
            f"<td>{result.latency_ms:.1f}</td>"
            f"<td>{sources or '<span class=small>none</span>'}</td>"
            f"<td class=small>{reasons}</td></tr>"
        )

    failures = [r for r in report.case_results if not r.passed]
    failure_html = ""
    if failures:
        items = "".join(
            f"<li><code>{_esc(r.case_id)}</code>: "
            f"{_esc('; '.join(r.failure_reasons))}<br>"
            f"<span class=small>Answer: {_esc(r.answer[:300])}</span></li>"
            for r in failures
        )
        failure_html = f"<h2>Failures ({len(failures)})</h2><ul>{items}</ul>"

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>EvalGate report — {_esc(report.dataset_name)}</title>
<style>{_CSS}</style></head><body>
<h1>EvalGate report</h1>
<p class="meta">Dataset: <strong>{_esc(report.dataset_name)}</strong> ·
Adapter: <strong>{_esc(report.adapter_name)}</strong> ·
Run: <code>{_esc(report.run_id)}</code> · {when}</p>
<h2>Aggregate metrics</h2>
<table><tr><th>Metric</th><th>Value</th></tr>{metric_rows}</table>
{verdict_html}
<h2>Cases</h2>
<table><tr><th>Case</th><th>Status</th><th>Recall@5</th><th>RR</th>
<th>Refused</th><th>Latency (ms)</th><th>Retrieved sources</th><th>Notes</th></tr>
{''.join(case_rows)}</table>
{failure_html}
<p class="small">Generated by EvalGate. Cost figures use example prices —
update the price table in <code>evalgate/tracing.py</code> for your provider.</p>
</body></html>
"""


def _render_calibration_md(
    calibration: CalibrationReport | dict[str, Any] | None,
    position_bias: PositionBiasReport | None,
    verbosity_bias: VerbosityBiasReport | None,
) -> list[str]:
    if calibration is None and position_bias is None and verbosity_bias is None:
        return []
    lines = ["## Judge calibration & bias checks", ""]
    if calibration is not None:
        cal = (
            calibration.to_dict()
            if isinstance(calibration, CalibrationReport)
            else calibration
        )
        status = "CALIBRATED" if cal.get("calibrated") else "BELOW THRESHOLD"
        lines.extend(
            [
                "### Calibration vs human labels",
                "",
                "| Judge | Rubric | Items | Agreement | Cohen's kappa | Weighted kappa | Band | Status |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
                f"| {_md_cell(cal.get('judge_name', 'unknown'))} "
                f"| {_md_cell(cal.get('rubric_name', 'unknown'))} "
                f"| {int(cal.get('items_evaluated', 0))} "
                f"| {float(cal.get('agreement_rate', 0.0)):.1%} "
                f"| {float(cal.get('cohens_kappa', 0.0)):.3f} "
                f"| {float(cal.get('weighted_kappa', 0.0)):.3f} "
                f"| `{_md_cell(cal.get('kappa_band', ''))}` "
                f"| {status} |",
                "",
            ]
        )
        cm = cal.get("confusion_matrix") or {}
        if isinstance(cm, dict) and cm:
            labels = list(cm.keys())
            lines.append("| human \\ judge | " + " | ".join(_md_cell(lbl) for lbl in labels) + " |")
            lines.append("| --- | " + " | ".join("---" for _ in labels) + " |")
            for h in labels:
                vals = " | ".join(str(int(cm[h].get(j, 0))) for j in labels)
                lines.append(f"| **{_md_cell(h)}** | {vals} |")
            lines.append("")

    if position_bias is not None:
        lines.extend(
            [
                "### Position bias (A/B swap check)",
                "",
                "| Judge | Pairs | Flip rate | Consistency | 1st pos rate | 2nd pos rate | Tie rate | Status |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
                f"| {_md_cell(position_bias.judge_name)} "
                f"| {position_bias.pairs_evaluated} "
                f"| {position_bias.flip_rate:.1%} "
                f"| {position_bias.consistency_rate:.1%} "
                f"| {position_bias.first_position_rate:.1%} "
                f"| {position_bias.second_position_rate:.1%} "
                f"| {position_bias.tie_rate:.1%} "
                f"| {'PASS' if position_bias.passed else 'FAIL'} |",
                "",
            ]
        )

    if verbosity_bias is not None:
        len_str = ", ".join(
            f"{_md_cell(lbl)}: {val:.1f} chars"
            for lbl, val in verbosity_bias.mean_length_by_label.items()
        )
        lines.extend(
            [
                "### Verbosity bias (length vs score)",
                "",
                "| Judge | Items | Pearson r | Max \\|r\\| | Mean length by label | Status |",
                "| --- | --- | --- | --- | --- | --- |",
                f"| {_md_cell(verbosity_bias.judge_name)} "
                f"| {verbosity_bias.items_evaluated} "
                f"| {verbosity_bias.length_score_correlation:+.3f} "
                f"| {verbosity_bias.max_abs_correlation:.3f} "
                f"| {len_str or '—'} "
                f"| {'PASS' if verbosity_bias.passed else 'FAIL'} |",
                "",
            ]
        )
    return lines


def render_markdown(
    report: RunReport | AgentEvalReport,
    verdict: GateVerdict | None = None,
    *,
    calibration: CalibrationReport | None = None,
    position_bias: PositionBiasReport | None = None,
    verbosity_bias: VerbosityBiasReport | None = None,
) -> str:
    """Render a GitHub-Flavored Markdown report for a RunReport or AgentEvalReport."""
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(report.timestamp))
    agg = report.aggregate_metrics
    is_agent = isinstance(report, AgentEvalReport)

    lines: list[str] = []
    if is_agent:
        lines.extend(
            [
                "# EvalGate agent report",
                "",
                f"- **Dataset:** {_md_cell(report.dataset_name)}",
                "- **Type:** agent",
                f"- **Run ID:** `{_md_cell(report.run_id)}`",
                f"- **Timestamp:** {when}",
                "",
                "## Aggregate metrics",
                "",
                "| Metric | Value |",
                "| --- | --- |",
            ]
        )
        for key, label, fmt in _AGENT_METRIC_LABELS:
            if key in agg:
                lines.append(f"| {label} | {fmt.format(agg[key])} |")
        lines.append("")

        if report.sampling:
            reasons = report.sampling.get("reason_counts") or {}
            reason_str = ", ".join(
                f"{_md_cell(k)}={int(v)}" for k, v in sorted(reasons.items())
            )
            lines.extend(
                [
                    "## Online sampling summary",
                    "",
                    "| Seen | Sampled | Effective rate | Reasons |",
                    "| --- | --- | --- | --- |",
                    f"| {int(report.sampling.get('total_seen', 0))} "
                    f"| {int(report.sampling.get('sampled_count', 0))} "
                    f"| {float(report.sampling.get('effective_rate', 0.0)):.1%} "
                    f"| {reason_str or 'none'} |",
                    "",
                ]
            )
    else:
        lines.extend(
            [
                "# EvalGate report",
                "",
                f"- **Dataset:** {_md_cell(report.dataset_name)}",
                f"- **Adapter:** {_md_cell(report.adapter_name)}",
                f"- **Run ID:** `{_md_cell(report.run_id)}`",
                f"- **Timestamp:** {when}",
                "",
                "## Aggregate metrics",
                "",
                "| Metric | Value |",
                "| --- | --- |",
            ]
        )
        for key, label, fmt in _METRIC_LABELS:
            lines.append(f"| {label} | {fmt.format(agg.get(key, 0.0))} |")
        lines.append("")

    if verdict is not None:
        lines.extend(
            [
                "## Regression & budget gate",
                "",
                f"**Verdict:** {'PASSED' if verdict.passed else 'FAILED'}",
                "",
            ]
        )
        if verdict.reasons:
            for reason in verdict.reasons:
                lines.append(f"- {_md_cell(reason)}")
            lines.append("")
        diff_lines = _format_verdict_diffs_md(verdict)
        if diff_lines:
            lines.extend(diff_lines)
            lines.append("")

    cal_source = (
        calibration
        if calibration is not None
        else (report.calibration if is_agent else None)
    )
    lines.extend(_render_calibration_md(cal_source, position_bias, verbosity_bias))

    if is_agent:
        lines.extend(
            [
                "## Trace trajectory scores",
                "",
                "| Trace | Status | Tool F1 | Seq Match | Arg Acc | Recovery | Latency (ms) | Cost (USD) | Notes |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for score in report.trajectory_scores:
            m = score.metrics

            def _opt(key: str, fmt: str) -> str:
                return fmt.format(m[key]) if key in m else "—"

            notes = _md_cell("; ".join(score.failure_reasons))
            lines.append(
                f"| `{_md_cell(score.trace_id)}` "
                f"| {'PASS' if score.passed else 'FAIL'} "
                f"| {_opt('tool_f1', '{:.3f}')} "
                f"| {_opt('sequence_match', '{:.3f}')} "
                f"| {_opt('argument_accuracy', '{:.3f}')} "
                f"| {_opt('tool_recovery_rate', '{:.3f}')} "
                f"| {_opt('latency_ms', '{:.1f}')} "
                f"| {_opt('cost_usd', '${:.6f}')} "
                f"| {notes} |"
            )
        lines.append("")

        if report.judge_verdicts:
            lines.extend(
                [
                    "## Judge verdicts",
                    "",
                    "| Item | Label | Score | Judge | Reasoning |",
                    "| --- | --- | --- | --- | --- |",
                ]
            )
            for v in report.judge_verdicts:
                lines.append(
                    f"| `{_md_cell(v.item_id)}` "
                    f"| `{_md_cell(v.label)}` "
                    f"| {v.score:.3f} "
                    f"| {_md_cell(v.judge_name)} "
                    f"| {_md_cell(v.reasoning)} |"
                )
            lines.append("")

        failures = [s for s in report.trajectory_scores if not s.passed]
        if failures:
            lines.extend([f"## Failures ({len(failures)})", ""])
            for score in failures:
                lines.append(
                    f"- `{_md_cell(score.trace_id)}`: "
                    f"{_md_cell('; '.join(score.failure_reasons))}"
                )
            lines.append("")
    else:
        lines.extend(
            [
                "## Cases",
                "",
                "| Case | Status | Recall@5 | RR | Refused | Latency (ms) | Retrieved sources | Notes |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for result in report.case_results:
            sources = ", ".join(f"`{_md_cell(s)}`" for s in result.retrieved_sources)
            notes = _md_cell("; ".join(result.failure_reasons))
            lines.append(
                f"| `{_md_cell(result.case_id)}` "
                f"| {'PASS' if result.passed else 'FAIL'} "
                f"| {result.metrics.get('recall_at_5', 0):.2f} "
                f"| {result.metrics.get('reciprocal_rank', 0):.2f} "
                f"| {'yes' if result.refused else 'no'} "
                f"| {result.latency_ms:.1f} "
                f"| {sources or 'none'} "
                f"| {notes} |"
            )
        lines.append("")

        failures_rag = [r for r in report.case_results if not r.passed]
        if failures_rag:
            lines.extend([f"## Failures ({len(failures_rag)})", ""])
            for r in failures_rag:
                lines.append(
                    f"- `{_md_cell(r.case_id)}`: "
                    f"{_md_cell('; '.join(r.failure_reasons))}"
                )
            lines.append("")

    return "\n".join(lines)
