"""Self-contained HTML report rendering (inline CSS, no external assets)."""

from __future__ import annotations

import html
import time

from .gate import GateVerdict
from .schemas import RunReport

_NAVY = "#14243A"
_GOLD = "#C5A46D"
_IVORY = "#F8F6F1"

_CSS = f"""
body {{ font-family: -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
  background: {_IVORY}; color: #1c2733; margin: 0; padding: 2rem; }}
h1 {{ color: {_NAVY}; border-bottom: 3px solid {_GOLD}; padding-bottom: .4rem; }}
h2 {{ color: {_NAVY}; margin-top: 2rem; }}
.meta {{ color: #5a6a7a; font-size: .9rem; }}
table {{ border-collapse: collapse; width: 100%; background: #fff;
  box-shadow: 0 1px 4px rgba(20,36,58,.12); }}
th {{ background: {_NAVY}; color: #fff; text-align: left; padding: .55rem .8rem; }}
td {{ padding: .5rem .8rem; border-bottom: 1px solid #e5e0d5; vertical-align: top; }}
.pass {{ color: #1e7d32; font-weight: 600; }}
.fail {{ color: #b3261e; font-weight: 600; }}
.verdict-pass {{ background: #e6f4ea; border-left: 4px solid #1e7d32; padding: .8rem 1rem; }}
.verdict-fail {{ background: #fce8e6; border-left: 4px solid #b3261e; padding: .8rem 1rem; }}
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


def _esc(value: object) -> str:
    return html.escape(str(value))


def render_html(report: RunReport, verdict: GateVerdict | None = None) -> str:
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
        )
        if verdict.diffs:
            rows = "".join(
                f"<tr><td><code>{_esc(metric)}</code></td>"
                f"<td>{d['baseline']:.4f}</td><td>{d['current']:.4f}</td>"
                f"<td>{d['delta']:+.4f}</td></tr>"
                for metric, d in verdict.diffs.items()
            )
            verdict_html += (
                "<table><tr><th>Metric</th><th>Baseline</th><th>Current</th>"
                f"<th>Delta</th></tr>{rows}</table>"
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
