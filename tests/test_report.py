import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from evalgate import (
    DemoRAGAdapter,
    FakeJudge,
    GateThresholds,
    Span,
    ToolCall,
    Trace,
    calibrate_judge,
    check_budgets,
    check_position_bias,
    check_verbosity_bias,
    compare_reports,
    load_dataset,
    load_judge_calibration_set,
    load_traces_jsonl,
    load_trajectory_expectations,
    render_agent_html,
    render_html,
    render_markdown,
    run_dataset,
    run_online_eval,
)
from evalgate.cli import main as cli_main
from evalgate.schemas import CaseResult, RunReport

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
DEMO_DATASET = EXAMPLES_DIR / "legal_golden.json"
SYNTHETIC_TRACES = EXAMPLES_DIR / "agent_traces_synthetic.jsonl"
SYNTHETIC_EXPECTATIONS = EXAMPLES_DIR / "agent_expectations_synthetic.json"
SYNTHETIC_CALIBRATION = EXAMPLES_DIR / "judge_calibration_synthetic.json"


class TestRAGReports(unittest.TestCase):
    def test_rag_html_with_baseline_and_budget_only_verdicts(self):
        name, cases = load_dataset(DEMO_DATASET)
        report = run_dataset(DemoRAGAdapter(), cases, name)

        baseline_verdict = compare_reports(report, report)
        html_base = render_html(report, baseline_verdict)
        self.assertIn("EvalGate report", html_base)
        self.assertIn("PASSED", html_base)
        self.assertIn("Baseline", html_base)

        budget_verdict = check_budgets(
            report, GateThresholds(max_p95_latency_ms=0.0001)
        )
        html_budget = render_html(report, budget_verdict)
        self.assertIn("Budget", html_budget)
        self.assertIn("FAILED", html_budget)

    def test_rag_markdown_and_pipe_escaping(self):
        report = RunReport(
            dataset_name="demo|pipe",
            adapter_name="demo",
            aggregate_metrics={
                "cases": 1.0,
                "pass_rate": 0.0,
                "recall_at_5": 0.0,
                "mrr": 0.0,
                "citation_accuracy": 0.0,
                "answer_contains": 0.0,
                "refusal_accuracy": 1.0,
                "latency_p50_ms": 10.0,
                "latency_p95_ms": 10.0,
                "mean_cost_usd": 0.0,
                "total_cost_usd": 0.0,
            },
            case_results=[
                CaseResult(
                    case_id="c1",
                    answer="a|b",
                    retrieved_sources=["doc|1"],
                    passed=False,
                    failure_reasons=["bad|reason"],
                )
            ],
        )
        verdict = check_budgets(report, GateThresholds(max_p95_latency_ms=5.0))
        md = render_markdown(report, verdict)
        self.assertIn("# EvalGate report", md)
        self.assertIn("## Aggregate metrics", md)
        self.assertIn("## Regression & budget gate", md)
        self.assertIn("## Cases", md)
        self.assertIn("## Failures (1)", md)
        self.assertIn("bad\\|reason", md)
        self.assertIn("doc\\|1", md)


class TestAgentReports(unittest.TestCase):
    def _build_full_artifacts(self):
        traces = load_traces_jsonl(SYNTHETIC_TRACES)
        expectations = load_trajectory_expectations(SYNTHETIC_EXPECTATIONS)
        rubric, items, human_labels, pairs = load_judge_calibration_set(
            SYNTHETIC_CALIBRATION
        )
        label_map = {hl.item_id: hl.label for hl in human_labels}
        label_map.update(
            {
                "syn-trace-001": "pass",
                "syn-trace-002": "pass",
                "syn-trace-003": "fail",
                "syn-trace-004": "pass",
            }
        )
        judge = FakeJudge(
            label_map=label_map,
            scorer=lambda it, r: "pass" if "Grounded" in it.response else "fail",
        )
        cal = calibrate_judge(judge, items, human_labels, rubric, min_kappa=0.6)
        pos = check_position_bias(judge, pairs, rubric, max_flip_rate=0.1)
        verb = check_verbosity_bias(items, cal.verdicts, max_abs_correlation=0.5)
        report = run_online_eval(
            traces,
            expectations=expectations,
            judge=judge,
            rubric=rubric,
            dataset_name="synthetic-agent-demo",
        )
        verdict = compare_reports(
            report,
            report,
            GateThresholds(max_p95_latency_ms=1000.0, max_total_cost_usd=0.01),
        )
        return report, verdict, traces, cal, pos, verb

    def test_agent_html_full_sections_and_dispatch(self):
        report, verdict, traces, cal, pos, verb = self._build_full_artifacts()
        html = render_agent_html(
            report,
            verdict,
            traces=traces,
            calibration=cal,
            position_bias=pos,
            verbosity_bias=verb,
        )
        for section in (
            "EvalGate agent report",
            "Online sampling summary",
            "Regression &amp; budget gate",
            "Calibration vs human labels",
            "Position bias",
            "Verbosity bias",
            "Trace trajectory scores",
            "Trace span &amp; tool-call timeline",
            "Judge verdicts",
            "Failures (1)",
            "search_docs",
            "syn-trace-001",
            "syn-trace-003",
        ):
            self.assertIn(section, html)

        # render_html dispatches to agent renderer
        dispatched = render_html(report, verdict)
        self.assertIn("EvalGate agent report", dispatched)

    def test_agent_html_escapes_untrusted_content(self):
        xss = "<script>alert(1)</script>"
        trace = Trace(
            trace_id="xss-1",
            input=xss,
            output=xss,
            spans=[
                Span(
                    span_id="s1",
                    name=f"span-{xss}",
                    tool_calls=[ToolCall(name=f"tool-{xss}")],
                )
            ],
        )
        report = run_online_eval([trace], dataset_name=xss)
        html = render_agent_html(report, traces=[trace])
        self.assertNotIn("<script>alert(1)</script>", html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)

    def test_agent_markdown_full_sections(self):
        report, verdict, _traces, cal, pos, verb = self._build_full_artifacts()
        md = render_markdown(
            report,
            verdict,
            calibration=cal,
            position_bias=pos,
            verbosity_bias=verb,
        )
        for section in (
            "# EvalGate agent report",
            "## Aggregate metrics",
            "## Online sampling summary",
            "## Regression & budget gate",
            "## Judge calibration & bias checks",
            "### Calibration vs human labels",
            "### Position bias (A/B swap check)",
            "### Verbosity bias (length vs score)",
            "## Trace trajectory scores",
            "## Judge verdicts",
            "## Failures (1)",
            "syn-trace-003",
        ):
            self.assertIn(section, md)


class TestCLIReportFlags(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(argv)
        return code, buf.getvalue()

    def test_cli_run_and_eval_traces_write_html_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rag_html = tmp_path / "rag.html"
            rag_md = tmp_path / "rag.md"
            rag_json = tmp_path / "rag.json"
            code_rag, _ = self._run_cli(
                [
                    "run",
                    "--dataset",
                    str(DEMO_DATASET),
                    "--adapter",
                    "demo",
                    "--out",
                    str(rag_html),
                    "--json-out",
                    str(rag_json),
                    "--md-out",
                    str(rag_md),
                    "--no-trace",
                ]
            )
            self.assertEqual(code_rag, 0)
            self.assertIn("EvalGate report", rag_html.read_text(encoding="utf-8"))
            self.assertIn("# EvalGate report", rag_md.read_text(encoding="utf-8"))

            agent_html = tmp_path / "agent.html"
            agent_md = tmp_path / "agent.md"
            agent_json = tmp_path / "agent.json"
            code_agent, _ = self._run_cli(
                [
                    "eval-traces",
                    "--traces",
                    str(SYNTHETIC_TRACES),
                    "--expectations",
                    str(SYNTHETIC_EXPECTATIONS),
                    "--json-out",
                    str(agent_json),
                    "--out",
                    str(agent_html),
                    "--md-out",
                    str(agent_md),
                ]
            )
            self.assertEqual(code_agent, 0)
            self.assertIn(
                "Trace span &amp; tool-call timeline",
                agent_html.read_text(encoding="utf-8"),
            )
            self.assertIn(
                "# EvalGate agent report",
                agent_md.read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
