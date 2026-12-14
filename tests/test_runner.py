import tempfile
import unittest
from pathlib import Path

from evalgate.adapters import DemoRAGAdapter
from evalgate.dataset import load_dataset
from evalgate.report import render_html
from evalgate.runner import extract_citations, run_dataset
from evalgate.schemas import EvalCase
from evalgate.tracing import TraceStore, estimate_cost_usd

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "legal_golden.json"


class TestDemoAdapter(unittest.TestCase):
    def test_answers_with_citation(self):
        response = DemoRAGAdapter().answer(
            "When can bail be granted in a non-bailable offence under section 497?"
        )
        self.assertFalse(response.refused)
        self.assertEqual(response.retrieved_sources[0], "crpc-497-bail")
        self.assertIn("[crpc-497-bail]", response.answer)

    def test_refuses_out_of_corpus(self):
        response = DemoRAGAdapter().answer(
            "What will the stock market do tomorrow?"
        )
        self.assertTrue(response.refused)
        self.assertEqual(response.retrieved_sources, [])


class TestRunner(unittest.TestCase):
    def test_demo_dataset_mostly_passes(self):
        name, cases = load_dataset(EXAMPLE)
        report = run_dataset(DemoRAGAdapter(), cases, name)
        agg = report.aggregate_metrics
        self.assertEqual(agg["cases"], 12)
        self.assertGreaterEqual(agg["pass_rate"], 0.9)
        self.assertEqual(agg["refusal_accuracy"], 1.0)
        self.assertGreaterEqual(agg["mrr"], 0.9)
        self.assertGreaterEqual(agg["recall_at_5"], 0.9)

    def test_failure_reasons_recorded(self):
        case = EvalCase(
            id="impossible",
            question="When can bail be granted under section 497?",
            expected_sources=["no-such-doc"],
        )
        report = run_dataset(DemoRAGAdapter(), [case], "t")
        result = report.case_results[0]
        self.assertFalse(result.passed)
        self.assertTrue(result.failure_reasons)

    def test_extract_citations(self):
        self.assertEqual(
            extract_citations("See [doc-a] and [doc-b], again [doc-a]."),
            ["doc-a", "doc-b"],
        )

    def test_traces_logged(self):
        name, cases = load_dataset(EXAMPLE)
        with tempfile.TemporaryDirectory() as tmp:
            with TraceStore(Path(tmp) / "traces.db") as store:
                run_dataset(DemoRAGAdapter(), cases[:3], name, store)
                summary = store.summary()
                recent = store.recent(2)
        self.assertEqual(summary["requests"], 3)
        self.assertEqual(len(recent), 2)
        self.assertIn("question", recent[0])


class TestTracingAndReport(unittest.TestCase):
    def test_estimate_cost(self):
        self.assertEqual(estimate_cost_usd("demo-keyword-rag", 1000, 1000), 0.0)
        self.assertGreater(estimate_cost_usd("gemini-2.5-flash", 1_000_000, 0), 0)
        self.assertEqual(estimate_cost_usd("unknown-model", 1000, 1000), 0.0)

    def test_html_report_renders(self):
        name, cases = load_dataset(EXAMPLE)
        report = run_dataset(DemoRAGAdapter(), cases, name)
        html = render_html(report)
        self.assertIn("EvalGate report", html)
        self.assertIn("legal-golden-demo", html)
        self.assertIn("bail-497", html)


if __name__ == "__main__":
    unittest.main()
