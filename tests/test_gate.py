import tempfile
import unittest
from pathlib import Path

from evalgate.gate import GateThresholds, compare_reports, load_report, save_report
from evalgate.schemas import RunReport


def make_report(**overrides) -> RunReport:
    aggregate = {
        "cases": 12.0,
        "pass_rate": 1.0,
        "recall_at_5": 1.0,
        "mrr": 0.9,
        "citation_accuracy": 1.0,
        "refusal_accuracy": 1.0,
        "latency_p50_ms": 10.0,
        "latency_p95_ms": 20.0,
        "mean_cost_usd": 0.001,
    }
    aggregate.update(overrides)
    return RunReport(dataset_name="demo", aggregate_metrics=aggregate)


class TestGate(unittest.TestCase):
    def test_identical_reports_pass(self):
        verdict = compare_reports(make_report(), make_report())
        self.assertTrue(verdict.passed)
        self.assertEqual(verdict.reasons, [])

    def test_mrr_drop_fails(self):
        verdict = compare_reports(make_report(mrr=0.80), make_report())
        self.assertFalse(verdict.passed)
        self.assertTrue(any("MRR" in r for r in verdict.reasons))

    def test_small_mrr_drop_within_tolerance_passes(self):
        verdict = compare_reports(make_report(mrr=0.89), make_report())
        self.assertTrue(verdict.passed)

    def test_recall_drop_fails(self):
        verdict = compare_reports(make_report(recall_at_5=0.9), make_report())
        self.assertFalse(verdict.passed)

    def test_refusal_accuracy_drop_fails(self):
        verdict = compare_reports(
            make_report(refusal_accuracy=0.92), make_report()
        )
        self.assertFalse(verdict.passed)

    def test_latency_rise_fails(self):
        verdict = compare_reports(
            make_report(latency_p95_ms=200.0),
            make_report(latency_p95_ms=100.0),
        )
        self.assertFalse(verdict.passed)
        self.assertTrue(any("latency" in r.lower() for r in verdict.reasons))

    def test_cost_rise_fails(self):
        verdict = compare_reports(
            make_report(mean_cost_usd=0.002), make_report()
        )
        self.assertFalse(verdict.passed)

    def test_custom_thresholds(self):
        verdict = compare_reports(
            make_report(mrr=0.80),
            make_report(),
            GateThresholds(max_mrr_drop=0.20),
        )
        self.assertTrue(verdict.passed)

    def test_save_and_load_round_trip(self):
        report = make_report()
        with tempfile.TemporaryDirectory() as tmp:
            path = save_report(report, Path(tmp) / "baseline.json")
            loaded = load_report(path)
        self.assertEqual(loaded.run_id, report.run_id)
        self.assertEqual(loaded.aggregate_metrics["mrr"], 0.9)


if __name__ == "__main__":
    unittest.main()
