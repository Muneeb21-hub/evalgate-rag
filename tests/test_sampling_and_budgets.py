import contextlib
import io
import random
import tempfile
import unittest
from pathlib import Path

from evalgate import (
    AgentEvalReport,
    FakeJudge,
    GateThresholds,
    JudgeRubric,
    OnlineSampler,
    SamplingPolicy,
    Span,
    Trace,
    check_budgets,
    compare_reports,
    load_agent_report,
    load_traces_jsonl,
    load_trajectory_expectations,
    run_online_eval,
    save_agent_report,
)
from evalgate.cli import main as cli_main

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
SYNTHETIC_TRACES = EXAMPLES_DIR / "agent_traces_synthetic.jsonl"
SYNTHETIC_EXPECTATIONS = EXAMPLES_DIR / "agent_expectations_synthetic.json"


def _make_trace(
    trace_id: str,
    *,
    status: str = "ok",
    latency_ms: float = 50.0,
    cost_usd: float = 0.0001,
) -> Trace:
    return Trace(
        trace_id=trace_id,
        input=f"q-{trace_id}",
        output=f"a-{trace_id}",
        status=status,
        spans=[
            Span(
                span_id="s1",
                name="agent.run",
                kind="agent",
                latency_ms=latency_ms,
                cost_usd=cost_usd,
                status=status,
            )
        ],
        timestamp=1700000000.0,
        metadata={"synthetic": True},
        tags=["synthetic"],
    )


def _make_agent_report(**metric_overrides) -> AgentEvalReport:
    agg = {
        "traces": 4.0,
        "pass_rate": 0.9,
        "task_completed": 0.9,
        "tool_f1": 0.9,
        "sequence_match": 0.9,
        "argument_accuracy": 0.9,
        "redundant_call_rate": 0.05,
        "judge_mean_score": 0.85,
        "latency_p50_ms": 100.0,
        "latency_p95_ms": 200.0,
        "latency_mean_ms": 120.0,
        "mean_cost_usd": 0.001,
        "total_cost_usd": 0.004,
    }
    agg.update(metric_overrides)
    return AgentEvalReport(dataset_name="synthetic-agent", aggregate_metrics=agg)


class TestSamplingPolicyAndOnlineSampler(unittest.TestCase):
    def test_policy_validation_and_round_trip(self):
        policy = SamplingPolicy(
            sample_rate=0.25,
            max_samples=10,
            always_sample_errors=True,
            high_latency_ms=500.0,
            high_cost_usd=0.05,
            seed=7,
            deterministic_hash=True,
        )
        self.assertEqual(SamplingPolicy.from_dict(policy.to_dict()), policy)

        with self.assertRaises(ValueError):
            SamplingPolicy(sample_rate=-0.1)
        with self.assertRaises(ValueError):
            SamplingPolicy(sample_rate=1.5)
        with self.assertRaises(ValueError):
            SamplingPolicy(sample_rate=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SamplingPolicy(max_samples=-1)
        with self.assertRaises(ValueError):
            SamplingPolicy(max_samples=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SamplingPolicy(high_latency_ms=-10.0)
        with self.assertRaises(ValueError):
            SamplingPolicy(high_cost_usd=-0.01)
        with self.assertRaises(ValueError):
            SamplingPolicy(seed=False)  # type: ignore[arg-type]

    def test_priority_triggers_and_ordering(self):
        traces = [
            _make_trace("t-err-slow-costly", status="error", latency_ms=900.0, cost_usd=1.0),
            _make_trace("t-slow-costly", latency_ms=600.0, cost_usd=1.0),
            _make_trace("t-costly", latency_ms=50.0, cost_usd=0.5),
            _make_trace("t-normal", latency_ms=50.0, cost_usd=0.0001),
        ]
        policy = SamplingPolicy(
            sample_rate=0.0,
            always_sample_errors=True,
            high_latency_ms=500.0,
            high_cost_usd=0.1,
        )
        result = OnlineSampler(policy).sample(traces)
        reasons = {s.trace.trace_id: s.reason for s in result.sampled}
        self.assertEqual(
            reasons,
            {
                "t-err-slow-costly": "error",
                "t-slow-costly": "high_latency",
                "t-costly": "high_cost",
            },
        )
        self.assertEqual(result.total_seen, 4)
        self.assertAlmostEqual(result.effective_rate, 0.75, places=9)
        self.assertEqual(
            result.reason_counts, {"error": 1, "high_latency": 1, "high_cost": 1}
        )

        # always_sample_errors=False lets errors follow normal sample_rate=0.0
        res_no_err = OnlineSampler(
            SamplingPolicy(sample_rate=0.0, always_sample_errors=False)
        ).sample(traces)
        self.assertEqual(res_no_err.sampled, [])
        self.assertEqual(res_no_err.total_seen, 4)

    def test_seed_reproducibility_and_hash_order_invariance(self):
        traces = [_make_trace(f"id-{i:03d}") for i in range(60)]
        policy_rng = SamplingPolicy(sample_rate=0.3, seed=7, deterministic_hash=False)
        r1 = OnlineSampler(policy_rng).sample(traces)
        r2 = OnlineSampler(policy_rng).sample(traces)
        self.assertEqual(
            [t.trace_id for t in r1.traces], [t.trace_id for t in r2.traces]
        )

        policy_hash = SamplingPolicy(sample_rate=0.3, seed=7, deterministic_hash=True)
        shuffled = list(traces)
        random.Random(99).shuffle(shuffled)
        h1 = OnlineSampler(policy_hash).sample(traces)
        h2 = OnlineSampler(policy_hash).sample(shuffled)
        self.assertEqual(
            {t.trace_id for t in h1.traces}, {t.trace_id for t in h2.traces}
        )
        self.assertGreater(len(h1.traces), 0)
        self.assertLess(len(h1.traces), len(traces))

    def test_max_samples_caps_and_preserves_priority(self):
        traces = [
            _make_trace("n1"),
            _make_trace("e1", status="error"),
            _make_trace("n2"),
            _make_trace("e2", status="error"),
            _make_trace("n3"),
        ]
        # Cap=3 keeps both errors + 1 normal
        res = OnlineSampler(SamplingPolicy(sample_rate=1.0, max_samples=3, seed=42)).sample(traces)
        ids = {t.trace_id for t in res.traces}
        self.assertEqual(len(ids), 3)
        self.assertTrue({"e1", "e2"}.issubset(ids))

        # Priority overflow capped at max_samples=1
        res_overflow = OnlineSampler(
            SamplingPolicy(sample_rate=1.0, max_samples=1, seed=42)
        ).sample(traces)
        self.assertEqual(len(res_overflow.traces), 1)
        self.assertEqual(res_overflow.sampled[0].reason, "error")

        # max_samples=0 yields empty sample with accurate total_seen
        res_zero = OnlineSampler(SamplingPolicy(sample_rate=1.0, max_samples=0)).sample(
            traces
        )
        self.assertEqual(res_zero.traces, [])
        self.assertEqual(res_zero.total_seen, 5)
        self.assertEqual(res_zero.effective_rate, 0.0)


class TestOnlineEvalAndBudgets(unittest.TestCase):
    def test_run_online_eval_with_and_without_judge_and_round_trip(self):
        traces = load_traces_jsonl(SYNTHETIC_TRACES)
        expectations = load_trajectory_expectations(SYNTHETIC_EXPECTATIONS)

        report = run_online_eval(
            traces,
            expectations=expectations,
            dataset_name="synthetic-demo",
        )
        self.assertEqual(report.aggregate_metrics["traces_seen"], 4.0)
        self.assertEqual(report.aggregate_metrics["traces_sampled"], 4.0)
        self.assertEqual(report.aggregate_metrics["sample_rate_effective"], 1.0)
        self.assertEqual(report.judge_verdicts, [])

        with self.assertRaises(ValueError):
            run_online_eval(traces, judge=FakeJudge(), rubric=None)

        rubric = JudgeRubric(name="g", description="groundedness")
        judge = FakeJudge(
            label_map={
                "syn-trace-001": "pass",
                "syn-trace-002": "pass",
                "syn-trace-003": "fail",
                "syn-trace-004": "pass",
            }
        )
        judged = run_online_eval(
            traces,
            expectations=expectations,
            judge=judge,
            rubric=rubric,
            dataset_name="synthetic-judged",
        )
        self.assertEqual(len(judged.judge_verdicts), 4)
        self.assertAlmostEqual(
            judged.aggregate_metrics["judge_mean_score"], 0.75, places=9
        )
        self.assertAlmostEqual(
            judged.aggregate_metrics["judge_pass_rate"], 0.75, places=9
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = save_agent_report(judged, Path(tmp) / "agent_report.json")
            reloaded = load_agent_report(path)
        self.assertEqual(reloaded.run_id, judged.run_id)
        self.assertEqual(reloaded.aggregate_metrics, judged.aggregate_metrics)
        self.assertEqual(len(reloaded.judge_verdicts), 4)

    def test_check_budgets(self):
        rep = _make_agent_report(judge_cohens_kappa=0.8)
        ok = check_budgets(
            rep,
            GateThresholds(
                max_p95_latency_ms=250.0,
                max_mean_latency_ms=150.0,
                max_mean_cost_usd=0.002,
                max_total_cost_usd=0.01,
                min_judge_kappa=0.6,
            ),
        )
        self.assertTrue(ok.passed)

        fail = check_budgets(
            _make_agent_report(judge_cohens_kappa=0.4),
            GateThresholds(
                max_p95_latency_ms=150.0,
                max_mean_latency_ms=100.0,
                max_mean_cost_usd=0.0005,
                max_total_cost_usd=0.001,
                min_judge_kappa=0.6,
            ),
        )
        self.assertFalse(fail.passed)
        self.assertEqual(len(fail.reasons), 5)

        missing_kappa = check_budgets(
            _make_agent_report(), GateThresholds(min_judge_kappa=0.6)
        )
        self.assertFalse(missing_kappa.passed)
        self.assertTrue(any("kappa" in r.lower() for r in missing_kappa.reasons))

    def test_compare_reports_agent_regressions_and_combined_budget(self):
        base = _make_agent_report()
        self.assertTrue(compare_reports(base, base).passed)

        regressed = _make_agent_report(
            tool_f1=0.7,
            sequence_match=0.7,
            argument_accuracy=0.7,
            task_completed=0.7,
            redundant_call_rate=0.25,
            judge_mean_score=0.6,
            pass_rate=0.7,
            latency_p95_ms=500.0,
        )
        verdict = compare_reports(
            regressed,
            base,
            GateThresholds(max_pass_rate_drop=0.05, max_p95_latency_ms=300.0),
        )
        self.assertFalse(verdict.passed)
        joined = " | ".join(verdict.reasons)
        for keyword in (
            "Tool F1",
            "Sequence match",
            "Argument accuracy",
            "Task completed",
            "Redundant call rate",
            "Judge mean score",
            "Pass rate",
            "exceeded budget",
        ):
            self.assertIn(keyword, joined)


class TestCLIEvalTracesAndGate(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli_main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_eval_traces_and_gate_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = str(Path(tmp) / "agent_run.json")
            baseline_path = str(Path(tmp) / "agent_baseline.json")

            # Save baseline + pass budgets (synthetic p95=780ms, total_cost=$0.0008)
            code, out, _ = self._run_cli(
                [
                    "eval-traces",
                    "--traces",
                    str(SYNTHETIC_TRACES),
                    "--expectations",
                    str(SYNTHETIC_EXPECTATIONS),
                    "--json-out",
                    report_path,
                    "--baseline",
                    baseline_path,
                    "--save-baseline",
                    "--max-p95-latency-ms",
                    "1000",
                    "--max-total-cost-usd",
                    "0.01",
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("Baseline saved:", out)

            # Fail latency budget on eval-traces
            code_lat, _, _ = self._run_cli(
                [
                    "eval-traces",
                    "--traces",
                    str(SYNTHETIC_TRACES),
                    "--json-out",
                    report_path,
                    "--max-p95-latency-ms",
                    "500",
                ]
            )
            self.assertEqual(code_lat, 1)

            # Fail cost budget on eval-traces
            code_cost, _, _ = self._run_cli(
                [
                    "eval-traces",
                    "--traces",
                    str(SYNTHETIC_TRACES),
                    "--json-out",
                    report_path,
                    "--max-total-cost-usd",
                    "0.0005",
                ]
            )
            self.assertEqual(code_cost, 1)

            # Re-run passing eval-traces to compare against baseline via `gate`
            self._run_cli(
                [
                    "eval-traces",
                    "--traces",
                    str(SYNTHETIC_TRACES),
                    "--expectations",
                    str(SYNTHETIC_EXPECTATIONS),
                    "--json-out",
                    report_path,
                ]
            )
            code_gate_ok, _, _ = self._run_cli(
                [
                    "gate",
                    "--report",
                    report_path,
                    "--baseline",
                    baseline_path,
                    "--max-p95-latency-ms",
                    "1000",
                    "--max-total-cost-usd",
                    "0.01",
                ]
            )
            self.assertEqual(code_gate_ok, 0)

            # Budget-only gate without --baseline
            code_budget_only, _, _ = self._run_cli(
                [
                    "gate",
                    "--report",
                    report_path,
                    "--max-p95-latency-ms",
                    "500",
                ]
            )
            self.assertEqual(code_budget_only, 1)

            # Gate without --baseline or budget flags -> exit 2
            code_err, _, err = self._run_cli(["gate", "--report", report_path])
            self.assertEqual(code_err, 2)
            self.assertIn("requires --baseline", err)


if __name__ == "__main__":
    unittest.main()
