import json
import tempfile
import unittest
from pathlib import Path

from evalgate import (
    ExpectedToolCall,
    Span,
    ToolCall,
    Trace,
    TraceError,
    TrajectoryExpectation,
    TrajectoryScore,
    aggregate_trajectory_scores,
    arguments_match,
    evaluate_traces,
    forbidden_tool_violation_count,
    load_traces_jsonl,
    load_trajectory_expectations,
    redundant_tool_call_rate,
    score_trajectory,
    step_efficiency,
    tool_argument_accuracy,
    tool_call_success_rate,
    tool_error_recovery_rate,
    tool_selection_prf,
    tool_sequence_match,
)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
SYNTHETIC_TRACES = EXAMPLES_DIR / "agent_traces_synthetic.jsonl"
SYNTHETIC_EXPECTATIONS = EXAMPLES_DIR / "agent_expectations_synthetic.json"


def _make_trace(
    trace_id: str,
    calls: list[ToolCall],
    *,
    output: str = "",
    status: str = "ok",
    latency_ms: float = 100.0,
    cost_usd: float = 0.0,
) -> Trace:
    span = Span(
        span_id="s1",
        name="agent.run",
        kind="agent",
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        tool_calls=calls,
    )
    return Trace(
        trace_id=trace_id,
        output=output,
        status=status,
        spans=[span],
        timestamp=1700000000.0,
        metadata={"synthetic": True},
        tags=["synthetic"],
    )


class TestToolSelectionAndSequence(unittest.TestCase):
    def test_tool_selection_prf_hand_computed(self):
        # tp=1 ("a"), actual=3, expected=2 -> P=1/3, R=1/2, F1=2*(1/6)/(5/6)=2/5=0.4
        prf = tool_selection_prf(["a", "a", "b"], ["a", "c"])
        self.assertAlmostEqual(prf["precision"], 1.0 / 3.0, places=9)
        self.assertAlmostEqual(prf["recall"], 0.5, places=9)
        self.assertAlmostEqual(prf["f1"], 0.4, places=9)

        exact = tool_selection_prf(["x", "y"], ["y", "x"])
        self.assertEqual(exact, {"precision": 1.0, "recall": 1.0, "f1": 1.0})

        self.assertEqual(
            tool_selection_prf([], []), {"precision": 1.0, "recall": 1.0, "f1": 1.0}
        )
        self.assertEqual(
            tool_selection_prf([], ["a"]), {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        )
        self.assertEqual(
            tool_selection_prf(["a"], []), {"precision": 0.0, "recall": 1.0, "f1": 0.0}
        )

    def test_tool_sequence_match_hand_computed(self):
        # actual=["a", "b", "c"], expected=["a", "c"] -> LCS=2, Dice=4/5=0.8
        self.assertAlmostEqual(
            tool_sequence_match(["a", "b", "c"], ["a", "c"], mode="lcs"), 0.8, places=9
        )
        self.assertEqual(
            tool_sequence_match(["a", "b", "c"], ["a", "c"], mode="in_order"), 1.0
        )
        self.assertEqual(
            tool_sequence_match(["a", "b", "c"], ["a", "c"], mode="exact"), 0.0
        )

        # actual=["b", "a"], expected=["a", "b"] -> LCS=1, Dice=2/4=0.5, in_order=1/2
        self.assertAlmostEqual(
            tool_sequence_match(["b", "a"], ["a", "b"], mode="lcs"), 0.5, places=9
        )
        self.assertAlmostEqual(
            tool_sequence_match(["b", "a"], ["a", "b"], mode="in_order"), 0.5, places=9
        )
        self.assertEqual(
            tool_sequence_match(["b", "a"], ["a", "b"], mode="exact"), 0.0
        )

        self.assertEqual(tool_sequence_match(["a", "b"], ["a", "b"], mode="exact"), 1.0)
        self.assertEqual(tool_sequence_match([], [], mode="lcs"), 1.0)
        self.assertEqual(tool_sequence_match(["a"], [], mode="lcs"), 0.0)
        self.assertEqual(tool_sequence_match([], ["a"], mode="in_order"), 0.0)
        self.assertEqual(tool_sequence_match(["a"], [], mode="in_order"), 1.0)

        with self.assertRaises(ValueError):
            tool_sequence_match(["a"], ["a"], mode="bogus")


class TestArgumentsAndReliability(unittest.TestCase):
    def test_arguments_match_subset_nested_bool_and_forbidden(self):
        self.assertTrue(
            arguments_match(
                {"q": "bail", "k": 5, "nested": {"court": "SC", "year": 2024}},
                {"q": "bail", "nested": {"court": "SC"}},
                forbidden_args=["secret"],
            )
        )
        # bool must not match int (True != 1, False != 0)
        self.assertFalse(arguments_match({"flag": True}, {"flag": 1}))
        self.assertFalse(arguments_match({"flag": 0}, {"flag": False}))
        # forbidden key present
        self.assertFalse(
            arguments_match({"q": "x", "secret": "nope"}, {"q": "x"}, ["secret"])
        )
        # list mismatch
        self.assertFalse(arguments_match({"ids": [1, 2]}, {"ids": [1, 2, 3]}))
        self.assertTrue(arguments_match({"ids": [1, 2]}, {"ids": [1, 2]}))

    def test_tool_argument_accuracy_hand_computed(self):
        actual = [
            ToolCall(name="search", arguments={"q": "x", "k": 3}),
            ToolCall(name="fetch", arguments={"id": 2}),
        ]
        expected = [
            ExpectedToolCall(name="search", required_args={"q": "x"}),
            ExpectedToolCall(name="fetch", required_args={"id": 1}),
        ]
        # 1 out of 2 matched
        self.assertAlmostEqual(tool_argument_accuracy(actual, expected), 0.5, places=9)
        self.assertEqual(tool_argument_accuracy(actual, []), 1.0)

        # Duplicate tool name retry: second call has right args -> 1.0
        retry_calls = [
            ToolCall(name="lookup", arguments={"id": 9}, status="error"),
            ToolCall(name="lookup", arguments={"id": 1}, status="ok"),
        ]
        self.assertEqual(
            tool_argument_accuracy(
                retry_calls, [ExpectedToolCall(name="lookup", required_args={"id": 1})]
            ),
            1.0,
        )

    def test_success_and_error_recovery_rates(self):
        calls = [
            ToolCall(name="a", status="ok"),
            ToolCall(name="b", status="ok"),
            ToolCall(name="c", status="error"),
        ]
        self.assertAlmostEqual(tool_call_success_rate(calls), 2.0 / 3.0, places=9)
        self.assertEqual(tool_call_success_rate([]), 1.0)

        # [a(err), b(err), a(ok)] -> 1/2 recovered
        self.assertAlmostEqual(
            tool_error_recovery_rate(
                [
                    ToolCall(name="a", status="error"),
                    ToolCall(name="b", status="error"),
                    ToolCall(name="a", status="ok"),
                ]
            ),
            0.5,
            places=9,
        )
        # [a(err), a(ok)] -> 1.0
        self.assertEqual(
            tool_error_recovery_rate(
                [
                    ToolCall(name="a", status="error"),
                    ToolCall(name="a", status="ok"),
                ]
            ),
            1.0,
        )
        # Earlier ok does NOT recover a later error
        self.assertEqual(
            tool_error_recovery_rate(
                [
                    ToolCall(name="a", status="ok"),
                    ToolCall(name="a", status="error"),
                ]
            ),
            0.0,
        )
        self.assertEqual(tool_error_recovery_rate(calls[:2]), 1.0)

    def test_redundant_tool_call_rate_and_efficiency_and_forbidden(self):
        # Key-order insensitive duplicate after success -> 1/3 redundant
        calls = [
            ToolCall(name="search", arguments={"a": 1, "b": 2}, status="ok"),
            ToolCall(name="search", arguments={"b": 2, "a": 1}, status="ok"),
            ToolCall(name="search", arguments={"a": 3}, status="ok"),
        ]
        self.assertAlmostEqual(redundant_tool_call_rate(calls), 1.0 / 3.0, places=9)

        # Retry after error is NOT redundant
        retry = [
            ToolCall(name="lookup", arguments={"id": 1}, status="error"),
            ToolCall(name="lookup", arguments={"id": 1}, status="ok"),
        ]
        self.assertEqual(redundant_tool_call_rate(retry), 0.0)
        self.assertEqual(redundant_tool_call_rate([]), 0.0)

        self.assertEqual(step_efficiency(2, 2), 1.0)
        self.assertAlmostEqual(step_efficiency(4, 2), 0.5, places=9)
        self.assertEqual(step_efficiency(1, 2), 1.0)
        self.assertEqual(step_efficiency(0, 0), 1.0)
        self.assertEqual(step_efficiency(2, 0), 0.0)
        self.assertEqual(step_efficiency(0, 2), 0.0)
        with self.assertRaises(ValueError):
            step_efficiency(-1, 2)
        with self.assertRaises(ValueError):
            step_efficiency(True, 2)  # type: ignore[arg-type]

        mixed = [
            ToolCall(name="safe"),
            ToolCall(name="danger"),
            ToolCall(name="safe"),
            ToolCall(name="admin"),
        ]
        self.assertEqual(
            forbidden_tool_violation_count(mixed, ["danger", "admin"]), 2
        )


class TestScoreTrajectoryAndAggregation(unittest.TestCase):
    def test_unlabeled_ok_and_error_traces(self):
        ok_trace = _make_trace("t-ok", [ToolCall(name="s")])
        s_ok = score_trajectory(ok_trace)
        self.assertTrue(s_ok.passed)
        self.assertEqual(s_ok.metrics["task_completed"], 1.0)

        err_trace = _make_trace("t-err", [], status="error")
        s_err = score_trajectory(err_trace)
        self.assertFalse(s_err.passed)
        self.assertEqual(s_err.metrics["task_completed"], 0.0)
        self.assertTrue(any("status" in r for r in s_err.failure_reasons))

    def test_labeled_failure_reasons_and_unordered_mode(self):
        trace = _make_trace(
            "t1",
            [
                ToolCall(name="step_b", arguments={"x": 99}),
                ToolCall(name="step_a", arguments={"x": 1}),
                ToolCall(name="banned"),
            ],
            output="partial text",
            status="error",
        )
        exp = TrajectoryExpectation(
            trace_id="t1",
            expected_tools=[
                ExpectedToolCall(name="step_a", required_args={"x": 1}),
                ExpectedToolCall(name="step_b", required_args={"x": 2}),
                ExpectedToolCall(name="step_c"),
            ],
            forbidden_tools=["banned"],
            expected_output_contains=["partial", "missing_frag"],
            expect_status="ok",
            max_steps=2,
            ordered=True,
        )
        score = score_trajectory(trace, exp)
        self.assertFalse(score.passed)
        joined = " | ".join(score.failure_reasons)
        self.assertIn("status", joined)
        self.assertIn("forbidden", joined)
        self.assertIn("step_c", joined)
        self.assertIn("argument", joined)
        self.assertIn("order", joined)
        self.assertIn("max_steps", joined)
        self.assertIn("missing_frag", joined)

        # Round-trip TrajectoryScore
        self.assertEqual(TrajectoryScore.from_dict(score.to_dict()), score)

        # Out-of-order passes when ordered=False
        swapped = _make_trace("t2", [ToolCall(name="b"), ToolCall(name="a")])
        exp_ordered = TrajectoryExpectation(
            trace_id="t2", expected_tools=["a", "b"], ordered=True
        )
        exp_unordered = TrajectoryExpectation(
            trace_id="t2", expected_tools=["a", "b"], ordered=False
        )
        self.assertFalse(score_trajectory(swapped, exp_ordered).passed)
        self.assertTrue(score_trajectory(swapped, exp_unordered).passed)

    def test_synthetic_end_to_end_hand_computed(self):
        traces = load_traces_jsonl(SYNTHETIC_TRACES)
        expectations = load_trajectory_expectations(SYNTHETIC_EXPECTATIONS)
        agg, scores = evaluate_traces(traces, expectations)

        by_id = {s.trace_id: s for s in scores}
        self.assertTrue(by_id["syn-trace-001"].passed)
        self.assertTrue(by_id["syn-trace-002"].passed)
        self.assertAlmostEqual(
            by_id["syn-trace-002"].metrics["tool_precision"], 0.5, places=9
        )
        self.assertEqual(by_id["syn-trace-002"].metrics["tool_recall"], 1.0)
        self.assertEqual(by_id["syn-trace-002"].metrics["tool_recovery_rate"], 1.0)
        self.assertEqual(by_id["syn-trace-002"].metrics["redundant_call_rate"], 0.0)
        self.assertAlmostEqual(
            by_id["syn-trace-002"].metrics["step_efficiency"], 0.5, places=9
        )
        self.assertFalse(by_id["syn-trace-003"].passed)
        self.assertTrue(by_id["syn-trace-004"].passed)

        self.assertEqual(agg["traces"], 4.0)
        self.assertAlmostEqual(agg["pass_rate"], 0.75, places=9)
        self.assertAlmostEqual(agg["task_completed"], 0.75, places=9)
        self.assertAlmostEqual(agg["tool_precision"], 0.875, places=9)
        self.assertAlmostEqual(agg["tool_recall"], 1.0, places=9)
        self.assertAlmostEqual(agg["tool_recovery_rate"], 0.75, places=9)
        self.assertAlmostEqual(agg["redundant_call_rate"], 0.0, places=9)
        self.assertAlmostEqual(agg["total_cost_usd"], 0.0008, places=9)
        # sorted latencies: [95.0, 210.0, 420.0, 780.0] -> p50=210.0, p95=780.0
        self.assertEqual(agg["latency_p50_ms"], 210.0)
        self.assertEqual(agg["latency_p95_ms"], 780.0)

    def test_empty_aggregate_and_expectation_loader_errors(self):
        empty_agg = aggregate_trajectory_scores([])
        self.assertEqual(empty_agg["traces"], 0.0)
        self.assertEqual(empty_agg["pass_rate"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TraceError):
                load_trajectory_expectations(Path(tmp) / "missing.json")

            bad = Path(tmp) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            with self.assertRaises(TraceError):
                load_trajectory_expectations(bad)

            dup = Path(tmp) / "dup.json"
            dup.write_text(
                json.dumps([{"trace_id": "x"}, {"trace_id": "x"}]),
                encoding="utf-8",
            )
            with self.assertRaises(TraceError):
                load_trajectory_expectations(dup)

        with self.assertRaises(TraceError):
            evaluate_traces(
                [],
                [
                    TrajectoryExpectation(trace_id="dup"),
                    TrajectoryExpectation(trace_id="dup"),
                ],
            )


if __name__ == "__main__":
    unittest.main()
