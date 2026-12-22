import json
import math
import tempfile
import unittest
from pathlib import Path

from evalgate import (
    Span,
    ToolCall,
    Trace,
    TraceError,
    TraceStore,
    iter_traces_jsonl,
    load_traces_jsonl,
    save_traces_jsonl,
)

SYNTHETIC_FIXTURE = (
    Path(__file__).resolve().parent.parent
    / "examples"
    / "agent_traces_synthetic.jsonl"
)


class TestToolCall(unittest.TestCase):
    def test_valid_creation_and_round_trip(self):
        tc = ToolCall(
            name="search_docs",
            arguments={"query": "bail"},
            call_id="tc-1",
            output={"hits": 2},
            status="ok",
            latency_ms=42.5,
        )
        self.assertFalse(tc.is_error)
        restored = ToolCall.from_dict(tc.to_dict())
        self.assertEqual(restored, tc)

    def test_from_dict_generates_call_id_and_defaults(self):
        tc = ToolCall.from_dict({"name": "lookup"})
        self.assertEqual(tc.name, "lookup")
        self.assertEqual(tc.arguments, {})
        self.assertTrue(tc.call_id)
        self.assertEqual(tc.status, "ok")
        self.assertEqual(tc.latency_ms, 0.0)

    def test_is_error_status(self):
        tc = ToolCall(name="fetch", status="error", error="timeout")
        self.assertTrue(tc.is_error)

    def test_validation_errors(self):
        with self.assertRaises(TraceError):
            ToolCall(name="")
        with self.assertRaises(TraceError):
            ToolCall(name="   ")
        with self.assertRaises(TraceError):
            ToolCall(name="t", arguments=["not", "a", "dict"])  # type: ignore[arg-type]
        with self.assertRaises(TraceError):
            ToolCall(name="t", status="failed")
        with self.assertRaises(TraceError):
            ToolCall(name="t", error=123)  # type: ignore[arg-type]
        with self.assertRaises(TraceError):
            ToolCall(name="t", latency_ms=-1.0)
        with self.assertRaises(TraceError):
            ToolCall(name="t", latency_ms=True)  # type: ignore[arg-type]
        with self.assertRaises(TraceError):
            ToolCall(name="t", latency_ms=math.nan)
        with self.assertRaises(TraceError):
            ToolCall(name="t", latency_ms=math.inf)
        with self.assertRaises(TraceError):
            ToolCall.from_dict({})
        with self.assertRaises(TraceError):
            ToolCall.from_dict("bad")  # type: ignore[arg-type]


class TestSpan(unittest.TestCase):
    def test_duration_ms_precedence(self):
        explicit = Span(
            span_id="s1",
            name="op",
            start_time_ms=10.0,
            end_time_ms=100.0,
            latency_ms=55.0,
        )
        self.assertEqual(explicit.duration_ms, 55.0)

        derived = Span(
            span_id="s2",
            name="op",
            start_time_ms=10.0,
            end_time_ms=100.0,
        )
        self.assertEqual(derived.duration_ms, 90.0)

        empty = Span(span_id="s3", name="op")
        self.assertEqual(empty.duration_ms, 0.0)

    def test_round_trip(self):
        span = Span(
            span_id="s1",
            name="llm.plan",
            kind="llm",
            parent_span_id="root",
            start_time_ms=10.0,
            end_time_ms=80.0,
            status="ok",
            model="synthetic-model",
            input_tokens=100,
            output_tokens=25,
            cost_usd=0.001,
            input="prompt",
            output="response",
            tool_calls=[ToolCall(name="search", arguments={"q": "x"}, call_id="c1")],
            attributes={"step": 1},
        )
        restored = Span.from_dict(span.to_dict())
        self.assertEqual(restored, span)

    def test_validation_errors(self):
        with self.assertRaises(TraceError):
            Span(span_id="", name="op")
        with self.assertRaises(TraceError):
            Span(span_id="s1", name="")
        with self.assertRaises(TraceError):
            Span(span_id="s1", name="op", kind="unknown")
        with self.assertRaises(TraceError):
            Span(span_id="s1", name="op", status="pending")
        with self.assertRaises(TraceError):
            Span(span_id="s1", name="op", parent_span_id="s1")
        with self.assertRaises(TraceError):
            Span(span_id="s1", name="op", start_time_ms=50.0, end_time_ms=40.0)
        with self.assertRaises(TraceError):
            Span(span_id="s1", name="op", latency_ms=-5.0)
        with self.assertRaises(TraceError):
            Span(span_id="s1", name="op", input_tokens=-1)
        with self.assertRaises(TraceError):
            Span(span_id="s1", name="op", output_tokens=True)  # type: ignore[arg-type]
        with self.assertRaises(TraceError):
            Span(span_id="s1", name="op", cost_usd=-0.01)
        with self.assertRaises(TraceError):
            Span(span_id="s1", name="op", cost_usd=False)  # type: ignore[arg-type]
        with self.assertRaises(TraceError):
            Span(span_id="s1", name="op", cost_usd=math.nan)
        with self.assertRaises(TraceError):
            Span(span_id="s1", name="op", tool_calls="bad")  # type: ignore[arg-type]
        with self.assertRaises(TraceError):
            Span(span_id="s1", name="op", tool_calls=["not-a-tool-call"])  # type: ignore[list-item]
        with self.assertRaises(TraceError):
            Span(span_id="s1", name="op", attributes=[])  # type: ignore[arg-type]
        with self.assertRaises(TraceError):
            Span.from_dict({"span_id": "s1"})
        with self.assertRaises(TraceError):
            Span.from_dict({"span_id": "s1", "name": "op", "tool_calls": {}})


class TestTrace(unittest.TestCase):
    def test_structural_validation(self):
        with self.assertRaises(TraceError):
            Trace(
                trace_id="t1",
                spans=[
                    Span(span_id="dup", name="a"),
                    Span(span_id="dup", name="b"),
                ],
            )

        with self.assertRaises(TraceError):
            Trace(
                trace_id="t2",
                spans=[Span(span_id="child", name="c", parent_span_id="missing")],
            )

        with self.assertRaises(TraceError):
            Trace(
                trace_id="t3",
                spans=[
                    Span(span_id="a", name="a", parent_span_id="b"),
                    Span(span_id="b", name="b", parent_span_id="a"),
                ],
            )

        with self.assertRaises(TraceError):
            Trace(
                trace_id="t4",
                spans=[
                    Span(span_id="a", name="a", parent_span_id="c"),
                    Span(span_id="b", name="b", parent_span_id="a"),
                    Span(span_id="c", name="c", parent_span_id="b"),
                ],
            )

    def test_aggregates_with_timestamps(self):
        root = Span(
            span_id="root",
            name="agent",
            kind="agent",
            start_time_ms=100.0,
            end_time_ms=350.0,
        )
        llm1 = Span(
            span_id="llm1",
            name="plan",
            kind="llm",
            parent_span_id="root",
            start_time_ms=110.0,
            end_time_ms=210.0,
            input_tokens=100,
            output_tokens=20,
            cost_usd=0.002,
            tool_calls=[
                ToolCall(name="search", call_id="tc1"),
                ToolCall(name="filter", call_id="tc2"),
            ],
        )
        llm2 = Span(
            span_id="llm2",
            name="synth",
            kind="llm",
            parent_span_id="root",
            start_time_ms=180.0,  # overlaps with llm1
            end_time_ms=400.0,  # extends past root end
            input_tokens=50,
            output_tokens=30,
            cost_usd=0.003,
            tool_calls=[ToolCall(name="format", call_id="tc3")],
        )
        trace = Trace(
            trace_id="t-ts",
            input="q",
            output="a",
            spans=[root, llm1, llm2],
            timestamp=1700000000.0,
            metadata={"synthetic": True},
            tags=["synthetic"],
        )

        self.assertEqual(trace.total_input_tokens, 150)
        self.assertEqual(trace.total_output_tokens, 50)
        self.assertEqual(trace.total_tokens, 200)
        self.assertAlmostEqual(trace.total_cost_usd, 0.005, places=9)
        # max(end)=400.0 - min(start)=100.0
        self.assertEqual(trace.total_latency_ms, 300.0)
        self.assertEqual([tc.call_id for tc in trace.tool_calls], ["tc1", "tc2", "tc3"])
        self.assertEqual([s.span_id for s in trace.root_spans], ["root"])
        self.assertEqual([s.span_id for s in trace.children_of("root")], ["llm1", "llm2"])
        self.assertEqual([s.span_id for s in trace.spans_by_kind("llm")], ["llm1", "llm2"])
        self.assertEqual(set(trace.span_map().keys()), {"root", "llm1", "llm2"})
        self.assertFalse(trace.has_errors)

        with self.assertRaises(TraceError):
            trace.spans_by_kind("invalid")

        restored = Trace.from_dict(trace.to_dict())
        self.assertEqual(restored, trace)

    def test_total_latency_without_timestamps_uses_roots_only(self):
        root1 = Span(span_id="r1", name="r1", latency_ms=100.0)
        child1 = Span(span_id="c1", name="c1", parent_span_id="r1", latency_ms=80.0)
        root2 = Span(span_id="r2", name="r2", latency_ms=40.0)
        trace = Trace(trace_id="t-no-ts", spans=[root1, child1, root2])
        self.assertEqual(trace.total_latency_ms, 140.0)

    def test_has_errors_detection(self):
        t_trace_err = Trace(trace_id="t1", status="error")
        self.assertTrue(t_trace_err.has_errors)

        t_span_err = Trace(
            trace_id="t2",
            spans=[Span(span_id="s1", name="s1", status="error")],
        )
        self.assertTrue(t_span_err.has_errors)

        t_tool_err = Trace(
            trace_id="t3",
            spans=[
                Span(
                    span_id="s1",
                    name="s1",
                    status="ok",
                    tool_calls=[ToolCall(name="t", status="error")],
                )
            ],
        )
        self.assertTrue(t_tool_err.has_errors)


class TestJSONLIO(unittest.TestCase):
    def test_load_synthetic_fixture(self):
        traces = load_traces_jsonl(SYNTHETIC_FIXTURE)
        self.assertEqual(len(traces), 4)
        for trace in traces:
            self.assertIs(trace.metadata.get("synthetic"), True)
            self.assertIn("synthetic", trace.tags)

        by_id = {t.trace_id: t for t in traces}
        self.assertFalse(by_id["syn-trace-001"].has_errors)
        self.assertEqual(by_id["syn-trace-001"].total_latency_ms, 420.0)
        self.assertEqual(by_id["syn-trace-001"].total_tokens, 400)
        self.assertTrue(by_id["syn-trace-002"].has_errors)
        self.assertEqual(by_id["syn-trace-002"].status, "ok")
        self.assertEqual(len(by_id["syn-trace-002"].tool_calls), 2)
        self.assertEqual(by_id["syn-trace-003"].status, "error")
        self.assertEqual(len(by_id["syn-trace-004"].tool_calls), 0)

    def test_save_and_load_round_trip(self):
        traces = load_traces_jsonl(SYNTHETIC_FIXTURE)
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "nested" / "out.jsonl"
            returned = save_traces_jsonl(traces, out_path)
            self.assertEqual(returned, out_path)
            reloaded = load_traces_jsonl(out_path)
            self.assertEqual(reloaded, traces)

    def test_blank_lines_skipped_and_errors_include_line_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blanks.jsonl"
            t = Trace(trace_id="a", input="hi", timestamp=1.0)
            path.write_text("\n" + json.dumps(t.to_dict()) + "\n\n", encoding="utf-8")
            self.assertEqual(list(iter_traces_jsonl(path)), [t])

            bad_json = Path(tmp) / "bad_json.jsonl"
            bad_json.write_text(
                json.dumps(t.to_dict()) + "\n{bad json\n", encoding="utf-8"
            )
            with self.assertRaises(TraceError) as ctx:
                load_traces_jsonl(bad_json)
            self.assertIn(":2:", str(ctx.exception))

            bad_schema = Path(tmp) / "bad_schema.jsonl"
            bad_schema.write_text("\n\n" + json.dumps({"input": "x"}) + "\n", encoding="utf-8")
            with self.assertRaises(TraceError) as ctx2:
                load_traces_jsonl(bad_schema)
            self.assertIn(":3:", str(ctx2.exception))

            dup = Path(tmp) / "dup.jsonl"
            dup.write_text(
                json.dumps(t.to_dict()) + "\n" + json.dumps(t.to_dict()) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(TraceError) as ctx3:
                load_traces_jsonl(dup)
            self.assertIn(":2:", str(ctx3.exception))
            self.assertIn("duplicate", str(ctx3.exception).lower())

            empty = Path(tmp) / "empty.jsonl"
            empty.write_text("  \n\n", encoding="utf-8")
            with self.assertRaises(TraceError):
                load_traces_jsonl(empty)
            self.assertEqual(load_traces_jsonl(empty, allow_empty=True), [])

            with self.assertRaises(TraceError):
                load_traces_jsonl(Path(tmp) / "does_not_exist.jsonl")


class TestTraceStoreAgentTraces(unittest.TestCase):
    def test_log_get_overwrite_recent_and_coexistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "traces.db"
            with TraceStore(db_path) as store:
                # Coexistence with v1 flat traces
                store.log(
                    question="v1 q",
                    answer="v1 a",
                    sources=["doc-1"],
                    adapter="demo",
                    model="demo-keyword-rag",
                    latency_ms=10.0,
                )

                t1 = Trace(trace_id="t1", input="first", output="o1", timestamp=100.0)
                t2 = Trace(trace_id="t2", input="second", output="o2", timestamp=200.0)
                self.assertEqual(store.log_agent_trace(t1), "t1")
                self.assertEqual(store.log_agent_trace(t2), "t2")
                self.assertIsNone(store.get_agent_trace("missing"))
                self.assertEqual(store.get_agent_trace("t1"), t1)

                with self.assertRaises(TraceError):
                    store.log_agent_trace(t1)

                t1_updated = Trace(
                    trace_id="t1", input="first", output="updated", timestamp=300.0
                )
                store.log_agent_trace(t1_updated, overwrite=True)
                self.assertEqual(store.get_agent_trace("t1"), t1_updated)

                recent = store.recent_agent_traces(limit=1)
                self.assertEqual(recent, [t1_updated])

                recent_all = store.recent_agent_traces(limit=10)
                self.assertEqual([t.trace_id for t in recent_all], ["t1", "t2"])

                # v1 summary unaffected by agent_traces
                self.assertEqual(store.summary()["requests"], 1)
                self.assertEqual(store.recent(5)[0]["question"], "v1 q")

    def test_ingest_jsonl_synthetic_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "traces.db"
            with TraceStore(db_path) as store:
                count = store.ingest_jsonl(SYNTHETIC_FIXTURE)
                self.assertEqual(count, 4)
                loaded = store.get_agent_trace("syn-trace-001")
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertEqual(loaded.total_tokens, 400)
                with self.assertRaises(TraceError):
                    store.ingest_jsonl(SYNTHETIC_FIXTURE)
                self.assertEqual(
                    store.ingest_jsonl(SYNTHETIC_FIXTURE, overwrite=True), 4
                )


if __name__ == "__main__":
    unittest.main()
