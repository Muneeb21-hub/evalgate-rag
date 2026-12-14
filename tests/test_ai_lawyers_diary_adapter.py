import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from evalgate.adapters import AILawyersDiaryAdapter
from evalgate.dataset import load_dataset
from evalgate.runner import extract_citations, run_dataset
from evalgate.schemas import AdapterResponse, EvalCase

REAL_DATASET = (
    Path(__file__).resolve().parent.parent / "examples" / "legal_golden_real.json"
)


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class _FakePopen:
    def __init__(self, replies: list[dict]) -> None:
        self.written: list[str] = []
        self._replies = list(replies)
        self._terminated = False
        self.stdin = self
        self.stdout = self._stdout_iter()
        self.stderr = io.StringIO("")
        self.closed = False

    def write(self, data: str) -> int:
        self.written.append(data)
        return len(data)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True

    def _stdout_iter(self):
        for reply in self._replies:
            yield json.dumps(reply) + "\n"

    def poll(self):
        return 0 if self._terminated else None

    def terminate(self) -> None:
        self._terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        self._terminated = True


class TestAILawyersDiaryAdapterConfig(unittest.TestCase):
    def test_requires_endpoint_or_project_dir(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                AILawyersDiaryAdapter()

    def test_rejects_non_http_endpoint(self):
        with self.assertRaises(ValueError):
            AILawyersDiaryAdapter(endpoint="ftp://example.com/search")


class TestAILawyersDiaryAdapterHTTP(unittest.TestCase):
    def test_maps_grounded_sources_and_forwards_filters(self):
        captured: dict = {}

        def fake_urlopen(req, timeout=0):
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _FakeHTTPResponse(
                {
                    "result": {
                        "answer": (
                            "Held in [Lahore High Court, 2019 LHC 1235, 2019] "
                            "and [Supreme Court, Unreported - C.P.L.A. 8/2023, 2026]."
                        ),
                        "sources": [
                            {"citation": "2019 LHC 1235", "isWeb": False},
                            {"citation": "2019 LHC 1235", "isWeb": False},
                            {
                                "citation": "Unreported Decision",
                                "case_no": "C.P.L.A. 8/2023",
                                "isWeb": False,
                            },
                            {"citation": "https://example.com", "isWeb": True},
                        ],
                        "confidence": "high",
                        "fallback": False,
                    }
                }
            )

        adapter = AILawyersDiaryAdapter(
            endpoint="https://example.cloudfunctions.net/hybridCaseLawSearch",
            auth_token="test-token",
            bypass_cache=True,
            timeout=45.0,
        )
        case = EvalCase(
            id="Q01",
            question="What was held in 2019 LHC 1235?",
            expected_sources=["2019 LHC 1235"],
            filters={"court": "Lahore High Court"},
        )
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            resp = adapter.answer_case(case)

        self.assertEqual(
            captured["url"],
            "https://example.cloudfunctions.net/hybridCaseLawSearch",
        )
        self.assertEqual(captured["headers"].get("Authorization"), "Bearer test-token")
        self.assertEqual(captured["timeout"], 45.0)
        self.assertEqual(
            captured["body"]["data"]["filters"], {"court": "Lahore High Court"}
        )
        self.assertTrue(captured["body"]["data"]["caseContext"].startswith("evalgate_"))
        self.assertFalse(resp.refused)
        self.assertEqual(resp.retrieved_sources, ["2019 LHC 1235", "C.P.L.A. 8/2023"])
        self.assertEqual(resp.input_tokens, 0)
        self.assertEqual(resp.output_tokens, 0)

    def test_maps_fallback_and_refusal_phrase_to_refused(self):
        adapter = AILawyersDiaryAdapter(
            endpoint="https://example.cloudfunctions.net/hybridCaseLawSearch",
            bypass_cache=False,
        )
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse(
                {
                    "result": {
                        "answer": "Retrieved via live search grounding.",
                        "sources": [{"citation": "Web Result", "isWeb": True}],
                        "confidence": "low",
                        "fallback": True,
                    }
                }
            ),
        ):
            resp = adapter.answer("Mars Colony Space Mining Tax Tribunal Act 2099")
        self.assertTrue(resp.refused)
        self.assertEqual(resp.retrieved_sources, [])

        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse(
                {
                    "result": {
                        "answer": (
                            "I could not find relevant Pakistani case law on this "
                            "specific point. Please consult a qualified lawyer."
                        ),
                        "sources": [{"citation": "2019 LHC 1235", "isWeb": False}],
                        "fallback": False,
                    }
                }
            ),
        ):
            resp2 = adapter.answer("Out of corpus question")
        self.assertTrue(resp2.refused)
        self.assertEqual(resp2.retrieved_sources, [])

    def test_http_errors_raise_runtime_error(self):
        adapter = AILawyersDiaryAdapter(
            endpoint="https://example.cloudfunctions.net/hybridCaseLawSearch"
        )
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("connection refused"),
        ):
            with self.assertRaises(RuntimeError):
                adapter.answer("query")

        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse({"error": {"message": "unauthenticated"}}),
        ):
            with self.assertRaises(RuntimeError):
                adapter.answer("query")


class TestAILawyersDiaryAdapterNodeBridge(unittest.TestCase):
    def test_node_bridge_round_trip_and_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_proc = _FakePopen(
                [
                    {
                        "id": 1,
                        "ok": True,
                        "result": {
                            "answer": "See [Supreme Court, PLD 2010 SC 759, 2010].",
                            "sources": [{"citation": "PLD 2010 SC 759", "isWeb": False}],
                            "confidence": "high",
                            "fallback": False,
                        },
                    }
                ]
            )
            adapter = AILawyersDiaryAdapter(project_dir=tmp)
            case = EvalCase(
                id="Q05",
                question="Constitutional principles in PLD 2010 SC 759",
                expected_sources=["PLD 2010 SC 759"],
                filters={"court": "Supreme Court"},
            )
            with mock.patch("subprocess.Popen", return_value=fake_proc):
                resp = adapter.answer_case(case)
                adapter.close()

        self.assertFalse(resp.refused)
        self.assertEqual(resp.retrieved_sources, ["PLD 2010 SC 759"])
        sent = json.loads(fake_proc.written[0])
        self.assertEqual(sent["payload"]["filters"], {"court": "Supreme Court"})
        self.assertTrue(fake_proc.closed)
        self.assertEqual(fake_proc.poll(), 0)


class TestRealGoldenDatasetAndCitations(unittest.TestCase):
    def test_legal_golden_real_loads_and_validates(self):
        name, cases = load_dataset(REAL_DATASET)
        self.assertEqual(name, "ai-lawyers-diary-golden-25")
        self.assertEqual(len(cases), 25)
        self.assertEqual(sum(1 for c in cases if c.expected_sources), 5)
        self.assertEqual(sum(1 for c in cases if c.should_refuse), 3)

    def test_extract_citations_supports_legal_brackets(self):
        text = (
            "As held in [Supreme Court, PLD 2010 SC 759, 2010] and "
            "[Lahore High Court, 2019 LHC 1235, 2019], plus [doc-a]."
        )
        self.assertEqual(
            extract_citations(text),
            ["PLD 2010 SC 759", "2019 LHC 1235", "doc-a"],
        )

    def test_runner_computes_mrr_over_cases_with_expected_sources_only(self):
        _, cases = load_dataset(REAL_DATASET)

        class _MockAdapter(AILawyersDiaryAdapter):
            def __init__(self) -> None:
                self.name = "mock-ald"
                self.model = "mock-model"

            def answer_case(self, case: EvalCase) -> AdapterResponse:
                if case.should_refuse:
                    return AdapterResponse(
                        answer="Insufficient local evidence.",
                        retrieved_sources=[],
                        refused=True,
                    )
                if case.expected_sources:
                    cit = case.expected_sources[0]
                    return AdapterResponse(
                        answer=(
                            f"According to [Supreme Court, {cit}, 2019], "
                            + " ".join(case.expected_answer_contains)
                        ),
                        retrieved_sources=[cit],
                        refused=False,
                    )
                return AdapterResponse(
                    answer=(
                        "According to [Supreme Court, 2020 SCMR 100, 2020], "
                        + " ".join(case.expected_answer_contains)
                    ),
                    retrieved_sources=["2020 SCMR 100"],
                    refused=False,
                )

            def close(self) -> None:
                return None

        report = run_dataset(_MockAdapter(), cases, "real-mock")
        agg = report.aggregate_metrics
        self.assertEqual(agg["cases"], 25.0)
        self.assertEqual(agg["pass_rate"], 1.0)
        self.assertEqual(agg["recall_at_5"], 1.0)
        self.assertEqual(agg["mrr"], 1.0)
        self.assertEqual(agg["citation_accuracy"], 1.0)
        self.assertEqual(agg["refusal_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
