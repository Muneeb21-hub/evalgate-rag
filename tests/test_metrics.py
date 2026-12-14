import unittest

from evalgate import metrics


class TestRetrievalMetrics(unittest.TestCase):
    def test_recall_at_k_full(self):
        self.assertEqual(metrics.recall_at_k(["a", "b", "c"], ["a", "c"], k=3), 1.0)

    def test_recall_at_k_partial_and_cutoff(self):
        self.assertEqual(metrics.recall_at_k(["a", "x", "c"], ["a", "c"], k=2), 0.5)
        self.assertEqual(metrics.recall_at_k(["a", "x", "c"], ["a", "c"], k=3), 1.0)

    def test_recall_at_k_no_expected(self):
        self.assertEqual(metrics.recall_at_k(["a"], []), 1.0)

    def test_recall_at_k_invalid_k(self):
        with self.assertRaises(ValueError):
            metrics.recall_at_k(["a"], ["a"], k=0)

    def test_reciprocal_rank(self):
        self.assertEqual(metrics.reciprocal_rank(["a", "b"], ["a"]), 1.0)
        self.assertEqual(metrics.reciprocal_rank(["x", "b"], ["b"]), 0.5)
        self.assertEqual(metrics.reciprocal_rank(["x", "y"], ["b"]), 0.0)

    def test_mean_reciprocal_rank(self):
        rankings = [(["a"], ["a"]), (["x", "b"], ["b"])]
        self.assertEqual(metrics.mean_reciprocal_rank(rankings), 0.75)
        self.assertEqual(metrics.mean_reciprocal_rank([]), 0.0)


class TestAnswerMetrics(unittest.TestCase):
    def test_citation_accuracy_grounded(self):
        self.assertEqual(
            metrics.citation_accuracy(["a"], ["a", "b"], ["a"]), 1.0
        )

    def test_citation_accuracy_ungrounded(self):
        # Cited a source that was never retrieved.
        self.assertEqual(metrics.citation_accuracy(["z"], ["a"], ["a"]), 0.0)
        # Cited a retrieved but unexpected source.
        self.assertEqual(metrics.citation_accuracy(["b"], ["a", "b"], ["a"]), 0.0)

    def test_citation_accuracy_no_citations(self):
        self.assertEqual(metrics.citation_accuracy([], ["a"], ["a"]), 0.0)
        self.assertEqual(metrics.citation_accuracy([], [], []), 1.0)

    def test_refusal_accuracy(self):
        outcomes = [(True, True), (False, False), (False, True), (True, False)]
        self.assertEqual(metrics.refusal_accuracy(outcomes), 0.5)
        self.assertEqual(metrics.refusal_accuracy([]), 1.0)

    def test_answer_contains_score_case_insensitive(self):
        self.assertEqual(
            metrics.answer_contains_score("Further Inquiry applies", ["further inquiry"]),
            1.0,
        )
        self.assertEqual(
            metrics.answer_contains_score("hello", ["hello", "world"]), 0.5
        )
        self.assertEqual(metrics.answer_contains_score("hello", []), 1.0)


class TestLatencyAndCost(unittest.TestCase):
    def test_percentile(self):
        values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        self.assertEqual(metrics.percentile(values, 50), 50)
        self.assertEqual(metrics.percentile(values, 95), 100)
        self.assertEqual(metrics.percentile(values, 0), 10)
        self.assertEqual(metrics.percentile([], 95), 0.0)

    def test_percentile_invalid(self):
        with self.assertRaises(ValueError):
            metrics.percentile([1], 101)

    def test_latency_percentiles_and_mean_cost(self):
        result = metrics.latency_percentiles([100.0, 200.0, 300.0])
        self.assertEqual(result["latency_p50_ms"], 200.0)
        self.assertEqual(result["latency_mean_ms"], 200.0)
        self.assertEqual(metrics.mean_cost([0.01, 0.03]), 0.02)
        self.assertEqual(metrics.mean_cost([]), 0.0)


if __name__ == "__main__":
    unittest.main()
