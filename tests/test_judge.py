import json
import tempfile
import unittest
from pathlib import Path

from evalgate import (
    CallableJudge,
    FakeJudge,
    HumanLabel,
    JudgeError,
    JudgeInput,
    JudgeRubric,
    JudgeVerdict,
    PairwiseCase,
    Span,
    ToolCall,
    Trace,
    agreement_rate,
    calibrate_judge,
    check_position_bias,
    check_verbosity_bias,
    cohens_kappa,
    confusion_matrix,
    interpret_kappa,
    load_judge_calibration_set,
    pearson_correlation,
    weighted_cohens_kappa,
)

CALIBRATION_FIXTURE = (
    Path(__file__).resolve().parent.parent
    / "examples"
    / "judge_calibration_synthetic.json"
)


class TestKappaAndAgreement(unittest.TestCase):
    def test_cohens_kappa_hand_computed(self):
        # N=10: TP=5, TN=3, FP=1, FN=1 -> po=0.8, pe=0.6*0.6 + 0.4*0.4 = 0.52
        # kappa = (0.8 - 0.52) / (1 - 0.52) = 0.28 / 0.48 = 7/12
        human = ["pass", "pass", "pass", "pass", "pass", "pass", "fail", "fail", "fail", "fail"]
        judge = ["pass", "pass", "pass", "pass", "pass", "fail", "pass", "fail", "fail", "fail"]
        self.assertAlmostEqual(agreement_rate(human, judge), 0.8, places=9)
        self.assertAlmostEqual(
            cohens_kappa(human, judge, labels=["fail", "pass"]),
            7.0 / 12.0,
            places=9,
        )

        # Perfect agreement
        self.assertEqual(cohens_kappa(["a", "b", "a"], ["a", "b", "a"]), 1.0)
        # Constant single-class agreement (pe=1.0)
        self.assertEqual(cohens_kappa(["pass", "pass"], ["pass", "pass"]), 1.0)
        # Exact chance agreement (po=0.5, pe=0.5)
        self.assertAlmostEqual(
            cohens_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]), 0.0, places=9
        )
        # Complete inversion (po=0.0, pe=0.5 -> kappa=-1.0)
        self.assertAlmostEqual(
            cohens_kappa(["a", "b"], ["b", "a"]), -1.0, places=9
        )

        with self.assertRaises(JudgeError):
            cohens_kappa([], [])
        with self.assertRaises(JudgeError):
            cohens_kappa(["a"], ["a", "b"])
        with self.assertRaises(JudgeError):
            cohens_kappa(["a"], ["c"], labels=["a", "b"])

    def test_weighted_cohens_kappa_hand_computed(self):
        # Binary linear and quadratic both equal unweighted kappa = 7/12
        human_bin = ["pass"] * 6 + ["fail"] * 4
        judge_bin = ["pass"] * 5 + ["fail"] + ["pass"] + ["fail"] * 3
        self.assertAlmostEqual(
            weighted_cohens_kappa(human_bin, judge_bin, ["fail", "pass"], weights="linear"),
            7.0 / 12.0,
            places=9,
        )
        self.assertAlmostEqual(
            weighted_cohens_kappa(human_bin, judge_bin, ["fail", "pass"], weights="quadratic"),
            7.0 / 12.0,
            places=9,
        )

        # 3-class ordinal: unweighted=7/11, linear=5/7, quadratic=4/5
        ordered = ["poor", "partial", "good"]
        a = ["poor", "poor", "partial", "good"]
        b = ["poor", "partial", "partial", "good"]
        self.assertAlmostEqual(cohens_kappa(a, b, labels=ordered), 7.0 / 11.0, places=9)
        self.assertAlmostEqual(
            weighted_cohens_kappa(a, b, ordered, weights="linear"), 5.0 / 7.0, places=9
        )
        self.assertAlmostEqual(
            weighted_cohens_kappa(a, b, ordered, weights="quadratic"), 4.0 / 5.0, places=9
        )

        # Constant single-class -> 1.0
        self.assertEqual(
            weighted_cohens_kappa(["good", "good"], ["good", "good"], ordered), 1.0
        )

        with self.assertRaises(JudgeError):
            weighted_cohens_kappa(a, b, ordered, weights="cubic")
        with self.assertRaises(JudgeError):
            weighted_cohens_kappa(["a"], ["a"], ["a"])

    def test_confusion_matrix_and_interpret_kappa(self):
        cm = confusion_matrix(
            ["pass", "pass", "fail", "fail"],
            ["pass", "fail", "fail", "fail"],
            labels=["fail", "pass"],
        )
        self.assertEqual(
            cm,
            {"fail": {"fail": 2, "pass": 0}, "pass": {"fail": 1, "pass": 1}},
        )
        self.assertEqual(interpret_kappa(-0.1), "poor")
        self.assertEqual(interpret_kappa(0.1), "slight")
        self.assertEqual(interpret_kappa(0.3), "fair")
        self.assertEqual(interpret_kappa(0.5), "moderate")
        self.assertEqual(interpret_kappa(0.7), "substantial")
        self.assertEqual(interpret_kappa(0.9), "almost_perfect")


class TestRubricInputAndCalibration(unittest.TestCase):
    def test_rubric_and_judge_input_from_trace(self):
        rubric = JudgeRubric(
            name="quality",
            description="3-point quality scale",
            labels=["poor", "partial", "good"],
        )
        self.assertEqual(rubric.score_for("poor"), 0.0)
        self.assertEqual(rubric.score_for("partial"), 0.5)
        self.assertEqual(rubric.score_for("good"), 1.0)
        self.assertEqual(JudgeRubric.from_dict(rubric.to_dict()), rubric)

        with self.assertRaises(JudgeError):
            rubric.score_for("unknown")
        with self.assertRaises(JudgeError):
            JudgeRubric(name="bad", description="d", labels=["only-one"])
        with self.assertRaises(JudgeError):
            JudgeRubric(
                name="bad",
                description="d",
                labels=["fail", "pass"],
                score_map={"fail": True, "pass": 1.0},  # type: ignore[dict-item]
            )

        trace = Trace(
            trace_id="tr-1",
            input="Q?",
            output="A.",
            spans=[
                Span(
                    span_id="s1",
                    name="agent",
                    tool_calls=[ToolCall(name="search", arguments={"q": "x"})],
                )
            ],
            metadata={"synthetic": True},
        )
        j_in = JudgeInput.from_trace(trace, reference="Ref.")
        self.assertEqual(j_in.item_id, "tr-1")
        self.assertEqual(j_in.reference, "Ref.")
        self.assertEqual(len(j_in.context), 1)
        self.assertIn("search", j_in.context[0])
        self.assertEqual(JudgeInput.from_dict(j_in.to_dict()), j_in)

    def test_calibrate_judge_pass_fail_and_errors(self):
        rubric = JudgeRubric(name="g", description="groundedness")
        items = [
            JudgeInput(item_id=f"i{i}", prompt="p", response="r")
            for i in range(4)
        ]
        human = [
            HumanLabel(item_id="i0", label="pass"),
            HumanLabel(item_id="i1", label="pass"),
            HumanLabel(item_id="i2", label="fail"),
            HumanLabel(item_id="i3", label="fail"),
        ]
        good_judge = FakeJudge(
            label_map={"i0": "pass", "i1": "pass", "i2": "fail", "i3": "fail"}
        )
        rep = calibrate_judge(good_judge, items, human, rubric, min_kappa=0.6)
        self.assertTrue(rep.calibrated)
        self.assertEqual(rep.cohens_kappa, 1.0)
        self.assertEqual(rep.kappa_band, "almost_perfect")
        self.assertEqual(rep.mean_judge_score, 0.5)
        self.assertEqual(rep.to_dict()["items_evaluated"], 4)

        bad_judge = FakeJudge(
            label_map={"i0": "fail", "i1": "pass", "i2": "pass", "i3": "fail"}
        )
        rep_bad = calibrate_judge(bad_judge, items, human, rubric, min_kappa=0.6)
        self.assertFalse(rep_bad.calibrated)
        self.assertAlmostEqual(rep_bad.cohens_kappa, 0.0, places=9)

        with self.assertRaises(JudgeError):
            calibrate_judge(good_judge, items, human[:-1], rubric)

        invalid_label_judge = CallableJudge(
            fn=lambda it, r: JudgeVerdict(item_id=it.item_id, label="maybe", score=0.5)
        )
        with self.assertRaises(JudgeError):
            calibrate_judge(invalid_label_judge, items, human, rubric)

    def test_callable_judge_dict_and_compare_fn(self):
        rubric = JudgeRubric(name="g", description="d")
        judge = CallableJudge(
            fn=lambda it, r: {"label": "pass", "score": 1.0, "reasoning": "ok"},
            compare_fn=lambda p, a, b, r: "A" if len(a) < len(b) else "B",
            name="custom",
        )
        v = judge.evaluate(JudgeInput(item_id="x", prompt="p", response="r"), rubric)
        self.assertEqual(v.judge_name, "custom")
        self.assertEqual(v.label, "pass")
        choice = judge.compare("p", "short", "much longer", rubric, item_id="c1")
        self.assertEqual(choice.winner, "A")


class TestBiasChecksAndFixture(unittest.TestCase):
    def test_position_bias_checks(self):
        rubric = JudgeRubric(name="g", description="groundedness")
        pairs = [
            PairwiseCase(
                item_id="p1",
                prompt="q1",
                response_a="grounded answer",
                response_b="wrong answer",
            ),
            PairwiseCase(
                item_id="p2",
                prompt="q2",
                response_a="wrong answer",
                response_b="grounded answer",
            ),
        ]

        unbiased = FakeJudge(
            scorer=lambda it, r: "pass" if "grounded" in it.response else "fail"
        )
        rep_ok = check_position_bias(unbiased, pairs, rubric, max_flip_rate=0.1)
        self.assertTrue(rep_ok.passed)
        self.assertEqual(rep_ok.flip_rate, 0.0)
        self.assertEqual(rep_ok.consistency_rate, 1.0)
        self.assertEqual(rep_ok.first_position_rate, 0.5)
        self.assertEqual(rep_ok.second_position_rate, 0.5)

        biased = FakeJudge(position_bias="A")
        rep_bad = check_position_bias(biased, pairs, rubric, max_flip_rate=0.1)
        self.assertFalse(rep_bad.passed)
        self.assertEqual(rep_bad.flip_rate, 1.0)
        self.assertEqual(rep_bad.first_position_rate, 1.0)

        # Partial bias: flips p1 only -> 1/2 = 0.5
        def partial_fn(prompt, a, b, r):
            return "A" if prompt == "q1" else ("A" if "grounded" in a else "B")

        partial = FakeJudge(pairwise_fn=partial_fn)
        rep_partial = check_position_bias(partial, pairs, rubric, max_flip_rate=0.1)
        self.assertFalse(rep_partial.passed)
        self.assertEqual(rep_partial.flip_rate, 0.5)
        self.assertEqual(rep_partial.consistency_rate, 0.5)

    def test_pearson_and_verbosity_bias(self):
        self.assertAlmostEqual(
            pearson_correlation([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]), 1.0, places=9
        )
        self.assertAlmostEqual(
            pearson_correlation([1.0, 2.0, 3.0], [6.0, 4.0, 2.0]), -1.0, places=9
        )
        self.assertEqual(pearson_correlation([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]), 0.0)
        with self.assertRaises(JudgeError):
            pearson_correlation([1.0], [1.0])

        items = [
            JudgeInput(item_id="a", prompt="p", response="x" * 10),
            JudgeInput(item_id="b", prompt="p", response="x" * 20),
            JudgeInput(item_id="c", prompt="p", response="x" * 30),
        ]
        pos_verdicts = [
            JudgeVerdict(item_id="a", label="fail", score=0.0),
            JudgeVerdict(item_id="b", label="partial", score=0.5),
            JudgeVerdict(item_id="c", label="pass", score=1.0),
        ]
        rep_pos = check_verbosity_bias(items, pos_verdicts, max_abs_correlation=0.5)
        self.assertFalse(rep_pos.passed)
        self.assertAlmostEqual(rep_pos.length_score_correlation, 1.0, places=9)
        self.assertEqual(rep_pos.mean_length_by_label["pass"], 30.0)

        neg_verdicts = [
            JudgeVerdict(item_id="a", label="pass", score=1.0),
            JudgeVerdict(item_id="b", label="partial", score=0.5),
            JudgeVerdict(item_id="c", label="fail", score=0.0),
        ]
        rep_neg = check_verbosity_bias(items, neg_verdicts, max_abs_correlation=0.5)
        self.assertFalse(rep_neg.passed)
        self.assertAlmostEqual(rep_neg.length_score_correlation, -1.0, places=9)

        const_verdicts = [
            JudgeVerdict(item_id="a", label="pass", score=1.0),
            JudgeVerdict(item_id="b", label="pass", score=1.0),
            JudgeVerdict(item_id="c", label="pass", score=1.0),
        ]
        rep_const = check_verbosity_bias(items, const_verdicts)
        self.assertTrue(rep_const.passed)
        self.assertEqual(rep_const.length_score_correlation, 0.0)

    def test_synthetic_calibration_fixture_end_to_end(self):
        raw = json.loads(CALIBRATION_FIXTURE.read_text(encoding="utf-8"))
        self.assertIs(raw.get("synthetic"), True)

        rubric, items, human_labels, pairs = load_judge_calibration_set(
            CALIBRATION_FIXTURE
        )
        self.assertEqual(len(items), 6)
        self.assertEqual(len(human_labels), 6)
        self.assertEqual(len(pairs), 2)

        # Fake judge matching synthetic labels and unbiased pairwise rule
        label_map = {hl.item_id: hl.label for hl in human_labels}
        judge = FakeJudge(
            label_map=label_map,
            scorer=lambda it, r: "pass" if "Grounded" in it.response else "fail",
        )
        cal_report = calibrate_judge(judge, items, human_labels, rubric, min_kappa=0.6)
        self.assertTrue(cal_report.calibrated)
        self.assertEqual(cal_report.cohens_kappa, 1.0)

        pos_report = check_position_bias(judge, pairs, rubric, max_flip_rate=0.1)
        self.assertTrue(pos_report.passed)
        self.assertEqual(pos_report.flip_rate, 0.0)

        verb_report = check_verbosity_bias(
            items, cal_report.verdicts, max_abs_correlation=0.5
        )
        self.assertTrue(verb_report.passed)

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(JudgeError):
                load_judge_calibration_set(Path(tmp) / "missing.json")


if __name__ == "__main__":
    unittest.main()
