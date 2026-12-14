import json
import tempfile
import unittest
from pathlib import Path

from evalgate.dataset import DatasetError, load_dataset

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "legal_golden.json"


class TestLoadDataset(unittest.TestCase):
    def test_load_example_dataset(self):
        name, cases = load_dataset(EXAMPLE)
        self.assertEqual(name, "legal-golden-demo")
        self.assertEqual(len(cases), 12)
        self.assertEqual(sum(1 for c in cases if c.should_refuse), 3)

    def test_load_json_list_and_jsonl(self):
        case = {
            "id": "c1",
            "question": "Q?",
            "expected_sources": ["doc-1"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            list_path = Path(tmp) / "list.json"
            list_path.write_text(json.dumps([case]))
            name, cases = load_dataset(list_path)
            self.assertEqual((name, len(cases)), ("list", 1))

            jsonl_path = Path(tmp) / "cases.jsonl"
            jsonl_path.write_text(json.dumps(case) + "\n\n")
            name, cases = load_dataset(jsonl_path)
            self.assertEqual((name, len(cases)), ("cases", 1))

    def test_missing_file(self):
        with self.assertRaises(DatasetError):
            load_dataset("does-not-exist.json")

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{not json")
            with self.assertRaises(DatasetError):
                load_dataset(path)

    def test_duplicate_ids_rejected(self):
        case = {"id": "dup", "question": "Q?", "expected_sources": ["d"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dup.json"
            path.write_text(json.dumps([case, case]))
            with self.assertRaises(DatasetError):
                load_dataset(path)

    def test_answerable_case_needs_expected_sources(self):
        case = {"id": "c1", "question": "Q?"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps([case]))
            with self.assertRaises(DatasetError):
                load_dataset(path)

    def test_missing_required_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps([{"id": "c1"}]))
            with self.assertRaises(DatasetError):
                load_dataset(path)

    def test_unsupported_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.yaml"
            path.write_text("cases: []")
            with self.assertRaises(DatasetError):
                load_dataset(path)


if __name__ == "__main__":
    unittest.main()
