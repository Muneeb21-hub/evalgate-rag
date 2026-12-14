"""Golden-dataset loading and validation.

Supported formats:
- ``.json``  — either a list of cases, or an object with a ``cases`` list
  (optionally with a ``name``).
- ``.jsonl`` — one case object per line.
"""

from __future__ import annotations

import json
from pathlib import Path

from .schemas import EvalCase


class DatasetError(ValueError):
    """Raised when a golden dataset cannot be loaded or is invalid."""


def _validate(cases: list[EvalCase], source: str) -> list[EvalCase]:
    if not cases:
        raise DatasetError(f"{source}: dataset contains no cases")
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise DatasetError(f"{source}: duplicate case id {case.id!r}")
        seen.add(case.id)
        if (
            not case.should_refuse
            and not case.expected_sources
            and not case.expected_answer_contains
        ):
            raise DatasetError(
                f"{source}: case {case.id!r} is not a refusal case and must specify "
                "expected_sources or expected_answer_contains"
            )
    return cases


def load_dataset(path: str | Path) -> tuple[str, list[EvalCase]]:
    """Load a dataset file. Returns (dataset_name, cases)."""
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"Dataset file not found: {path}")
    suffix = path.suffix.lower()

    try:
        if suffix == ".jsonl":
            cases = []
            for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                line = line.strip()
                if not line:
                    continue
                try:
                    cases.append(EvalCase.from_dict(json.loads(line)))
                except (json.JSONDecodeError, ValueError) as exc:
                    raise DatasetError(f"{path}:{lineno}: {exc}") from exc
            return path.stem, _validate(cases, str(path))

        if suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                name = str(raw.get("name", path.stem))
                raw_cases = raw.get("cases")
                if not isinstance(raw_cases, list):
                    raise DatasetError(
                        f"{path}: expected a list of cases or an object "
                        "with a 'cases' list"
                    )
            elif isinstance(raw, list):
                name, raw_cases = path.stem, raw
            else:
                raise DatasetError(f"{path}: top-level JSON must be a list or object")
            cases = []
            for index, item in enumerate(raw_cases):
                try:
                    cases.append(EvalCase.from_dict(item))
                except ValueError as exc:
                    raise DatasetError(f"{path}: case #{index}: {exc}") from exc
            return name, _validate(cases, str(path))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{path}: invalid JSON: {exc}") from exc

    raise DatasetError(
        f"{path}: unsupported dataset format {suffix!r} (use .json or .jsonl)"
    )
