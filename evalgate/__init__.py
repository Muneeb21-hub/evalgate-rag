"""EvalGate — LLM evaluation & observability harness.

Golden datasets, retrieval/answer metrics, a CI regression gate, and
SQLite request tracing. Standard library only.
"""

from .adapters import AILawyersDiaryAdapter, Adapter, DemoRAGAdapter, HTTPAdapter
from .dataset import load_dataset
from .gate import GateThresholds, GateVerdict, compare_reports
from .runner import run_dataset
from .schemas import AdapterResponse, CaseResult, EvalCase, RunReport
from .tracing import TraceStore, estimate_cost_usd

__version__ = "0.1.0"

__all__ = [
    "AILawyersDiaryAdapter",
    "Adapter",
    "AdapterResponse",
    "CaseResult",
    "DemoRAGAdapter",
    "EvalCase",
    "GateThresholds",
    "GateVerdict",
    "HTTPAdapter",
    "RunReport",
    "TraceStore",
    "compare_reports",
    "estimate_cost_usd",
    "load_dataset",
    "run_dataset",
]
