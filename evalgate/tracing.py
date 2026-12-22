"""Request tracing and cost accounting backed by SQLite (stdlib).

Every evaluated request can be logged with its question, answer, sources,
adapter/model, token usage, latency, and estimated cost — the raw material
for debugging regressions and watching spend over time.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from .trace_model import Trace, TraceError, load_traces_jsonl

# EXAMPLE prices in USD per 1M tokens (input, output). These are
# placeholders for illustration — update them from your provider's
# current pricing page before trusting any cost figure.
PRICE_TABLE_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "demo-keyword-rag": (0.0, 0.0),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate request cost from PRICE_TABLE_USD_PER_1M (example prices)."""
    price_in, price_out = PRICE_TABLE_USD_PER_1M.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


class TraceStore:
    """SQLite-backed store for request traces."""

    def __init__(self, db_path: str | Path = "evalgate_traces.db") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS traces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                run_id TEXT,
                case_id TEXT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources TEXT NOT NULL,
                adapter TEXT,
                model TEXT,
                refused INTEGER NOT NULL DEFAULT 0,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                latency_ms REAL NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_traces (
                trace_id TEXT PRIMARY KEY,
                timestamp REAL NOT NULL,
                status TEXT NOT NULL,
                input TEXT NOT NULL,
                output TEXT NOT NULL,
                span_count INTEGER NOT NULL,
                tool_call_count INTEGER NOT NULL,
                total_input_tokens INTEGER NOT NULL,
                total_output_tokens INTEGER NOT NULL,
                total_latency_ms REAL NOT NULL,
                total_cost_usd REAL NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def log(
        self,
        *,
        question: str,
        answer: str,
        sources: list[str],
        adapter: str = "",
        model: str = "",
        refused: bool = False,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float = 0.0,
        cost_usd: float | None = None,
        run_id: str | None = None,
        case_id: str | None = None,
        timestamp: float | None = None,
    ) -> int:
        if cost_usd is None:
            cost_usd = estimate_cost_usd(model, input_tokens, output_tokens)
        cursor = self._conn.execute(
            """
            INSERT INTO traces (timestamp, run_id, case_id, question, answer,
                sources, adapter, model, refused, input_tokens, output_tokens,
                latency_ms, cost_usd)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp if timestamp is not None else time.time(),
                run_id,
                case_id,
                question,
                answer,
                json.dumps(sources),
                adapter,
                model,
                int(refused),
                input_tokens,
                output_tokens,
                latency_ms,
                cost_usd,
            ),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM traces ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        traces = []
        for row in rows:
            trace = dict(row)
            trace["sources"] = json.loads(trace["sources"])
            trace["refused"] = bool(trace["refused"])
            traces.append(trace)
        return traces

    def summary(self) -> dict[str, Any]:
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS requests,
                   COALESCE(SUM(cost_usd), 0) AS total_cost_usd,
                   COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                   COALESCE(SUM(refused), 0) AS refusals
            FROM traces
            """
        ).fetchone()
        return dict(row)

    def _insert_agent_trace(self, trace: Trace, *, overwrite: bool) -> str:
        verb = "INSERT OR REPLACE" if overwrite else "INSERT"
        try:
            self._conn.execute(
                f"""
                {verb} INTO agent_traces (
                    trace_id, timestamp, status, input, output,
                    span_count, tool_call_count, total_input_tokens,
                    total_output_tokens, total_latency_ms, total_cost_usd,
                    payload
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.trace_id,
                    trace.timestamp,
                    trace.status,
                    trace.input,
                    trace.output,
                    len(trace.spans),
                    len(trace.tool_calls),
                    trace.total_input_tokens,
                    trace.total_output_tokens,
                    trace.total_latency_ms,
                    trace.total_cost_usd,
                    json.dumps(trace.to_dict(), ensure_ascii=False),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise TraceError(
                f"Duplicate trace_id in store: {trace.trace_id!r}"
            ) from exc
        return trace.trace_id

    def log_agent_trace(self, trace: Trace, *, overwrite: bool = False) -> str:
        trace_id = self._insert_agent_trace(trace, overwrite=overwrite)
        self._conn.commit()
        return trace_id

    def get_agent_trace(self, trace_id: str) -> Trace | None:
        row = self._conn.execute(
            "SELECT payload FROM agent_traces WHERE trace_id = ?",
            (trace_id,),
        ).fetchone()
        if row is None:
            return None
        return Trace.from_dict(json.loads(row["payload"]))

    def recent_agent_traces(self, limit: int = 20) -> list[Trace]:
        rows = self._conn.execute(
            """
            SELECT payload FROM agent_traces
            ORDER BY timestamp DESC, rowid DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [Trace.from_dict(json.loads(row["payload"])) for row in rows]

    def ingest_jsonl(self, path: str | Path, *, overwrite: bool = False) -> int:
        traces = load_traces_jsonl(path)
        try:
            for trace in traces:
                self._insert_agent_trace(trace, overwrite=overwrite)
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return len(traces)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "TraceStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
